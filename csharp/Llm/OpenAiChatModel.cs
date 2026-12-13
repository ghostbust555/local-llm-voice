using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Godot;

namespace LlmVoice.Llm;

/// <summary>A model on OpenRouter that the assistant may use. Prices are US$ per million tokens.</summary>
public sealed record RemoteModel(string Id, string Name, int ContextLength, double PromptPerM, double CompletionPerM)
{
    public bool Free => PromptPerM == 0 && CompletionPerM == 0;
}

/// <summary>
/// Where chat completions are served: OpenRouter, or any OpenAI-compatible server (llama-server, vLLM, SGLang, LM Studio,
/// Ollama…) at a URL like <c>http://my-pc:8080/v1</c>. <see cref="BasePath"/> is the part before <c>/chat/completions</c>.
/// </summary>
public sealed record ApiEndpoint(string Host, int Port, bool Tls, string BasePath, string Key)
{
    public static ApiEndpoint OpenRouter(string key) => new(OpenAiChatModel.Host, 443, true, "/api/v1", key);
    public bool IsOpenRouter => Host == OpenAiChatModel.Host;
    public string Url => $"{(Tls ? "https" : "http")}://{Host}{(Port == (Tls ? 443 : 80) ? "" : ":" + Port)}{BasePath}";

    /// <summary>"http://my-pc:8080/v1", "my-pc:8080" (http, /v1 added) or "https://api.example.com/v1"; null if unreadable.</summary>
    public static ApiEndpoint? Parse(string url, string key)
    {
        url = url.Trim();
        if (url.Length == 0) return null;
        if (!url.Contains("://")) url = "http://" + url;
        if (!Uri.TryCreate(url, UriKind.Absolute, out var u) || u.Scheme is not ("http" or "https") || u.Host.Length == 0) return null;
        string path = u.AbsolutePath.TrimEnd('/');
        if (path.EndsWith("/chat/completions")) path = path[..^"/chat/completions".Length];
        if (path.Length == 0) path = "/v1";
        return new ApiEndpoint(u.Host, u.Port, u.Scheme == "https", path, key.Trim());
    }
}

/// <summary>
/// An OpenAI-compatible chat-completions server (OpenRouter, or your own endpoint) as an <see cref="IChatModel"/>,
/// with native tool calling and reasoning either off or at low effort (the caller's choice). The assistant's history keeps tool calls as markup in the assistant's raw text
/// (<c>&lt;tool_call&gt;{json}&lt;/tool_call&gt;</c>, readable by <see cref="Lfm3Format"/>) and each round's
/// results as one JSON array, so every request rebuilds the OpenAI shape: assistant tool_calls with ids,
/// then one "tool" message per result.
/// </summary>
public sealed class OpenAiChatModel : IChatModel
{
    private readonly ApiEndpoint _at;
    public const string Host = "openrouter.ai";

    /// <summary>The one paid model offered alongside the free ones.</summary>
    public const string PaidPick = "deepseek/deepseek-v4.1-flash-1017";

    private readonly RemoteModel _model;
    private readonly Func<bool> _thinking;
    private static readonly Lfm3Format Markup = new();

    /// <param name="thinking">Read per request: true = low reasoning effort, false = reasoning off.</param>
    public OpenAiChatModel(ApiEndpoint at, RemoteModel model, Func<bool> thinking)
    {
        _at = at;
        _model = model;
        _thinking = thinking;
    }

    public string Description => _at.IsOpenRouter ? $"OpenRouter · {_model.Name}" : $"{_at.Host} · {_model.Name}";
    public int ContextSize => _model.ContextLength;

    private string[] Headers => Header(_at, json: true);

    private static string[] Header(ApiEndpoint at, bool json)
    {
        var h = new List<string> { json ? "Content-Type: application/json" : "Accept: application/json" };
        if (at.Key.Length > 0) h.Add($"Authorization: Bearer {at.Key}");
        if (at.IsOpenRouter) h.Add("X-Title: " + LlmVoice.Hooks.AppTitle);
        return h.ToArray();
    }

    private static (int code, string body) Send(ApiEndpoint at, HttpClient.Method method, string path, string[] headers, string? body,
        CancellationToken cancel, Action<string>? onLine = null) =>
        GodotHttp.Send(at.Host, method, at.BasePath + path, headers, body, cancel, onLine, at.Port, at.Tls);

    /// <summary>The models a custom endpoint serves (GET /models). Blocking: call from a worker.</summary>
    public static List<RemoteModel> FetchModels(ApiEndpoint at, CancellationToken cancel)
    {
        var (code, body) = Send(at, HttpClient.Method.Get, "/models", Header(at, json: false), null, cancel);
        if (code != 200) throw new GodotHttp.HttpFailure(code, ErrorText(at, code, body));
        var list = new List<RemoteModel>();
        foreach (var m in JsonNode.Parse(body)?["data"]?.AsArray() ?? new JsonArray())
        {
            if (m?["id"]?.GetValue<string>() is not { Length: > 0 } id) continue;
            // llama-server reports the context it was trained for; others say nothing, so assume a common size.
            int ctx = m["meta"]?["n_ctx_train"]?.GetValue<int>() ?? m["context_length"]?.GetValue<int>() ?? 32768;
            list.Add(new RemoteModel(id, id, ctx, 0, 0));
        }
        return list;
    }

    // ───────────── the model list ─────────────

    /// <summary>Tool-capable free models plus <see cref="PaidPick"/>, free first. Blocking: call from a worker.</summary>
    public static List<RemoteModel> FetchModels(CancellationToken cancel)
    {
        var at = ApiEndpoint.OpenRouter("");
        var (code, body) = Send(at, HttpClient.Method.Get, "/models", Header(at, json: false), null, cancel);
        if (code != 200) throw new GodotHttp.HttpFailure(code, ErrorText(at, code, body));
        var list = new List<RemoteModel>();
        foreach (var m in JsonNode.Parse(body)?["data"]?.AsArray() ?? new JsonArray())
        {
            if (m is not JsonObject o) continue;
            string id = o["id"]?.GetValue<string>() ?? "";
            var supported = o["supported_parameters"]?.AsArray().Select(x => x?.GetValue<string>()).ToHashSet() ?? new HashSet<string?>();
            if (!supported.Contains("tools")) continue;
            double prompt = Price(o["pricing"]?["prompt"]), completion = Price(o["pricing"]?["completion"]);
            bool free = prompt == 0 && completion == 0;
            if (!free && id != PaidPick) continue;
            list.Add(new RemoteModel(id, o["name"]?.GetValue<string>() ?? id, o["context_length"]?.GetValue<int>() ?? 32768, prompt * 1e6, completion * 1e6));
        }
        return list.OrderByDescending(m => m.Free).ThenBy(m => m.Name, StringComparer.OrdinalIgnoreCase).ToList();
    }

    private static double Price(JsonNode? n) =>
        n?.GetValue<string>() is { } s && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? Math.Max(0, v) : 0;

    // ───────────── chat ─────────────

    public Task<AssistantTurn> CompleteAsync(ChatRequest request, Action<string>? onText, CancellationToken cancel) =>
        Task.Run(() => Complete(request, onText, cancel), cancel);

    private AssistantTurn Complete(ChatRequest request, Action<string>? onText, CancellationToken cancel)
    {
        var body = new JsonObject
        {
            ["model"] = _model.Id,
            ["messages"] = Messages(request),
            ["temperature"] = request.Sampling.Temperature,
            ["top_p"] = request.Sampling.TopP,
            // Reasoning tokens count against max_tokens, so leave room for a short think.
            ["max_tokens"] = request.Sampling.MaxTokens + 1024,
            ["stream"] = true,
        };
        if (_at.IsOpenRouter) body["usage"] = new JsonObject { ["include"] = true };
        else body["stream_options"] = new JsonObject { ["include_usage"] = true };
        if (request.Tools.Count > 0)
        {
            body["tools"] = new JsonArray(request.Tools.Select(t => (JsonNode)new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = t.Name, ["description"] = t.Description, ["parameters"] = t.Parameters.DeepClone() },
            }).ToArray());
        }

        bool thinking = _thinking();
        if (_at.IsOpenRouter) body["reasoning"] = new JsonObject { ["effort"] = thinking ? "low" : "none", ["exclude"] = true };
        // Qwen-style templates (llama-server, vLLM, SGLang) switch thinking with this; servers that don't know it ignore it.
        // reasoning_effort: Qwen4's template reads it (it defaults to high); "low" matches what Thinking On means here.
        else body["chat_template_kwargs"] = thinking
            ? new JsonObject { ["enable_thinking"] = true, ["reasoning_effort"] = "low" }
            : new JsonObject { ["enable_thinking"] = false };

        var clock = Stopwatch.StartNew();
        double firstToken = -1;
        var text = new StringBuilder();
        var calls = new SortedDictionary<int, (string name, StringBuilder args)>();
        int promptTokens = 0, outTokens = 0;
        double? cost = null;   // US$, as OpenRouter reports it for this request
        string? finish = null, streamError = null;

        void OnLine(string line)
        {
            if (!line.StartsWith("data:")) return;
            string data = line[5..].Trim();
            if (data.Length == 0 || data == "[DONE]") return;
            JsonNode? n;
            try { n = JsonNode.Parse(data); } catch (JsonException) { return; }
            if (n?["error"] is { } err) { streamError = err["message"]?.GetValue<string>() ?? err.ToJsonString(); return; }
            if (n?["usage"] is JsonObject u)
            {
                promptTokens = u["prompt_tokens"]?.GetValue<int>() ?? promptTokens;
                outTokens = u["completion_tokens"]?.GetValue<int>() ?? outTokens;
                if (u["cost"] is JsonValue cv && cv.TryGetValue<double>(out var c)) cost = c;
            }
            // Some servers end with a usage-only chunk whose "choices" is empty.
            var choice = n?["choices"] is JsonArray { Count: > 0 } cs ? cs[0] : null;
            if (choice == null) return;
            if (choice["finish_reason"]?.GetValue<string>() is { } f) finish = f;
            var delta = choice["delta"];
            if (delta?["content"]?.GetValue<string>() is { Length: > 0 } piece)
            {
                if (firstToken < 0) firstToken = clock.Elapsed.TotalSeconds;
                text.Append(piece);
                onText?.Invoke(Markup.VisibleText(text.ToString()));
            }
            if (delta?["tool_calls"] is JsonArray tcs)
            {
                if (firstToken < 0) firstToken = clock.Elapsed.TotalSeconds;
                foreach (var tc in tcs)
                {
                    int i = tc?["index"]?.GetValue<int>() ?? calls.Count;
                    if (!calls.TryGetValue(i, out var c)) c = ("", new StringBuilder());
                    if (tc?["function"]?["name"]?.GetValue<string>() is { Length: > 0 } name) c.name = name;
                    if (tc?["function"]?["arguments"]?.GetValue<string>() is { } a) c.args.Append(a);
                    calls[i] = c;
                }
            }
        }

        var (code, raw) = Send(_at, HttpClient.Method.Post, "/chat/completions", Headers, body.ToJsonString(), cancel, OnLine);
        CountSpend();
        if (code == 400 && !thinking && _at.IsOpenRouter)
        {
            // Some models must reason and reject effort "none": retry at their lowest.
            body["reasoning"] = new JsonObject { ["effort"] = "low", ["exclude"] = true };
            text.Clear(); calls.Clear(); streamError = null;
            (code, raw) = Send(_at, HttpClient.Method.Post, "/chat/completions", Headers, body.ToJsonString(), cancel, OnLine);
            CountSpend();
        }

        // What this request cost on OpenRouter (Hooks.Spend): its reported cost, else an estimate from the list prices.
        void CountSpend()
        {
            if (_at.IsOpenRouter && (cost != null || promptTokens + outTokens > 0))
                LlmVoice.Hooks.Spend?.Invoke(_model.Id, cost ?? (promptTokens * _model.PromptPerM + outTokens * _model.CompletionPerM) / 1e6, cost == null);
            cost = null; promptTokens = 0; outTokens = 0;
        }
        if (code != 200)
        {
            string msg = ErrorText(_at, code, raw);
            if (code == 400 && msg.Contains("context", StringComparison.OrdinalIgnoreCase)) throw new ContextFullException();
            throw new GodotHttp.HttpFailure(code, msg);
        }
        if (streamError != null) throw new GodotHttp.HttpFailure(code, streamError);

        // Visible text plus each call as JSON markup, so the history (and Parse) can read it back.
        var rawOut = new StringBuilder(text.ToString());
        var parsed = new List<ToolCall>();
        foreach (var (name, args) in calls.Values.Where(c => c.name.Length > 0))
        {
            JsonObject obj;
            try { obj = JsonNode.Parse(args.Length > 0 ? args.ToString() : "{}") as JsonObject ?? new JsonObject(); }
            catch (JsonException) { parsed.Add(new ToolCall(name, new JsonObject(), $"bad arguments: {args}")); continue; }
            parsed.Add(new ToolCall(name, obj));
            rawOut.Append("<tool_call>").Append(new JsonObject { ["name"] = name, ["arguments"] = obj.DeepClone() }.ToJsonString()).Append("</tool_call>");
        }
        double total = clock.Elapsed.TotalSeconds;
        double ttft = firstToken < 0 ? total : firstToken;
        var stats = new GenerationStats(promptTokens, outTokens, ttft, total - ttft, finish == "length");
        return new AssistantTurn(Markup.VisibleText(text.ToString()), parsed, rawOut.ToString(), stats);
    }

    /// <summary>The assistant's history in OpenAI form.</summary>
    private static JsonArray Messages(ChatRequest request)
    {
        var msgs = new JsonArray();
        // The identity (name) last, so the long part before it is the same for every name (provider prompt caching).
        string system = string.IsNullOrEmpty(request.Identity) ? request.System : (request.System + "\n\n" + request.Identity).Trim();
        if (system.Length > 0) msgs.Add(new JsonObject { ["role"] = "system", ["content"] = system });
        var pending = new List<string>(); // ids of the last assistant turn's calls, awaiting results
        int nextId = 0;
        foreach (var m in request.Messages)
        {
            switch (m.Role)
            {
                case ChatRole.Assistant:
                {
                    var turn = Markup.Parse(m.Content, new GenerationStats(0, 0, 0, 0, false));
                    pending.Clear();
                    var a = new JsonObject { ["role"] = "assistant", ["content"] = turn.Text };
                    if (turn.ToolCalls.Count > 0)
                    {
                        var tcs = new JsonArray();
                        foreach (var c in turn.ToolCalls)
                        {
                            string id = $"call_{nextId++}";
                            pending.Add(id);
                            tcs.Add(new JsonObject
                            {
                                ["id"] = id,
                                ["type"] = "function",
                                ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.Arguments.ToJsonString() },
                            });
                        }
                        a["tool_calls"] = tcs;
                    }
                    msgs.Add(a);
                    break;
                }
                case ChatRole.Tool:
                {
                    JsonArray? results = null;
                    try { results = JsonNode.Parse(m.Content) as JsonArray; } catch (JsonException) { }
                    if (pending.Count > 0)
                    {
                        for (int i = 0; i < pending.Count; i++)
                        {
                            string content = results != null && results.Count == pending.Count ? results[i]?.ToJsonString() ?? "null" : m.Content;
                            msgs.Add(new JsonObject { ["role"] = "tool", ["tool_call_id"] = pending[i], ["content"] = content });
                        }
                        pending.Clear();
                    }
                    else msgs.Add(new JsonObject { ["role"] = "user", ["content"] = $"<tool_response>\n{m.Content}\n</tool_response>" });
                    break;
                }
                case ChatRole.System:
                    msgs.Add(new JsonObject { ["role"] = "system", ["content"] = m.Content });
                    break;
                default:
                    msgs.Add(new JsonObject { ["role"] = "user", ["content"] = m.Content });
                    break;
            }
        }
        return msgs;
    }

    private static string ErrorText(ApiEndpoint at, int code, string body)
    {
        string? msg = null;
        try { msg = JsonNode.Parse(body)?["error"] is { } e ? e["message"]?.GetValue<string>() ?? e.ToString() : null; } catch (Exception) { }
        msg ??= body.Length > 200 ? body[..200] : body;
        if (!at.IsOpenRouter)
            return code switch
            {
                401 or 403 => $"{at.Host} rejected the API key.",
                404 => $"{at.Url} has no such path or model (HTTP 404): {msg}",
                _ => $"{at.Host} HTTP {code}: {msg}",
            };
        return code switch
        {
            401 => "OpenRouter rejected the API key.",
            402 => "OpenRouter account is out of credit.",
            429 => "OpenRouter rate limit; try again shortly (free models are throttled).",
            _ => $"OpenRouter HTTP {code}: {msg}",
        };
    }

    public void Dispose() { }
}
