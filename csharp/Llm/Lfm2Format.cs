using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace LlmVoice.Llm;

/// <summary>
/// Liquid LFM2 / LFM2.5 chat markup (ChatML-like; mirrors the model's chat_template.jinja).
/// Tools go into the system block as "List of tools: [...]". The model answers with
/// &lt;|tool_call_start|&gt;[fn(a=1)]&lt;|tool_call_end|&gt; (Pythonic by default, JSON if asked),
/// and tool results come back as a "tool" role message.
/// </summary>
public sealed class Lfm2Format : IChatFormat
{
    public const string Bos = "<|startoftext|>";
    public const string ImStart = "<|im_start|>";
    public const string ImEnd = "<|im_end|>";
    public const string CallStart = "<|tool_call_start|>";
    public const string CallEnd = "<|tool_call_end|>";

    private static readonly JsonSerializerOptions Compact = new() { WriteIndented = false, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    public string RenderPreamble(string system, IReadOnlyList<ToolSpec> tools)
    {
        var sys = new StringBuilder(system);
        if (tools.Count > 0)
        {
            if (sys.Length > 0) sys.Append('\n');
            sys.Append("List of tools: [");
            for (int i = 0; i < tools.Count; i++)
            {
                if (i > 0) sys.Append(", ");
                var t = tools[i];
                var obj = new JsonObject
                {
                    ["name"] = t.Name,
                    ["description"] = t.Description,
                    ["parameters"] = t.Parameters.DeepClone(),
                };
                sys.Append(PyJson(obj));
            }
            sys.Append(']');
        }
        return sys.Length > 0 ? $"{Bos}{ImStart}system\n{sys}{ImEnd}\n" : Bos;
    }

    /// <summary>
    /// JSON as the model saw it in training: the template's tojson (Python json.dumps) puts a space after
    /// ',' and ':'. Strings are escaped as System.Text.Json does, minus needless \u escapes.
    /// </summary>
    public static string PyJson(JsonNode? node)
    {
        var sb = new StringBuilder();
        Write(node);
        return sb.ToString();

        void Write(JsonNode? n)
        {
            switch (n)
            {
                case null: sb.Append("null"); break;
                case JsonObject o:
                    sb.Append('{');
                    bool first = true;
                    foreach (var (k, v) in o)
                    {
                        if (!first) sb.Append(", ");
                        first = false;
                        sb.Append(JsonSerializer.Serialize(k, Compact)).Append(": ");
                        Write(v);
                    }
                    sb.Append('}');
                    break;
                case JsonArray a:
                    sb.Append('[');
                    for (int i = 0; i < a.Count; i++)
                    {
                        if (i > 0) sb.Append(", ");
                        Write(a[i]);
                    }
                    sb.Append(']');
                    break;
                default: sb.Append(n.ToJsonString(Compact)); break;
            }
        }
    }

    public string RenderMessage(ChatMessage m) => $"{ImStart}{Role(m.Role)}\n{m.Content}{ImEnd}\n";

    public string AssistantPrefix => $"{ImStart}assistant\n";
    public string AssistantSuffix => $"{ImEnd}\n";
    public string AfterEndToken => "\n";

    private static string Role(ChatRole r) => r switch
    {
        ChatRole.System => "system",
        ChatRole.User => "user",
        ChatRole.Assistant => "assistant",
        _ => "tool",
    };

    public string VisibleText(string raw)
    {
        var sb = new StringBuilder();
        int i = 0;
        while (i < raw.Length)
        {
            int s = raw.IndexOf(CallStart, i, StringComparison.Ordinal);
            if (s < 0) { sb.Append(raw, i, raw.Length - i); break; }
            sb.Append(raw, i, s - i);
            int e = raw.IndexOf(CallEnd, s, StringComparison.Ordinal);
            if (e < 0) break; // call still streaming
            i = e + CallEnd.Length;
        }
        return sb.ToString().Replace(ImEnd, "").Trim();
    }

    public AssistantTurn Parse(string raw, GenerationStats stats)
    {
        var calls = new List<ToolCall>();
        int i = 0;
        while (true)
        {
            int s = raw.IndexOf(CallStart, i, StringComparison.Ordinal);
            if (s < 0) break;
            int e = raw.IndexOf(CallEnd, s, StringComparison.Ordinal);
            string body = e < 0 ? raw[(s + CallStart.Length)..] : raw[(s + CallStart.Length)..e];
            calls.AddRange(ParseCalls(body));
            if (e < 0) break;
            i = e + CallEnd.Length;
        }
        return new AssistantTurn(VisibleText(raw), calls, raw, stats);
    }

    /// <summary>Parse a call list in either JSON or Pythonic form.</summary>
    public static List<ToolCall> ParseCalls(string body)
    {
        body = body.Trim();
        if (body.Length == 0) return new();
        if (body.StartsWith('{') || body.StartsWith("[{") || body.StartsWith("[ {"))
        {
            try { return FromJson(JsonNode.Parse(body)); }
            catch (JsonException) { /* fall through to Pythonic */ }
        }
        try { return new PythonicParser(body).ParseList(); }
        catch (FormatException ex) { return new() { new ToolCall("?", new JsonObject(), $"could not parse tool call: {ex.Message}") }; }
    }

    private static List<ToolCall> FromJson(JsonNode? node)
    {
        var list = new List<ToolCall>();
        IEnumerable<JsonNode?> items = node is JsonArray a ? a : new[] { node };
        foreach (var item in items)
        {
            if (item is not JsonObject o) continue;
            var fn = o["function"] as JsonObject ?? o; // tolerate OpenAI-style {"function": {...}}
            string name = fn["name"]?.GetValue<string>() ?? "?";
            var args = fn["arguments"] ?? fn["parameters"];
            if (args is JsonValue v && v.TryGetValue<string>(out var s)) args = JsonNode.Parse(s); // stringified args
            list.Add(new ToolCall(name, args as JsonObject ?? new JsonObject()));
        }
        return list;
    }

    /// <summary>Recursive-descent parser for <c>[f(a=1, b="x"), g()]</c> with Python literals.</summary>
    private sealed class PythonicParser
    {
        private readonly string _s;
        private int _i;
        public PythonicParser(string s) => _s = s;

        public List<ToolCall> ParseList()
        {
            var calls = new List<ToolCall>();
            Ws();
            bool bracket = Peek() == '[';
            if (bracket) _i++;
            while (true)
            {
                Ws();
                if (bracket && Peek() == ']') { _i++; break; }
                if (_i >= _s.Length) break;
                calls.Add(Call());
                Ws();
                if (Peek() == ',') { _i++; continue; }
                if (bracket && Peek() == ']') { _i++; break; }
                if (_i >= _s.Length) break;
                throw new FormatException($"unexpected '{Peek()}' at {_i}");
            }
            return calls;
        }

        private ToolCall Call()
        {
            string name = Ident();
            Ws();
            Expect('(');
            var args = new JsonObject();
            while (true)
            {
                Ws();
                if (Peek() == ')') { _i++; break; }
                string key = Ident();
                Ws();
                Expect('=');
                args[key] = Value();
                Ws();
                if (Peek() == ',') { _i++; continue; }
                Ws();
                Expect(')');
                break;
            }
            return new ToolCall(name, args);
        }

        private JsonNode? Value()
        {
            Ws();
            char c = Peek();
            if (c is '"' or '\'') return JsonValue.Create(Str());
            if (c == '[')
            {
                _i++;
                var arr = new JsonArray();
                while (true)
                {
                    Ws();
                    if (Peek() == ']') { _i++; break; }
                    arr.Add(Value());
                    Ws();
                    if (Peek() == ',') _i++;
                }
                return arr;
            }
            if (c == '{')
            {
                _i++;
                var obj = new JsonObject();
                while (true)
                {
                    Ws();
                    if (Peek() == '}') { _i++; break; }
                    var k = Value()?.ToString() ?? "";
                    Ws();
                    Expect(':');
                    obj[k] = Value();
                    Ws();
                    if (Peek() == ',') _i++;
                }
                return obj;
            }
            int start = _i;
            while (_i < _s.Length && (char.IsLetterOrDigit(_s[_i]) || _s[_i] is '.' or '-' or '+' or '_')) _i++;
            string tok = _s[start.._i];
            switch (tok)
            {
                case "True" or "true": return JsonValue.Create(true);
                case "False" or "false": return JsonValue.Create(false);
                case "None" or "null": return null;
            }
            if (long.TryParse(tok, NumberStyles.Integer, CultureInfo.InvariantCulture, out var l)) return JsonValue.Create(l);
            if (double.TryParse(tok, NumberStyles.Float, CultureInfo.InvariantCulture, out var d)) return JsonValue.Create(d);
            if (tok.Length > 0) return JsonValue.Create(tok); // bare word: treat as a string
            throw new FormatException($"bad value at {_i}");
        }

        private string Str()
        {
            char q = _s[_i++];
            var sb = new StringBuilder();
            while (_i < _s.Length && _s[_i] != q)
            {
                if (_s[_i] == '\\' && _i + 1 < _s.Length)
                {
                    _i++;
                    sb.Append(_s[_i] switch { 'n' => '\n', 't' => '\t', var x => x });
                }
                else sb.Append(_s[_i]);
                _i++;
            }
            if (_i >= _s.Length) throw new FormatException("unterminated string");
            _i++;
            return sb.ToString();
        }

        private string Ident()
        {
            int start = _i;
            while (_i < _s.Length && (char.IsLetterOrDigit(_s[_i]) || _s[_i] is '_' or '.')) _i++;
            if (_i == start) throw new FormatException($"expected a name at {_i}");
            return _s[start.._i];
        }

        private void Expect(char c)
        {
            if (Peek() != c) throw new FormatException($"expected '{c}' at {_i}");
            _i++;
        }

        private char Peek() => _i < _s.Length ? _s[_i] : '\0';
        private void Ws() { while (_i < _s.Length && char.IsWhiteSpace(_s[_i])) _i++; }
    }
}
