using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace LlmVoice.Llm;

/// <summary>
/// Liquid LFM3 chat markup (mirrors the model's chat_template.jinja, thinking disabled):
/// tools go in the system block as &lt;tools&gt; with one JSON object per line; the model calls them as
/// &lt;tool_call&gt;&lt;function=name&gt;&lt;parameter=arg&gt;value&lt;/parameter&gt;&lt;/function&gt;&lt;/tool_call&gt;;
/// results come back in a "tool" message wrapped in &lt;tool_response&gt;. Every assistant turn starts with
/// an empty &lt;think&gt;&lt;/think&gt;: that is how the template switches reasoning off (faster, and the
/// game doesn't need it).
/// </summary>
public sealed class Lfm3Format : IChatFormat
{
    private const string Bos = "<|startoftext|>";
    private const string ImStart = "<|im_start|>";
    private const string ImEnd = "<|im_end|>";
    private const string NoThink = "<think></think>";
    private const string CallStart = "<tool_call>";
    private const string CallEnd = "</tool_call>";

    public string RenderPreamble(string system, IReadOnlyList<ToolSpec> tools)
    {
        var sys = new StringBuilder(system);
        if (tools.Count > 0)
        {
            if (sys.Length > 0) sys.Append("\n\n");
            sys.Append("<tools>\n");
            for (int i = 0; i < tools.Count; i++)
            {
                if (i > 0) sys.Append('\n');
                var t = tools[i];
                sys.Append(Lfm2Format.PyJson(new JsonObject
                {
                    ["name"] = t.Name,
                    ["description"] = t.Description,
                    ["parameters"] = t.Parameters.DeepClone(),
                }));
            }
            sys.Append("\n</tools>");
        }
        return sys.Length > 0 ? $"{Bos}{ImStart}system\n{sys}{ImEnd}\n" : Bos;
    }

    public string RenderMessage(ChatMessage m) => m.Role switch
    {
        ChatRole.Assistant => $"{AssistantPrefix}{m.Content}{ImEnd}\n",
        ChatRole.Tool => $"{ImStart}tool\n<tool_response>\n{m.Content}\n</tool_response>{ImEnd}\n",
        ChatRole.System => $"{ImStart}system\n{m.Content}{ImEnd}\n",
        _ => $"{ImStart}user\n{m.Content}{ImEnd}\n",
    };

    public string AssistantPrefix => $"{ImStart}assistant\n{NoThink}";
    public string AssistantSuffix => $"{ImEnd}\n";
    public string AfterEndToken => "\n";

    public string VisibleText(string raw)
    {
        // Drop any reasoning the model writes anyway, then the tool calls.
        raw = Regex.Replace(raw, "<think>.*?(</think>|$)", "", RegexOptions.Singleline);
        // Reasoning written straight after the empty think block ends in a bare </think>: keep what follows.
        int close = raw.LastIndexOf("</think>", StringComparison.Ordinal);
        if (close >= 0) raw = raw[(close + "</think>".Length)..];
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

    private static readonly Regex Function = new(@"<function=([^>\s]+)>(.*?)(</function>|$)", RegexOptions.Singleline);
    private static readonly Regex Parameter = new(@"<parameter=([^>\s]+)>\n?(.*?)\n?(</parameter>|(?=<parameter=)|$)", RegexOptions.Singleline);

    /// <summary>The XML-ish call body; falls back to JSON/Pythonic in case the model mixes formats.</summary>
    public static List<ToolCall> ParseCalls(string body)
    {
        var calls = new List<ToolCall>();
        foreach (Match f in Function.Matches(body))
        {
            var args = new JsonObject();
            foreach (Match p in Parameter.Matches(f.Groups[2].Value))
                args[p.Groups[1].Value] = Value(p.Groups[2].Value);
            calls.Add(new ToolCall(f.Groups[1].Value, args));
        }
        return calls.Count > 0 ? calls : Lfm2Format.ParseCalls(body);
    }

    /// <summary>The template writes strings raw and everything else as JSON; read it back the same way.</summary>
    private static JsonNode? Value(string text)
    {
        string t = text.Trim();
        if (t.Length == 0) return JsonValue.Create("");
        if (t is "true" or "false" or "null" || t[0] is '{' or '[' or '-' || char.IsDigit(t[0]))
        {
            try { return JsonNode.Parse(t); }
            catch (JsonException) { /* not JSON after all: a string that looks like one */ }
            // Loose JSON, as small models write it: {survey: Mars} (unquoted keys and words).
            if (t[0] is '{' or '[')
                try { return JsonNode.Parse(Relax(t)); }
                catch (JsonException) { }
        }
        return JsonValue.Create(t);
    }

    private static readonly Regex BareKey = new(@"([{,]\s*)([A-Za-z_][\w-]*)\s*:");
    private static readonly Regex BareWord = new(@"([:\[,]\s*)([A-Za-z_][^,:{}\[\]""]*?)(\s*)(?=[,}\]])");

    /// <summary>Quote unquoted keys and word values (not true/false/null), and turn single quotes into double.</summary>
    public static string Relax(string t)
    {
        t = Regex.Replace(t, @"'([^'""]*)'", "\"$1\"");
        t = BareKey.Replace(t, "$1\"$2\":");
        return BareWord.Replace(t, m => m.Groups[2].Value.TrimEnd() is "true" or "false" or "null"
            ? m.Value : $"{m.Groups[1].Value}\"{m.Groups[2].Value.TrimEnd()}\"{m.Groups[3].Value}");
    }
}
