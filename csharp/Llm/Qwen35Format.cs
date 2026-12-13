using System.Collections.Generic;
using System.Text;
using System.Text.Json.Nodes;

namespace LlmVoice.Llm;

/// <summary>
/// Qwen3.5 chat markup (mirrors the model's chat_template.jinja, thinking disabled). Tools go in the
/// system block as "# Tools … &lt;tools&gt;" with one JSON object per line plus Qwen's calling instructions,
/// then the system prompt. Calls use the same XML-ish
/// &lt;tool_call&gt;&lt;function=name&gt;&lt;parameter=arg&gt; form as LFM3, so parsing is shared with
/// <see cref="Lfm3Format"/>. Tool results come back as a user turn wrapped in &lt;tool_response&gt;.
/// No BOS token. Every assistant turn starts with an empty think block, which is how the template
/// switches reasoning off.
/// Raon-1-nano's template is the same apart from the empty think block, so it uses this class with
/// <see cref="RaonNoThink"/>.
/// </summary>
public sealed class Qwen35Format(string noThink = Qwen35Format.QwenNoThink) : IChatFormat
{
    private const string ImStart = "<|im_start|>";
    private const string ImEnd = "<|im_end|>";
    public const string QwenNoThink = "<think>\n\n</think>\n\n";
    public const string RaonNoThink = "<think></think>\n\n";

    private const string CallInstructions =
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

    private readonly Lfm3Format _xml = new();

    public string RenderPreamble(string system, IReadOnlyList<ToolSpec> tools)
    {
        system = system.Trim();
        if (tools.Count == 0)
            return system.Length > 0 ? $"{ImStart}system\n{system}{ImEnd}\n" : "";
        var sb = new StringBuilder($"{ImStart}system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        foreach (var t in tools)
        {
            sb.Append('\n');
            sb.Append(Lfm2Format.PyJson(new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject
                {
                    ["name"] = t.Name,
                    ["description"] = t.Description,
                    ["parameters"] = t.Parameters.DeepClone(),
                },
            }));
        }
        sb.Append("\n</tools>");
        sb.Append(CallInstructions);
        if (system.Length > 0) sb.Append("\n\n").Append(system);
        sb.Append(ImEnd).Append('\n');
        return sb.ToString();
    }

    public string RenderMessage(ChatMessage m) => m.Role switch
    {
        ChatRole.Assistant => $"{AssistantPrefix}{m.Content}{ImEnd}\n",
        ChatRole.Tool => $"{ImStart}user\n<tool_response>\n{m.Content}\n</tool_response>{ImEnd}\n",
        ChatRole.System => $"{ImStart}system\n{m.Content}{ImEnd}\n",
        _ => $"{ImStart}user\n{m.Content}{ImEnd}\n",
    };

    public string AssistantPrefix => $"{ImStart}assistant\n{noThink}";
    public string AssistantSuffix => $"{ImEnd}\n";
    public string AfterEndToken => "\n";

    public string VisibleText(string raw) => _xml.VisibleText(raw);

    public AssistantTurn Parse(string raw, GenerationStats stats) => _xml.Parse(raw, stats);
}
