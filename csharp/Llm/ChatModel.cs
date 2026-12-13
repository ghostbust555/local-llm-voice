using System;
using System.Collections.Generic;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;

namespace LlmVoice.Llm;

public enum ChatRole { System, User, Assistant, Tool }

/// <summary>
/// One message. For assistant messages, <see cref="Content"/> is the model's raw output (tool-call
/// markup included) exactly as generated, so a backend can recognise it is already in its cache.
/// </summary>
public sealed record ChatMessage(ChatRole Role, string Content);

/// <summary>A tool offered to the model: name, description and a JSON schema for its arguments.</summary>
public sealed record ToolSpec(string Name, string Description, JsonObject Parameters);

/// <summary>A tool call parsed from model output. <see cref="Error"/> is set when it could not be parsed.</summary>
public sealed record ToolCall(string Name, JsonObject Arguments, string? Error = null);

/// <summary>A finished assistant turn: visible text, parsed tool calls, and the raw output.</summary>
public sealed record AssistantTurn(string Text, IReadOnlyList<ToolCall> ToolCalls, string Raw, GenerationStats Stats);

public sealed record GenerationStats(int PromptTokens, int GeneratedTokens, double PromptSeconds, double GenerateSeconds, bool HitTokenLimit)
{
    public double TokensPerSecond => GenerateSeconds > 0 ? GeneratedTokens / GenerateSeconds : 0;
}

public sealed record SamplingOptions(
    float Temperature = 0.1f,
    float TopP = 0.1f,
    int TopK = 50,
    float RepeatPenalty = 1.05f,
    int MaxTokens = 512,
    uint Seed = 2214);

/// <param name="System">System prompt (without the tool list; the backend's format adds that).</param>
/// <param name="FixedPrefix">null: this continues the conversation (a caching backend appends only what is
/// new). A number: a one-off request whose first N messages are the same on every call (e.g. few-shot
/// examples), so a backend can cache them once and leave the conversation's own cache alone.</param>
/// <param name="Identity">Optional last piece of the instructions (the helper AI's name), kept out of
/// <paramref name="System"/> so everything before it stays the same whatever the name: a backend puts it after the system
/// prompt and tools, and can checkpoint the state just before it.</param>
public sealed record ChatRequest(string System, IReadOnlyList<ToolSpec> Tools, IReadOnlyList<ChatMessage> Messages, SamplingOptions Sampling,
    int? FixedPrefix = null, string? Identity = null);

/// <summary>
/// The seam between the app and an inference engine. Everything above this (tools, agent loop, UI)
/// is engine-agnostic; llama.cpp is one implementation, an ONNX Runtime one would be another.
/// Implementations own prompt formatting (see <see cref="IChatFormat"/>) and any caching.
/// </summary>
public interface IChatModel : IDisposable
{
    string Description { get; }
    int ContextSize { get; }

    /// <summary>
    /// Generate the next assistant turn for the conversation. <paramref name="onText"/> receives
    /// visible text as it streams (from a worker thread). Throws <see cref="ContextFullException"/>
    /// when the conversation no longer fits.
    /// </summary>
    Task<AssistantTurn> CompleteAsync(ChatRequest request, Action<string>? onText, CancellationToken cancel);
}

public sealed class ContextFullException : Exception
{
    public ContextFullException() : base("The conversation no longer fits in the model's context.") { }
}

/// <summary>
/// A model family's chat markup: how messages and tools become prompt text, and how tool calls are
/// read back out of generated text. Engine-agnostic; any backend running that family can use it.
/// </summary>
public interface IChatFormat
{
    /// <summary>Text that opens a conversation: BOS plus the system block with the tool list.</summary>
    string RenderPreamble(string system, IReadOnlyList<ToolSpec> tools);
    string RenderMessage(ChatMessage message);
    /// <summary>Text that starts the assistant's reply.</summary>
    string AssistantPrefix { get; }
    /// <summary>Closes an assistant turn (when generation did not already emit the end token).</summary>
    string AssistantSuffix { get; }
    /// <summary>What follows the end-of-turn token before the next message.</summary>
    string AfterEndToken { get; }
    AssistantTurn Parse(string raw, GenerationStats stats);
    /// <summary>Strip markup from partial output for live display.</summary>
    string VisibleText(string rawSoFar);
}
