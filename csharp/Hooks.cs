using System;

namespace LlmVoice;

/// <summary>
/// What the host app tells this library, and how it hears back. Everything is optional; the defaults work.
/// </summary>
public static class Hooks
{
    /// <summary>Show a short notice to the user (something failed, and what still works). Default: the Godot log.</summary>
    public static Action<string> Notice = text => Godot.GD.Print("Notice: " + text);

    /// <summary>A command-line style option (e.g. "tts-threads", "stt-engine"), or null. Default: none.</summary>
    public static Func<string, string?> Arg = _ => null;

    /// <summary>A command-line style flag (e.g. "no-voice"). Default: none.</summary>
    public static Func<string, bool> Flag = _ => false;

    /// <summary>An explicit libllmvoice to load (desktop builds, e.g. native/bin/linux-x64/libllmvoice.so); null = the usual search.</summary>
    public static string? LibraryPath;

    /// <summary>What an OpenRouter request cost: model id, US$, and whether it's an estimate from list prices.</summary>
    public static Action<string, double, bool>? Spend;

    /// <summary>The app's name, sent to OpenRouter (X-Title).</summary>
    public static string AppTitle = "llmvoice";

    /// <summary>The audio bus the voice plays on. Default: Master.</summary>
    public static string VoiceBus = "Master";

    /// <summary>The app's own "voice muted" switch (on top of the master bus and the device volume). Default: never.</summary>
    public static Func<bool> VoiceMuted = () => false;

    /// <summary>The Java class of the Android recogniser (android/java/llmvoice/LlmVoiceSpeech.java, under your app's package).</summary>
    public static string AndroidRecognizerClass = "llmvoice.LlmVoiceSpeech";
}
