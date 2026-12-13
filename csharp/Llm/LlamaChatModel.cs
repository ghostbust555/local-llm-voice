using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace LlmVoice.Llm;

/// <summary>P/Invoke surface of native/src/llmvoice.h (llama.cpp behind a tiny C API).</summary>
internal static class LlamaNative
{
    private const string Lib = "llmvoice";

    [DllImport(Lib)] public static extern int sllm_load([MarshalAs(UnmanagedType.LPUTF8Str)] string path, int nCtx, int nThreads);
    [DllImport(Lib)] public static extern int sllm_load_gpu([MarshalAs(UnmanagedType.LPUTF8Str)] string path, int nCtx, int nThreads, int nGpuLayers);
    [DllImport(Lib)] public static extern int sllm_has_gpu();
    [DllImport(Lib)] public static extern void sllm_unload();
    [DllImport(Lib)] private static extern IntPtr sllm_last_error();
    [DllImport(Lib)] public static extern int sllm_select(int slot);
    [DllImport(Lib)] public static extern int sllm_fork(int src, int dst);
    [DllImport(Lib)] public static extern void sllm_reset();
    [DllImport(Lib)] public static extern int sllm_save([MarshalAs(UnmanagedType.LPUTF8Str)] string path);
    [DllImport(Lib)] public static extern int sllm_restore([MarshalAs(UnmanagedType.LPUTF8Str)] string path);
    [DllImport(Lib)] public static extern int sllm_n_cached();
    [DllImport(Lib)] public static extern int sllm_n_ctx();
    [DllImport(Lib)] public static extern int sllm_append([MarshalAs(UnmanagedType.LPUTF8Str)] string text);
    [DllImport(Lib)] public static extern int sllm_begin(float temp, float topP, int topK, float repeatPenalty, uint seed,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? grammar);
    [DllImport(Lib)] public static extern unsafe int sllm_next(byte* buf, int bufSize);
    [DllImport(Lib)] public static extern unsafe int sllm_meta([MarshalAs(UnmanagedType.LPUTF8Str)] string key, byte* buf, int bufSize);

    public static string LastError() => Marshal.PtrToStringUTF8(sllm_last_error()) ?? "";


    /// <summary>
    /// On desktop, load the library from an explicit path (the project's native/bin). On Android it is
    /// packaged in the APK's lib/ and the default lookup finds it.
    /// </summary>
    public static void UseLibraryPath(string? path)
    {
        // One resolver per assembly: NativeLib's (registered at start-up) loads this path when it's set.
        if (path != null) LlmVoice.NativeLib.Path ??= path;
    }
}

/// <summary>
/// <see cref="IChatModel"/> on llama.cpp, using three native slots (KV-cache sequences):
/// 0 = the conversation. Append-only: this class works out which messages are new since the last call and
///     appends only those, so a turn costs only its new tokens. Any change to earlier history (or to the
///     system prompt/tools) starts it over: LFM2's hybrid layers can't rewind part-way.
/// 1 = the fixed prefix of one-off requests (<see cref="ChatRequest.FixedPrefix"/>), built once.
/// 2 = scratch: a fork of slot 1 per one-off request, so the prefix is never re-read.
/// Calls are serialised: llama.cpp contexts are single-threaded.
/// With a cache directory, the evaluated preamble (system prompt + tools) of slot 0 and the fixed prefix of slot 1
/// are saved to files there, keyed by a hash of model, library and text, so a later run restores them instead of
/// re-reading thousands of tokens. One file per model and kind is kept; a stale or unreadable one is rebuilt.
/// </summary>
public sealed class LlamaChatModel : IChatModel
{
    private const int MainSlot = 0, PrefixSlot = 1, ScratchSlot = 2;
    /// <summary>Bump when a llama.cpp update could change what a saved state means without changing the library file.</summary>
    private const int StateVersion = 1;

    private readonly IChatFormat _format;
    private readonly SemaphoreSlim _gate = new(1, 1);

    private sealed class Slot
    {
        public string? Preamble;
        public readonly List<ChatMessage> InCache = new();
        public string Pending = ""; // text owed before the next message (end of the last assistant turn)
        public void Invalidate() { Preamble = null; InCache.Clear(); Pending = ""; }
    }

    private readonly Slot _main = new();
    private string? _prefixKey; // what slot 1 holds
    private readonly string? _cacheDir;
    private readonly string _modelStem, _modelKey;

    public string Description { get; }
    public int ContextSize { get; }

    private LlamaChatModel(IChatFormat format, string description, int ctx, string? cacheDir, string modelStem, string modelKey)
    {
        _format = format;
        Description = description;
        ContextSize = ctx;
        _cacheDir = cacheDir;
        _modelStem = modelStem;
        _modelKey = modelKey;
    }

    /// <summary>
    /// Load a GGUF model. Blocking (a second or two); call off the main thread. <paramref name="gpuLayers"/> &gt; 0
    /// offloads that many layers to the GPU (only with the desktop CUDA build of the library; tests only).
    /// <paramref name="cacheDir"/>: where evaluated preambles are saved between runs (null: not saved).
    /// </summary>
    public static LlamaChatModel Load(string modelPath, IChatFormat format, int contextSize = 8192, int threads = 0, string? libraryPath = null,
        int gpuLayers = 0, string? cacheDir = null)
    {
        LlamaNative.UseLibraryPath(libraryPath);
        bool gpu = gpuLayers > 0 && LlamaNative.sllm_has_gpu() == 1;
        int r = gpu ? LlamaNative.sllm_load_gpu(modelPath, contextSize, threads, gpuLayers) : LlamaNative.sllm_load(modelPath, contextSize, threads);
        if (r != 0) throw new InvalidOperationException($"llama.cpp: {LlamaNative.LastError()}");
        // Some GGUFs carry a hash in general.name; fall back to the file name then.
        string? meta = Meta("general.name");
        bool usable = meta is { Length: > 0 } && !(meta.Length >= 32 && meta.All(Uri.IsHexDigit));
        string name = usable ? meta! : System.IO.Path.GetFileNameWithoutExtension(modelPath).Replace("-GGUF", "");
        string stem = Path.GetFileNameWithoutExtension(modelPath);
        return new LlamaChatModel(format, $"{name} · llama.cpp {(gpu ? "GPU" : "CPU")}", LlamaNative.sllm_n_ctx(), cacheDir, stem,
            $"{StateVersion}|{FileStamp(modelPath)}|{(libraryPath != null ? FileStamp(libraryPath) : "bundled")}|{(gpu ? "gpu" : "cpu")}");
    }

    private static string FileStamp(string path)
    {
        var f = new FileInfo(path);
        return f.Exists ? $"{f.Name}:{f.Length}:{f.LastWriteTimeUtc.Ticks}" : Path.GetFileName(path);
    }

    private string? StatePath(string kind, string text)
    {
        if (_cacheDir == null || text.Length == 0) return null;
        var hash = System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(_modelKey + "\n" + text));
        return Path.Combine(_cacheDir, $"{_modelStem}-{kind}-{Convert.ToHexString(hash, 0, 8).ToLowerInvariant()}.state");
    }

    /// <summary>Fill the selected (empty) slot with a saved <paramref name="text"/>; false if there is none.</summary>
    private bool RestoreState(string kind, string text)
    {
        if (StatePath(kind, text) is not { } path || !File.Exists(path)) return false;
        if (LlamaNative.sllm_restore(path) > 0) return true;
        try { File.Delete(path); } catch (IOException) { }
        return false;
    }

    /// <summary>Save the selected slot, which holds exactly <paramref name="text"/>, replacing older saves of this kind.</summary>
    private void SaveState(string kind, string text)
    {
        if (StatePath(kind, text) is not { } path) return;
        try
        {
            Directory.CreateDirectory(_cacheDir!);
            foreach (var old in Directory.GetFiles(_cacheDir!, $"{_modelStem}-{kind}-*"))
                if (old != path) File.Delete(old);
            string tmp = path + ".tmp";
            if (LlamaNative.sllm_save(tmp) == 0) File.Move(tmp, path, true);
            else File.Delete(tmp);
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    private static unsafe string? Meta(string key)
    {
        var buf = new byte[256];
        fixed (byte* p = buf)
        {
            int n = LlamaNative.sllm_meta(key, p, buf.Length);
            return n > 0 ? Encoding.UTF8.GetString(buf, 0, Math.Min(n, buf.Length)) : null;
        }
    }

    public Task<AssistantTurn> CompleteAsync(ChatRequest req, Action<string>? onText, CancellationToken cancel) =>
        Task.Run(async () =>
        {
            await _gate.WaitAsync(cancel);
            try { return Complete(req, onText, cancel); }
            finally { _gate.Release(); }
        }, cancel);

    private AssistantTurn Complete(ChatRequest req, Action<string>? onText, CancellationToken cancel)
    {
        var sw = Stopwatch.StartNew();
        string preamble = _format.RenderPreamble(req.System, req.Tools);
        // The identity (name) follows as its own system message: the saved checkpoints hold everything before it.
        string identity = string.IsNullOrEmpty(req.Identity) ? "" : _format.RenderMessage(new ChatMessage(ChatRole.System, req.Identity));
        int promptTokens;
        Slot? slot = null;

        if (req.FixedPrefix is { } fixedCount)
        {
            // 1a. One-off: make sure slot 1 holds preamble + fixed messages, fork it, add the rest.
            var fixedMsgs = req.Messages.Take(fixedCount).ToList();
            var prefix = new StringBuilder(preamble);
            foreach (var m in fixedMsgs) prefix.Append(_format.RenderMessage(m));
            string key = prefix.ToString();
            if (key != _prefixKey)
            {
                _prefixKey = null;
                LlamaNative.sllm_select(PrefixSlot);
                LlamaNative.sllm_reset();
                if (!RestoreState("prefix", key))
                {
                    Append(key, null);
                    SaveState("prefix", key);
                }
                _prefixKey = key;
            }
            Check(LlamaNative.sllm_fork(PrefixSlot, ScratchSlot));
            int before = LlamaNative.sllm_n_cached();
            var rest = new StringBuilder(identity);
            foreach (var m in req.Messages.Skip(fixedCount)) rest.Append(_format.RenderMessage(m));
            rest.Append(_format.AssistantPrefix);
            Append(rest.ToString(), null);
            promptTokens = LlamaNative.sllm_n_cached() - before;
        }
        else
        {
            // 1b. Conversation: bring slot 0 up to date, appending only what is new.
            slot = _main;
            LlamaNative.sllm_select(MainSlot);
            int before = LlamaNative.sllm_n_cached();
            bool reusable = preamble + identity == slot.Preamble && slot.InCache.Count <= req.Messages.Count &&
                            slot.InCache.Zip(req.Messages).All(p => p.First == p.Second);
            var prompt = new StringBuilder();
            if (!reusable)
            {
                LlamaNative.sllm_reset();
                slot.Invalidate();
                before = 0;
                // The preamble goes in on its own (it ends at a special token, so it tokenizes the same either way),
                // from a saved state when there is one.
                if (RestoreState("main", preamble))
                {
                    before = LlamaNative.sllm_n_cached();
                }
                else if (preamble.Length > 0)
                {
                    Append(preamble, slot);
                    SaveState("main", preamble);
                }
                // A new name re-reads only this line (the checkpoint above is name-free).
                if (identity.Length > 0) Append(identity, slot);
                slot.Preamble = preamble + identity;
            }
            prompt.Append(slot.Pending);
            foreach (var m in req.Messages.Skip(slot.InCache.Count)) prompt.Append(_format.RenderMessage(m));
            prompt.Append(_format.AssistantPrefix);
            Append(prompt.ToString(), slot);
            slot.InCache.Clear();
            slot.InCache.AddRange(req.Messages);
            slot.Pending = "";
            promptTokens = LlamaNative.sllm_n_cached() - before;
        }
        double promptSec = sw.Elapsed.TotalSeconds;

        // 2. Generate.
        var s = req.Sampling;
        if (LlamaNative.sllm_begin(s.Temperature, s.TopP, s.TopK, s.RepeatPenalty, s.Seed, null) != 0)
            throw new InvalidOperationException($"llama.cpp: {LlamaNative.LastError()}");
        var raw = new List<byte>();
        var buf = new byte[256];
        int generated = 0;
        bool ended = false;
        var genStart = sw.Elapsed.TotalSeconds;
        string lastVisible = "";
        while (generated < s.MaxTokens && !cancel.IsCancellationRequested)
        {
            int n;
            unsafe { fixed (byte* p = buf) n = LlamaNative.sllm_next(p, buf.Length); }
            if (n == -1) { ended = true; break; }
            if (n < 0)
            {
                Fail(slot);
                if (n == -3) throw new ContextFullException();
                throw new InvalidOperationException($"llama.cpp: {LlamaNative.LastError()}");
            }
            generated++;
            for (int i = 0; i < n; i++) raw.Add(buf[i]);
            if (onText != null && generated % 3 == 0)
            {
                string vis = _format.VisibleText(Utf8(raw));
                if (vis != lastVisible) { lastVisible = vis; onText(vis); }
            }
        }
        string text = Utf8(raw);
        if (onText != null) onText(_format.VisibleText(text));

        // 3. Record what the cache now holds, and what it still owes to close this turn.
        if (slot != null)
        {
            slot.InCache.Add(new ChatMessage(ChatRole.Assistant, text));
            slot.Pending = ended ? _format.AfterEndToken : _format.AssistantSuffix;
        }

        var stats = new GenerationStats(promptTokens, generated, promptSec, sw.Elapsed.TotalSeconds - genStart, !ended);
        return _format.Parse(text, stats);
    }

    private static string Utf8(List<byte> bytes) => Encoding.UTF8.GetString(bytes.ToArray()).Replace("�", "");

    private void Append(string text, Slot? slot)
    {
        int r = LlamaNative.sllm_append(text);
        if (r >= 0) return;
        Fail(slot);
        if (r == -3) throw new ContextFullException();
        throw new InvalidOperationException($"llama.cpp: {LlamaNative.LastError()}");
    }

    /// <summary>
    /// A half-written slot is unusable: empty the selected one so the next call rebuilds it. (Scratch is
    /// rebuilt every call anyway; the prefix key is cleared before the prefix is built.)
    /// </summary>
    private static void Fail(Slot? slot)
    {
        LlamaNative.sllm_reset();
        slot?.Invalidate();
    }

    private static void Check(int r)
    {
        if (r < 0) throw new InvalidOperationException($"llama.cpp: {LlamaNative.LastError()}");
    }

    /// <summary>Waits (briefly) for a running generation to notice cancellation before freeing the model.</summary>
    public void Dispose()
    {
        bool idle = _gate.Wait(TimeSpan.FromSeconds(3));
        LlamaNative.sllm_unload();
        if (idle) _gate.Release();
    }
}
