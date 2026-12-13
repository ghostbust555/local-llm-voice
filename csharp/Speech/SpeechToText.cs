using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Godot;

namespace LlmVoice.Speech;

public enum SttState { Unsupported, NoModel, Downloading, Loading, Ready, Listening, Transcribing, Error }

/// <summary>What turns speech into text (<see cref="SpeechToText.Engine"/>, settings.cfg [speech] engine).</summary>
public enum SttEngine
{
    /// <summary>The phone's own speech recogniser (Android only; the default there).</summary>
    Native,
    /// <summary>NVIDIA Parakeet TDT 0.6B v2 (English) on this device (the desktop default).</summary>
    Parakeet,
    /// <summary>Cohere Transcribe 2 Nano (450M, 14 languages; asked for in English) on this device.</summary>
    Cohere,
}

/// <summary>
/// Voice input for the assistant: the microphone, transcribed by the chosen <see cref="SttEngine"/>. Parakeet and Cohere run on this
/// device through sherpa-onnx (its native runtime ships in the NuGet packages, the Android one included, so a user installs
/// nothing); their models (~660 MB / ~480 MB of ONNX) download into user://models on first use. On a phone the default is the
/// phone's own recogniser (android/java/llmvoice/LlmVoiceSpeech.java); the others record through Godot's microphone like the desktop.
/// Benchmarked on the dev PC's CPU (Ryzen 5600X, 4–6 threads): the two models are level (3 s of speech ~140–160 ms, 26 s ~1.1 s).
/// Press and hold to talk: <see cref="Press"/> starts listening, <see cref="Release"/> finishes the transcript; <see cref="Partial"/>
/// is the transcript so far while it listens (Parakeet re-reads the whole recording every <see cref="PartialEverySeconds"/>; the
/// phone streams its own), and <see cref="Heard"/> gets the final text.
/// </summary>
public partial class SpeechToText : Node
{
    /// <summary>Send what was heard to the assistant at once (off: it's left in the box to edit and send).</summary>
    public const bool AutoSend = true;

    /// <summary>A downloadable model: where from, its folder in user://models, and its files with their sizes (for the progress bar).</summary>
    public sealed record SttModel(SttEngine Engine, string Name, string About, string Url, string DirName, (string name, long bytes)[] Files)
    {
        public long Bytes => Files.Sum(f => f.bytes);
        public string Dir => Path.Combine(ProjectSettings.GlobalizePath("user://models"), DirName);
        public bool Present => Files.All(f => File.Exists(Path.Combine(Dir, f.name)));
    }

    /// <summary>sherpa-onnx's int8 export of nvidia/parakeet-tdt-0.6b-v2.</summary>
    public static readonly SttModel ParakeetModel = new(SttEngine.Parakeet, "Parakeet", "NVIDIA Parakeet TDT 0.6B v2: English",
        "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/main/", "parakeet-tdt-0.6b-v2-int8",
        new[] { ("tokens.txt", 9_400L), ("decoder.int8.onnx", 7_000_000L), ("joiner.int8.onnx", 1_700_000L), ("encoder.int8.onnx", 652_282_309L) });

    /// <summary>CohereLabs/cohere-transcribe-2.0-nano in sherpa-onnx's cohere_transcribe layout, 4-bit weights (pinned revision).</summary>
    public static readonly SttModel CohereModel = new(SttEngine.Cohere, "Cohere", "Cohere Transcribe 2 Nano: 14 languages, used in English",
        "https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int4/resolve/3091c248d38d4a3f4b139c8d08e51c542cc09525/",
        "cohere-transcribe-2.0-nano-int4",
        new[] { ("tokens.txt", 207_432L), ("decoder.onnx", 329_228L), ("decoder.onnx.data", 103_862_272L), ("encoder.onnx", 378_953L), ("encoder.onnx.data", 375_134_208L) });

    private const string SettingsPath = "user://settings.cfg", SettingsSection = "speech";
    /// <summary>Exists while a model loads (a native crash there kills the app; next start falls back, <see cref="Engine"/>).</summary>
    private const string LoadingMarker = "user://stt-loading";
    private static SttEngine? _engine;

    /// <summary>The engine in use: the saved choice, else the phone's own on Android and Parakeet elsewhere.</summary>
    public static SttEngine Engine
    {
        get
        {
            if (_engine is { } e) return e;
            var cfg = new ConfigFile();
            var dflt = Android ? SttEngine.Native : SttEngine.Parakeet;
            e = cfg.Load(SettingsPath) == Error.Ok && Enum.TryParse<SttEngine>(cfg.GetValue(SettingsSection, "engine", dflt.ToString()).AsString(), out var saved) ? saved : dflt;
            if (e == SttEngine.Native && !Android) e = SttEngine.Parakeet;
            if (LlmVoice.Hooks.Arg("stt-engine") is { } a && Enum.TryParse<SttEngine>(a, true, out var forced)) e = forced;   // dev: not saved
            // Crash guard: a model that was loading when the app last died isn't loaded again by itself.
            string guard = ProjectSettings.GlobalizePath(LoadingMarker);
            if (File.Exists(guard))
            {
                try { File.Delete(guard); } catch (IOException) { }
                if (e != SttEngine.Native && e != (Android ? SttEngine.Native : SttEngine.Parakeet))
                {
                    var crashed = e;
                    e = Android ? SttEngine.Native : SttEngine.Parakeet;
                    cfg.SetValue(SettingsSection, "engine", e.ToString());
                    cfg.Save(SettingsPath);
                    LlmVoice.Hooks.Notice($"Speech recognition went back to {(Android ? "the phone's own" : "Parakeet")}: {crashed} crashed while it loaded last time.");
                }
            }
            _engine = e;
            return e;
        }
    }

    /// <summary>The engines this device offers, in the picker's order.</summary>
    public static SttEngine[] Engines => Android ? new[] { SttEngine.Native, SttEngine.Parakeet, SttEngine.Cohere } : new[] { SttEngine.Parakeet, SttEngine.Cohere };

    public static SttModel? ModelOf(SttEngine e) => e switch { SttEngine.Parakeet => ParakeetModel, SttEngine.Cohere => CohereModel, _ => null };
    /// <summary>The current engine's model (null: the phone's own recogniser).</summary>
    public static SttModel? Model => ModelOf(Engine);
    /// <summary>The phone's own recogniser is listening, not a model on this device.</summary>
    public static bool UseNative => Android && Engine == SttEngine.Native;
    public static long ModelBytes => Model?.Bytes ?? 0;

    /// <summary>Use another engine: drops the loaded model and any download, saves the choice; the new one loads now if it's here.</summary>
    public void SetEngine(SttEngine e)
    {
        if (e == Engine || !Engines.Contains(e)) return;
        Cancel();
        if (_req != null && IsInstanceValid(_req)) { _req.CancelRequest(); _req.QueueFree(); }
        _req = null;
        DropModel();
        _engine = e;
        var cfg = new ConfigFile();
        cfg.Load(SettingsPath);
        cfg.SetValue(SettingsSection, "engine", e.ToString());
        cfg.Save(SettingsPath);
        Detail = "";
        DownloadProgress = 0;
        if (UseNative) State = SttState.Ready;
        else if (ModelPresent) Load();
        else State = SttState.NoModel;
        GD.Print($"Speech to text: {e}");
    }

    /// <summary>Desktop: how often the transcript so far is redone while the button is held (each pass reads it all again).</summary>
    public const double PartialEverySeconds = 0.6;
    /// <summary>A press shorter than this was a tap, not talking: it's dropped with a "hold to talk" hint.</summary>
    public const double MinHoldSeconds = 0.35;

    /// <summary>Longest a single recording runs before it stops and transcribes by itself.</summary>
    public const double MaxListenSeconds = 60;

    private static SpeechToText? _i;
    public static SpeechToText I
    {
        get
        {
            if (_i != null && IsInstanceValid(_i)) return _i;
            _i = new SpeechToText { Name = "SpeechToText" };
            // Deferred: the root may be busy (it's first asked for during start-up).
            ((SceneTree)Godot.Engine.GetMainLoop()).Root.CallDeferred(Node.MethodName.AddChild, _i);
            return _i;
        }
    }

    public static bool Android => OS.HasFeature("android");
#if LLMVOICE_STT
    public static bool Supported => Android || !OS.HasFeature("mobile");
#else
    public static bool Supported => Android;
#endif

    public SttState State { get; private set; } = SttState.NoModel;
    public string Detail { get; private set; } = "";
    public double DownloadProgress { get; private set; }
    /// <summary>Microphone level 0–1 while listening (for a meter).</summary>
    public float Level { get; private set; }
    /// <summary>The transcript so far while listening or finishing (empty otherwise).</summary>
    public string Partial { get; private set; } = "";
    /// <summary>Who started this recording (the assistant's Talk button or the floating mic): only it takes the <see cref="Heard"/> text.</summary>
    public object? Owner { get; set; }
    /// <summary>Raised on the main thread with what was heard (never empty).</summary>
    public event Action<string>? Heard;

    public static string ModelDir => Model?.Dir ?? "";
    public static bool ModelPresent => Model?.Present ?? false;
    private static (string name, long bytes)[] Files => Model?.Files ?? Array.Empty<(string, long)>();

    public override void _Ready()
    {
        ProcessMode = ProcessModeEnum.Always;
        if (!Supported) { State = SttState.Unsupported; return; }
        if (UseNative) { State = SttState.Ready; return; }
        if (ModelPresent) Load();
    }

    private double _pressedAt;

    /// <summary>The Talk button goes down: start listening (or, first, download/load the model; on a phone, ask for the mic).</summary>
    public void Press()
    {
        if (!IsInsideTree()) return;
        // The user is about to speak: the assistant stops talking at once (and doesn't talk over them or into the mic).
        TextToSpeech.Hush();
        _pressedAt = Now;
        if (UseNative) { AndroidPress(); return; }
        switch (State)
        {
            case SttState.NoModel or SttState.Error when !ModelPresent: Download(); break;
            case SttState.Error: Load(); break;
            case SttState.Ready when Android && !OS.GetGrantedPermissions().Contains(MicPermission):
                OS.RequestPermission(MicPermission);
                Detail = "allow the microphone, then hold Talk to speak";
                break;
            case SttState.Ready: StartListening(); break;
        }
    }

    /// <summary>The Talk button comes up: finish the transcript and hand it over (a mere tap is dropped).</summary>
    public void Release()
    {
        if (State != SttState.Listening) return;
        if (Now - _pressedAt < MinHoldSeconds) { Cancel(); Detail = "hold Talk while you speak"; return; }
        if (UseNative) { AndroidRelease(); return; }
        StopListening();
    }

    private static double Now => Time.GetTicksMsec() / 1000.0;

    /// <summary>Drop a recording without transcribing it.</summary>
    public void Cancel()
    {
        if (State != SttState.Listening) return;
        Partial = "";
        if (UseNative) { Phone("cancel", Activity()); _heldText = ""; _heldTrace = ""; State = SttState.Ready; return; }
        StopMic();
        _samples.Clear();
        State = SttState.Ready;
    }

    // ───────────── model download ─────────────

    private HttpRequest? _req;
    private int _fileIx;
    private long _doneBytes;

    private void Download()
    {
        if (!Supported || State == SttState.Downloading) return;
        Directory.CreateDirectory(ModelDir);
        _fileIx = 0;
        _doneBytes = 0;
        State = SttState.Downloading;
        Detail = $"{Model!.Name} speech model · ~{ModelBytes / 1_000_000} MB";
        NextFile();
    }

    private void NextFile()
    {
        while (_fileIx < Files.Length && File.Exists(Path.Combine(ModelDir, Files[_fileIx].name))) _doneBytes += Files[_fileIx++].bytes;
        if (_fileIx >= Files.Length) { Load(); return; }
        var (name, bytes) = Files[_fileIx];
        string part = Path.Combine(ModelDir, name + ".part");
        var req = new HttpRequest { DownloadFile = part, UseThreads = true, Timeout = 0, DownloadChunkSize = 1 << 20 };
        _req = req;
        AddChild(req);
        req.RequestCompleted += (result, code, _, _) =>
        {
            if (_req != req) return;
            req.QueueFree();
            _req = null;
            if (result == (long)HttpRequest.Result.Success && code == 200)
            {
                File.Move(part, Path.Combine(ModelDir, name), overwrite: true);
                _doneBytes += bytes;
                _fileIx++;
                NextFile();
            }
            else
            {
                try { File.Delete(part); } catch (IOException) { }
                Fail($"download of {name} failed (result {result}, HTTP {code})");
            }
        };
        var err = req.Request(Model!.Url + name);
        if (err != Error.Ok) Fail($"download failed: {err}");
    }

    public override void _Process(double delta)
    {
        if (_req != null && IsInstanceValid(_req))
            DownloadProgress = Math.Clamp((_doneBytes + _req.GetDownloadedBytes()) / (double)ModelBytes, 0, 1);
        if (UseNative) { AndroidPoll(); return; }
        if (State == SttState.Listening) Pull();
    }

    // ───────────── Android: the system recogniser ─────────────

    /// <summary>What the phone already heard before it stopped on a pause mid-hold (it's restarted while held).</summary>
    private string _heldText = "", _heldTrace = "";
    private const string MicPermission = "android.permission.RECORD_AUDIO";
    private GodotObject? _phoneCls;
    private GodotObject? _activity;

    internal GodotObject? Activity() =>
        _activity ??= Godot.Engine.HasSingleton("AndroidRuntime") ? Godot.Engine.GetSingleton("AndroidRuntime").Call("getActivity").AsGodotObject() : null;

    internal Variant Phone(string method, params Variant[] args)
    {
        _phoneCls ??= JavaClassWrapper.Wrap(LlmVoice.Hooks.AndroidRecognizerClass);
        if (_phoneCls == null) throw new InvalidOperationException("speech bridge missing from this build");
        return _phoneCls.Call(method, args);
    }

    private void AndroidPress()
    {
        try
        {
            switch (State)
            {
                case SttState.Ready or SttState.Error:
                    if (!OS.GetGrantedPermissions().Contains(MicPermission))
                    {
                        OS.RequestPermission(MicPermission);
                        State = SttState.Ready;
                        Detail = "allow the microphone, then hold Talk to speak";
                        return;
                    }
                    if (Activity() is not { } a) { Fail("no Android activity"); return; }
                    if (!Phone("available", a).AsBool()) { Fail("no speech recogniser on this phone"); return; }
                    Phone("start", a);
                    State = SttState.Listening;
                    Detail = "";
                    Partial = "";
                    break;
            }
        }
        catch (Exception e) { Fail(e.Message); }
    }

    private void AndroidRelease()
    {
        try { Phone("stop", Activity()!); State = SttState.Transcribing; }
        catch (Exception e) { Fail(e.Message); }
    }

    private void AndroidPoll()
    {
        if (State is not (SttState.Listening or SttState.Transcribing)) return;
        try
        {
            string st = Phone("state").AsString();
            Level = State == SttState.Listening ? Phone("level").AsSingle() : 0;
            Partial = (_heldText + " " + Phone("partial").AsString()).Trim();
            // It stops by itself on a long pause: keep listening while the button is still held.
            if (st == "done" && State == SttState.Listening)
            {
                string got = Phone("text").AsString().Trim();
                if (got.Length > 0) _heldText = (_heldText + " " + got).Trim();
                _heldTrace += Phone("trace").AsString() + " | restart: ";
                Phone("reset");
                Phone("start", Activity()!);
                return;
            }
            if (st == "done")
            {
                string text = (_heldText + " " + Phone("text").AsString()).Trim();
                _heldText = "";
                string trace = _heldTrace + Phone("trace").AsString();
                _heldTrace = "";
                GD.Print("Speech (phone): " + trace);
                Phone("reset");
                Partial = "";
                State = SttState.Ready;
                if (text.Length > 0) { Detail = ""; Heard?.Invoke(text); }
                else Detail = "didn't catch that";   // why is in the log (the trace above)
            }
            else if (st == "error")
            {
                string why = Phone("text").AsString();
                Phone("reset");
                Fail(why, tell: false);   // one utterance (no match, silence): not worth a notice
            }
        }
        catch (Exception e) { Fail(e.Message); }
    }

    private void Fail(string why, bool tell = true)
    {
        State = SttState.Error;
        Detail = why;
        GD.PrintErr("Speech to text: " + why);
        if (tell) LlmVoice.Hooks.Notice($"Speech input is unavailable ({why}). You can still type.");
    }

    // ───────────── the recogniser ─────────────

#if LLMVOICE_STT
    private SherpaOnnx.OfflineRecognizer? _rec;
#endif
    private bool _loaded;
    private int _loadGen;
    private readonly object _decodeGate = new();

    /// <summary>
    /// Cohere's export asks MatMulNBits for int8 compute (accuracy_level 4). On ARM that takes ONNX Runtime 1.28.2's KleidiAI
    /// packing, which crashes (a null scales pointer: the decoder's weights sit in an If subgraph's outer scope) on a Pixel 9.
    /// Level 1 (fp32 compute, the 4-bit weights unchanged) avoids it: same words, ~25% slower on the desktop. Patched in place:
    /// the attribute's bytes are the same length, so nothing else in the file moves. Idempotent.
    /// </summary>
    private static void FloatCompute(string onnxPath)
    {
        byte[] from = System.Text.Encoding.ASCII.GetBytes("\n\u000eaccuracy_level\u0018\u0004");
        var b = File.ReadAllBytes(onnxPath);
        int n = 0;
        for (int i = 0; i + from.Length <= b.Length; i++)
        {
            if (b[i] != from[0] || !b.AsSpan(i, from.Length).SequenceEqual(from)) continue;
            b[i + from.Length - 1] = 1;
            n++;
            i += from.Length - 1;
        }
        if (n == 0) return;
        File.WriteAllBytes(onnxPath + ".tmp", b);
        File.Move(onnxPath + ".tmp", onnxPath, overwrite: true);
        GD.Print($"Speech to text: {Path.GetFileName(onnxPath)}: {n} MatMulNBits set to fp32 compute");
    }

    /// <summary>Let go of the loaded model (another engine was picked).</summary>
    private void DropModel()
    {
        _loadGen++;
        _loaded = false;
#if LLMVOICE_STT
        lock (_decodeGate) { _rec?.Dispose(); _rec = null; }
#endif
    }

    private void Load()
    {
#if LLMVOICE_STT
        if (Model is not { } model) return;
        State = SttState.Loading;
        Detail = "loading the speech model";
        string dir = model.Dir;
        int gen = ++_loadGen;
        string marker = ProjectSettings.GlobalizePath(LoadingMarker);
        Task.Run(() =>
        {
            try
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                if (model.Engine == SttEngine.Cohere) foreach (var g in new[] { "encoder.onnx", "decoder.onnx" }) FloatCompute(Path.Combine(dir, g));
                File.WriteAllText(marker, model.Engine.ToString());
                var c = new SherpaOnnx.OfflineRecognizerConfig();
                c.FeatConfig.SampleRate = 16000;
                c.ModelConfig.Tokens = Path.Combine(dir, "tokens.txt");
                // Half the cores (the phone's: its 4 fast ones, roughly), at most 8.
                c.ModelConfig.NumThreads = Math.Clamp(System.Environment.ProcessorCount / 2, 1, 8);
                c.ModelConfig.Provider = "cpu";
                c.DecodingMethod = "greedy_search";
                if (model.Engine == SttEngine.Cohere)
                {
                    c.FeatConfig.FeatureDim = 128;
                    c.ModelConfig.CohereTranscribe.Encoder = Path.Combine(dir, "encoder.onnx");
                    c.ModelConfig.CohereTranscribe.Decoder = Path.Combine(dir, "decoder.onnx");
                    c.ModelConfig.CohereTranscribe.Language = "en";   // this export has no language detection
                    c.ModelConfig.CohereTranscribe.UseItn = 1;         // the clean transcript (no ums, false starts)
                }
                else
                {
                    c.FeatConfig.FeatureDim = 80;
                    c.ModelConfig.Transducer.Encoder = Path.Combine(dir, "encoder.int8.onnx");
                    c.ModelConfig.Transducer.Decoder = Path.Combine(dir, "decoder.int8.onnx");
                    c.ModelConfig.Transducer.Joiner = Path.Combine(dir, "joiner.int8.onnx");
                    c.ModelConfig.ModelType = "nemo_transducer";
                }
                var rec = new SherpaOnnx.OfflineRecognizer(c);
                try { File.Delete(marker); } catch (IOException) { }
                GD.Print($"Speech to text: {model.Name} loaded in {sw.Elapsed.TotalSeconds:0.0} s ({c.ModelConfig.NumThreads} threads)");
                Callable.From(() =>
                {
                    if (gen != _loadGen) { rec.Dispose(); return; }   // the engine changed while it loaded
                    _rec = rec; _loaded = true; State = SttState.Ready; Detail = "";
                }).CallDeferred();
            }
            catch (Exception e)
            {
                try { File.Delete(marker); } catch (IOException) { }
                string msg = e is DllNotFoundException ? "speech library missing for this platform" : e.Message;
                Callable.From(() => Fail(msg)).CallDeferred();
            }
        });
#else
        State = SttState.Unsupported;
#endif
    }

    /// <summary>Transcribe mono samples at any rate (sherpa-onnx resamples to 16 kHz). Blocking: call off the main thread.</summary>
    public string Transcribe(float[] mono, int sampleRate)
    {
#if LLMVOICE_STT
        if (_rec == null || mono.Length == 0) return "";
        lock (_decodeGate)   // one decode at a time: a partial pass may still be running when the final one starts
        {
            using var s = _rec.CreateStream();
            s.AcceptWaveform(sampleRate, mono);
            _rec.Decode(s);
            return s.Result.Text.Trim();
        }
#else
        return "";
#endif
    }

    /// <summary>Dev (--stt-file=x.wav): download/load the model if needed, transcribe a 16-bit PCM WAV, print it, quit.</summary>
    public async void TranscribeFileAndQuit(string path)
    {
        if (!IsInsideTree()) await ToSignal(this, Node.SignalName.Ready);
        var tree = GetTree();
        while (State is SttState.NoModel or SttState.Downloading or SttState.Loading)
        {
            if (State == SttState.NoModel) Press();
            await ToSignal(tree.CreateTimer(1), Timer.SignalName.Timeout);
            if (State == SttState.Downloading) GD.Print($"[stt] downloading {DownloadProgress * 100:0}%");
        }
        if (State != SttState.Ready) { GD.Print($"[stt] {State}: {Detail}"); tree.Quit(); return; }
        var (mono, rate) = ReadWav(path);
        if (LlmVoice.Hooks.Flag("stt-stream"))
        {
            // As if held while the file plays: fed in real time, partial transcripts as they come, then let go.
            _samples.Clear(); _partialAt = 0; _rate = rate; _take++; Partial = "";
            State = SttState.Listening;
            Heard += t => { GD.Print($"[stt] heard: \"{t}\""); tree.Quit(); };
            string last = "";
            var t0 = Now;
            int fed = 0;
            while (fed < mono.Length)
            {
                await ToSignal(tree, SceneTree.SignalName.ProcessFrame);
                int upTo = Math.Min(mono.Length, (int)((Now - t0) * rate));
                for (; fed < upTo; fed++) _samples.Add(mono[fed]);
                MaybePartial();
                if (Partial != last) { last = Partial; GD.Print($"[stt] {Now - t0:0.0}s partial: \"{Partial}\""); }
            }
            var rel = Now;
            StopListening();
            while (State == SttState.Transcribing) await ToSignal(tree, SceneTree.SignalName.ProcessFrame);
            GD.Print($"[stt] final took {Now - rel:0.00} s after letting go");
            return;
        }
        var sw = System.Diagnostics.Stopwatch.StartNew();
        string text = await Task.Run(() => Transcribe(mono, rate));
        GD.Print($"[stt] {mono.Length / (double)rate:0.0} s of audio in {sw.Elapsed.TotalSeconds:0.00} s: \"{text}\"");
        tree.Quit();
    }

    private static (float[] mono, int rate) ReadWav(string path)
    {
        var b = File.ReadAllBytes(path);
        int ch = BitConverter.ToInt16(b, 22), rate = BitConverter.ToInt32(b, 24), bits = BitConverter.ToInt16(b, 34);
        int i = 12;
        while (i + 8 <= b.Length && System.Text.Encoding.ASCII.GetString(b, i, 4) != "data") i += 8 + BitConverter.ToInt32(b, i + 4);
        int start = i + 8, n = (b.Length - start) / (bits / 8) / ch;
        var mono = new float[n];
        for (int k = 0; k < n; k++)
        {
            float sum = 0;
            for (int c = 0; c < ch; c++) sum += BitConverter.ToInt16(b, start + (k * ch + c) * 2) / 32768f;
            mono[k] = sum / ch;
        }
        return (mono, rate);
    }

    // ───────────── the microphone ─────────────

    private const string Bus = "LlmVoiceMic";
    private AudioStreamPlayer? _mic;
    private AudioEffectCapture? _capture;
    private readonly List<float> _samples = new();
    private bool _partialBusy;
    private int _partialAt, _take, _rate = 48000;
    private double _listenStarted;

    private void StartListening()
    {
        if (!_loaded) return;
        int bus = AudioServer.GetBusIndex(Bus);
        if (bus < 0)
        {
            AudioServer.AddBus();
            bus = AudioServer.BusCount - 1;
            AudioServer.SetBusName(bus, Bus);
            AudioServer.AddBusEffect(bus, new AudioEffectCapture { BufferLength = 2 });
            AudioServer.SetBusVolumeDb(bus, -80);   // captured before the volume: heard by the assistant, not played back
        }
        _capture = (AudioEffectCapture)AudioServer.GetBusEffect(bus, 0);
        _capture.ClearBuffer();
        _mic ??= new AudioStreamPlayer { Stream = new AudioStreamMicrophone(), Bus = Bus };
        if (_mic.GetParent() == null) AddChild(_mic);
        _mic.Play();
        _samples.Clear();
        _partialAt = 0;
        _rate = (int)AudioServer.GetMixRate();
        _take++;
        Partial = "";
        _listenStarted = Now;
        State = SttState.Listening;
        Detail = "";
    }

    private void Pull()
    {
        if (_capture == null) return;
        int n = _capture.GetFramesAvailable();
        if (n > 0)
        {
            var frames = _capture.GetBuffer(n);
            float peak = 0;
            foreach (var f in frames)
            {
                float m = (f.X + f.Y) * 0.5f;
                _samples.Add(m);
                peak = Math.Max(peak, Math.Abs(m));
            }
            Level = Mathf.Lerp(Level, Math.Min(1, peak * 3), 0.5f);
        }
        MaybePartial();
        if (Now - _listenStarted > MaxListenSeconds) StopListening();
    }

    /// <summary>The transcript so far: read the whole recording again in the background, one pass at a time.</summary>
    private void MaybePartial()
    {
        int rate = _rate;
        if (!_partialBusy && _samples.Count - _partialAt >= PartialEverySeconds * rate)
        {
            _partialBusy = true;
            _partialAt = _samples.Count;
            var audio = _samples.ToArray();
            int take = ++_take;
            Task.Run(() =>
            {
                string text;
                try { text = Transcribe(audio, rate); } catch (Exception) { text = ""; }
                Callable.From(() =>
                {
                    _partialBusy = false;
                    if (take == _take && State == SttState.Listening && text.Length > 0) Partial = text;
                }).CallDeferred();
            });
        }
    }

    private void StopMic()
    {
        _mic?.Stop();
        Level = 0;
    }

    private void StopListening()
    {
        Pull();
        StopMic();
        var audio = _samples.ToArray();
        _samples.Clear();
        int rate = _rate;
        State = SttState.Transcribing;
        Task.Run(() =>
        {
            string text;
            try { text = Transcribe(audio, rate); }
            catch (Exception e) { text = ""; GD.PrintErr("Speech to text: " + e.Message); }
            Callable.From(() =>
            {
                State = SttState.Ready;
                Partial = "";
                if (text.Length > 0) { Detail = ""; Heard?.Invoke(text); }
                else Detail = "didn't catch that";
            }).CallDeferred();
        });
    }
}
