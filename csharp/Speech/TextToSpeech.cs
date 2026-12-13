using System;
using System.Collections.Concurrent;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using LlmVoice.Llm;

namespace LlmVoice.Speech;

public enum TtsState { NoModel, Downloading, Loading, Ready, Error }

/// <summary>
/// Voice: its replies read aloud by Zyphra's ZONOS3-Mini on this device (desktop and Android), through
/// llama.cpp's audio generation in libllmvoice (native/src/llmvoice_tts.cpp). The model (~2 GB: the Q8 backbone and
/// the F32 codec/voices mmproj, ggml-org/ZONOS3-Mini-GGUF) downloads at run time into user://models/zonos3-mini when the
/// user turns the voice on. Generation runs on its own thread a sentence at a time and streams into an
/// <see cref="AudioStreamGenerator"/>, so speech starts after the first frames. A new message or holding Talk stops it.
/// </summary>
public partial class TextToSpeech : Node
{
    /// <summary>The assistant's own voice: a predefined one of the release.</summary>
    public const string DefaultVoice = "Imogen_en-British_F_1";
    /// <summary>Clips to clone a voice from (wav, mp3, ogg, flac; the first 60 s are used): user://voices, one voice per file,
    /// named by the file (the app's voice settings). Not shipped: put there on the device.</summary>
    public static string VoicesDir => ProjectSettings.GlobalizePath("user://voices");
    private static readonly string[] ClipExts = { ".wav", ".mp3", ".ogg", ".flac" };

    /// <summary>Every voice to pick from: (shown name, what stts_begin takes: a voice name or a clip's path).</summary>
    public static System.Collections.Generic.List<(string name, string id)> Voices()
    {
        var list = new System.Collections.Generic.List<(string, string)> { ("Imogen (British)", DefaultVoice) };
        if (Directory.Exists(VoicesDir))
            foreach (var f in Directory.GetFiles(VoicesDir).Where(f => ClipExts.Contains(Path.GetExtension(f).ToLowerInvariant())).OrderBy(f => f))
                list.Add((Path.GetFileNameWithoutExtension(f), f));
        return list;
    }

    public const int MaxVoiceNameLength = 40;
    /// <summary>Voices added, renamed or deleted (the settings page redraws).</summary>
    public static event Action? VoicesChanged;

    /// <summary>A voice name fit for a file name: no path or reserved characters, trimmed, not too long. "" if nothing's left.</summary>
    public static string CleanVoiceName(string name)
    {
        var bad = Path.GetInvalidFileNameChars().Concat(new[] { '/', '\\', ':', '*', '?', '"', '<', '>', '|' }).ToHashSet();
        string s = new string(name.Where(c => !bad.Contains(c) && !char.IsControl(c)).ToArray()).Trim().Trim('.');
        return s.Length > MaxVoiceNameLength ? s[..MaxVoiceNameLength].Trim() : s;
    }

    /// <summary>The clip's type from its first bytes (a picked file on Android may have no extension). Null: not audio we read.</summary>
    private static string? ClipExt(byte[] b, string path)
    {
        if (b.Length >= 12 && b[0] == 'R' && b[1] == 'I' && b[2] == 'F' && b[3] == 'F' && b[8] == 'W' && b[9] == 'A') return ".wav";
        if (b.Length >= 4 && b[0] == 'O' && b[1] == 'g' && b[2] == 'g' && b[3] == 'S') return ".ogg";
        if (b.Length >= 4 && b[0] == 'f' && b[1] == 'L' && b[2] == 'a' && b[3] == 'C') return ".flac";
        if (b.Length >= 3 && b[0] == 'I' && b[1] == 'D' && b[2] == '3') return ".mp3";
        if (b.Length >= 2 && b[0] == 0xFF && (b[1] & 0xE0) == 0xE0) return ".mp3";   // an MPEG frame
        string e = Path.GetExtension(path).ToLowerInvariant();
        return ClipExts.Contains(e) ? e : null;
    }

    /// <summary>A new voice from a sample clip (any path Godot can read, including an Android picker's content:// one),
    /// copied into <see cref="VoicesDir"/> under <paramref name="name"/>. Returns an error, or null when added.</summary>
    public static string? AddVoice(string source, string name)
    {
        name = CleanVoiceName(name);
        if (name.Length == 0) return "give it a name";
        if (Voices().Any(v => string.Equals(v.name, name, StringComparison.OrdinalIgnoreCase))) return $"there's already a voice called {name}";
        byte[] bytes = Godot.FileAccess.GetFileAsBytes(source);
        if (bytes.Length == 0) return "couldn't read that file";
        if (ClipExt(bytes, source) is not { } ext) return "that isn't a wav, mp3, ogg or flac file";
        Directory.CreateDirectory(VoicesDir);
        File.WriteAllBytes(Path.Combine(VoicesDir, name + ext), bytes);
        VoicesChanged?.Invoke();
        return null;
    }

    /// <summary>Rename a cloned voice's clip (a built-in voice can't be). Returns an error, or null when done.</summary>
    public string? RenameVoice(string id, string name)
    {
        name = CleanVoiceName(name);
        if (!id.Contains('/') || !File.Exists(id)) return "only added voices can be renamed";
        if (name.Length == 0) return "give it a name";
        string to = Path.Combine(VoicesDir, name + Path.GetExtension(id));
        if (to == id) return null;
        if (Voices().Any(v => v.id != id && string.Equals(v.name, name, StringComparison.OrdinalIgnoreCase))) return $"there's already a voice called {name}";
        File.Move(id, to);
        if (Voice == id) Choose(to);
        VoicesChanged?.Invoke();
        return null;
    }

    /// <summary>Delete a cloned voice's clip; if it was the one in use, back to the default.</summary>
    public void DeleteVoice(string id)
    {
        if (!id.Contains('/')) return;
        try { File.Delete(id); } catch (IOException e) { GD.PrintErr("Voice: couldn't delete " + id + ": " + e.Message); }
        if (Voice == id) Choose(DefaultVoice);
        VoicesChanged?.Invoke();
    }

    /// <summary>The voice in use, kept in settings (no sample line: <see cref="SetVoice"/> is the user picking one).</summary>
    private void Choose(string id)
    {
        Voice = id;
        _level?.Reset();
        var cfg = new ConfigFile();
        cfg.Load(SettingsPath);
        cfg.SetValue("voice", "voice", id.Contains('/') ? "clip:" + Path.GetFileName(id) : id);
        cfg.Save(SettingsPath);
    }

    /// <summary>The chosen voice (a voice name or a clip's path), kept in settings; the default if its clip is gone.</summary>
    public string Voice { get; private set; } = DefaultVoice;

    /// <summary>Run the voice on the GPU or the CPU: kept, and the model reloaded if it's loaded.</summary>
    /// <summary>Exists only while a GPU load is under way: still there at start-up means that load crashed the app.</summary>
    private static string GpuTryingPath => ProjectSettings.GlobalizePath("user://voice-gpu-trying");

    public void SetGpu(bool on)
    {
        UseGpu = on;
        var cfg = new ConfigFile();
        cfg.Load(SettingsPath);
        cfg.SetValue("voice", "gpu", on);
        cfg.Save(SettingsPath);
        if (State != TtsState.Ready) return;
        Stop();
        Load();
    }

    public void SetVoice(string id)
    {
        Choose(id);   // a different voice also has its own level
        Stop();
        if (Enabled && State == TtsState.Ready) { Prepare(); Speak("This is how I sound now, Captain."); }
    }
    /// <summary>Speaking rate relative to the model's own (1 = as is).</summary>
    public const float Speed = 1.0f;
    /// <summary>CPU threads generating speech: Android's big and middle cores, half the desktop's.</summary>
    public static int Threads => OS.HasFeature("android") ? AndroidThreads : Math.Clamp(System.Environment.ProcessorCount / 2, 1, 8);
    public const int AndroidThreads = 4;
    /// <summary>The voice's threads as one persistent pool on the fastest cores (Android). Measured with the voice
    /// benchmark app (native/ttsbench) on a Pixel 9 Pro: 1.15× → 1.64× real time (ggml otherwise starts fresh threads for
    /// every graph, and they land on the slow cores); with the Q8 codec, 2.8×. Busy-polling and priority didn't help.</summary>
    public static bool PinnedPool => OS.HasFeature("android");
    /// <summary>Load the codec/heads mmproj as Q8_0, converted once on the device from the downloaded F32 (which is then
    /// deleted): on the phone the codec and heads run ~2× faster, 356 MB instead of 1.1 GB.</summary>
    public const bool QuantizeCodec = true;
    public const string CodecQ8File = "mmproj-ZONOS3-Mini-Q8_0.gguf";
    /// <summary>Default for "run on the GPU" (the app's voice settings): the phone's GPU through Vulkan. The desktop's plain
    /// library has no GPU backend, so there it's CPU whatever this says.</summary>
    public static bool GpuByDefault => false;   // Pixel 9 Pro: on the GPU (Mali, Vulkan) speech took 3–4× as long as it plays; the CPU keeps up near real time
    /// <summary>The user's choice (settings.cfg [voice] gpu), and whether the loaded voice really is on the GPU.</summary>
    public bool UseGpu { get; private set; }
    public bool OnGpu { get; private set; }
    /// <summary>Thread counts tried on the first sentences spoken on a device (one each); the fastest is kept in settings.</summary>
    private static readonly int[] TryThreads = { 4, 3, 2 };
    /// <summary>The kept thread count (0: not tuned yet), the tuning so far (threads → seconds per frame), and the
    /// measured generation time per second of audio (smoothed, kept), which sets how much is buffered before playing.</summary>
    private int _tunedThreads;
    private readonly System.Collections.Generic.Dictionary<int, double> _tuning = new();
    private double _rtf;
    /// <summary>Seconds of audio to have made before playback starts (set per reply).</summary>
    private double _lead;
    /// <summary>Lead never below this (a sentence's prompt pause, jitter) or above this.</summary>
    public const double MinLeadSeconds = 0.35, MaxLeadSeconds = 12;
    /// <summary>The model's typical pace (UTF-8 bytes of text per second of speech), to guess a reply's length.</summary>
    private const double BytesPerSecond = 15;
    private long _pendingSamples;
    public const string ModelUrl = "https://huggingface.co/ggml-org/ZONOS3-Mini-GGUF/resolve/main/";
    public const string ModelDirName = "zonos3-mini";
    private static readonly (string name, long bytes)[] Files =
    {
        ("mmproj-ZONOS3-Mini-F32.gguf", 1_142_502_880), ("ZONOS3-Mini-Q8_0.gguf", 854_726_208),
    };
    public static long ModelBytes => Files.Sum(f => f.bytes);
    public static string ModelDir => Path.Combine(ProjectSettings.GlobalizePath("user://models"), ModelDirName);
    public static bool ModelPresent => Files.All(f => Have(f.name));
    /// <summary>A model file is here (the F32 mmproj also counts as here once it's been converted to Q8).</summary>
    private static bool Have(string name) => File.Exists(Path.Combine(ModelDir, name))
        || (QuantizeCodec && name == Files[0].name && File.Exists(Path.Combine(ModelDir, CodecQ8File)));

    private const string SettingsPath = "user://settings.cfg";

    private static TextToSpeech? _i;
    public static TextToSpeech I
    {
        get
        {
            if (_i != null && IsInstanceValid(_i)) return _i;
            _i = new TextToSpeech { Name = "TextToSpeech" };
            ((SceneTree)Engine.GetMainLoop()).Root.CallDeferred(Node.MethodName.AddChild, _i);
            return _i;
        }
    }

    public TtsState State { get; private set; } = TtsState.NoModel;
    public string Detail { get; private set; } = "";
    public double DownloadProgress { get; private set; }
    /// <summary>The assistant speaks its replies (the user's toggle, kept in settings).</summary>
    public bool Enabled { get; private set; }
    /// <summary>Audio is playing or still being made.</summary>
    public bool Speaking => _busy || _queue.Count > 0 || _pending.Count > 0 || _playing;

    public override void _Ready()
    {
        ProcessMode = ProcessModeEnum.Always;
        var cfg = new ConfigFile();
        bool ok = cfg.Load(SettingsPath) == Error.Ok;
        Enabled = ok && cfg.GetValue("voice", "speak", false).AsBool() && !LlmVoice.Hooks.Flag("no-voice");   // --no-voice: silent dev runs (videos)
        _tunedThreads = ok ? cfg.GetValue("voice", "threads", 0).AsInt32() : 0;
        UseGpu = ok ? cfg.GetValue("voice", "gpu", GpuByDefault).AsBool() : GpuByDefault;
        if (LlmVoice.Hooks.Arg("tts-gpu") is { } g) UseGpu = g != "0";
        if (File.Exists(GpuTryingPath))
        {
            // The last GPU load never came back: it took the app down (a Galaxy Tab Active4 Pro's Adreno driver and
            // Godot's renderer don't share well). Back to the CPU, so it doesn't crash again on every launch.
            try { File.Delete(GpuTryingPath); } catch (IOException) { }
            if (UseGpu)
            {
                GD.PrintErr("Voice: the GPU load crashed last time; using the CPU");
                SetGpu(false);
                LlmVoice.Hooks.Notice("The voice crashed the app on this device's GPU, so it's back on the CPU.");
            }
        }
        _rtf = ok ? cfg.GetValue("voice", "rtf", 0.8).AsDouble() : 0.8;
        string v = ok ? cfg.GetValue("voice", "voice", DefaultVoice).AsString() : DefaultVoice;
        Voice = v.StartsWith("clip:") ? Path.Combine(VoicesDir, v[5..]) : v;
        if (LlmVoice.Hooks.Arg("tts-voice") is { } dv) Voice = Voices().FirstOrDefault(x => x.name == dv || x.id == dv).id ?? dv;
        if (Voice.Contains('/') && !File.Exists(Voice)) Voice = DefaultVoice;
        // Voice on but no model (e.g. its download was cut off when the app closed): fetch it again instead of staying silent.
        if (Enabled) { if (ModelPresent) Load(); else Download(); }
    }

    /// <summary>The Voice button: on (downloading the model first if needed) or off.</summary>
    public void Toggle()
    {
        if (!IsInsideTree()) return;
        Enabled = !Enabled;
        var cfg = new ConfigFile();
        cfg.Load(SettingsPath);
        cfg.SetValue("voice", "speak", Enabled);
        cfg.Save(SettingsPath);
        if (!Enabled) { Stop(); return; }
        if (State is TtsState.NoModel or TtsState.Error) { if (ModelPresent) Load(); else Download(); }
    }

    // ───────────── speaking ─────────────

    /// <summary>Sentences waiting to be spoken, PCM made but not yet handed to the player, and the job's cancel flag.</summary>
    private readonly ConcurrentQueue<string> _queue = new();
    /// <summary>The native model does one thing at a time (speaking, or preparing a cloned voice).</summary>
    private readonly object _native = new();
    /// <summary>A cloned voice is being encoded (once per clip and session: several seconds; on a phone, more).</summary>
    public bool Preparing { get; private set; }
    private readonly ConcurrentQueue<float[]> _pending = new();
    private int _generation;
    private volatile bool _busy;
    private bool _playing;
    private AudioStreamPlayer? _player;
    private AudioStreamGeneratorPlayback? _playback;
    private float[]? _carry;
    private int _carryAt;
    private int _rate, _channels;

    /// <summary>Read text aloud (after anything already queued).</summary>
    public void Speak(string text)
    {
        if (State != TtsState.Ready) return;
        if (Silent(fresh: true)) { GD.Print("Voice: volume is 0, not speaking"); return; }
        string plain = Plain(text);
        if (!_playing)
        {
            // Enough made before it starts that it never runs dry: what generating slower than real time would lose
            // over the whole reply, plus a margin for each sentence's prompt.
            double audio = System.Text.Encoding.UTF8.GetByteCount(plain) / BytesPerSecond;
            _lead = Math.Min(Math.Max(0, (_rtf - 1) * audio) + MinLeadSeconds, MaxLeadSeconds);
        }
        foreach (var s in Sentences(plain)) _queue.Enqueue(s);
        if (!_busy) StartWorker();
    }

    /// <summary>Stop talking if a voice exists (without creating one): the user started speaking.</summary>
    public static void Hush() { if (_i != null && IsInstanceValid(_i)) _i.Stop(); }

    /// <summary>Stop talking now (dropping what's queued).</summary>
    public void Stop()
    {
        Interlocked.Increment(ref _generation);
        while (_queue.TryDequeue(out _)) { }
        while (_pending.TryDequeue(out _)) { }
        Interlocked.Exchange(ref _pendingSamples, 0);
        _carry = null;
        _player?.Stop();
        _playback = null;
        _playing = false;
    }

    /// <summary>Evens out loudness between sentences (made on the generator thread, one at a time under _native).</summary>
    private SpeechLevel? _level;

    private void StartWorker()
    {
        _busy = true;
        int gen = _generation;
        string voice = Voice;
        Task.Run(() =>
        {
            var buf = new float[16384];
            try
            {
                while (gen == _generation && _queue.TryDequeue(out var sentence))
                {
                    Monitor.Enter(_native);
                    try {
                    // Not tuned yet: this sentence tries the next thread count.
                    int trying = _tunedThreads == 0 && !OnGpu ? TryThreads.FirstOrDefault(t => !_tuning.ContainsKey(t)) : 0;
                    if (trying > 0) TtsNative.stts_set_threads(trying);
                    if (TtsNative.stts_begin(sentence, voice, "en", Speed) != 0) { GD.PrintErr("Voice: " + TtsNative.LastError()); continue; }
                    _level?.BeginSentence();
                    int made = 0;
                    for (;;)
                    {
                        if (gen != _generation) break;
                        int n = TtsNative.stts_next(buf, buf.Length);
                        if (n == -1) break;
                        if (n < 0) { GD.PrintErr("Voice: " + TtsNative.LastError()); break; }
                        if (n > 0) { _level?.Process(buf, n); _pending.Enqueue(buf[..n]); Interlocked.Add(ref _pendingSamples, n); made += n; }
                    }
                    if (gen != _generation) break;
                    if (OnGpu && File.Exists(GpuTryingPath)) try { File.Delete(GpuTryingPath); } catch (IOException) { }
                    GD.Print("Voice" + (OnGpu ? " (GPU)" : "") + (trying > 0 ? $" ({trying} threads)" : "") + ": " + TtsNative.Timings(made / _channels, _rate)
                             + (_level is { } lv && !float.IsNaN(lv.LevelDb) ? $" · came out at {lv.LevelDb:0} dB, gain {lv.GainDb:+0;-0} dB" : ""));
                    TtsNative.stts_timings(out double tp, out double tf, out double tc, out int nf);
                    double secs = made / (double)Math.Max(1, _rate * _channels);
                    if (secs > 0.5) _rtf = 0.6 * _rtf + 0.4 * ((tp + tf + tc) / secs);
                    if (trying > 0 && nf > 10) _tuning[trying] = tf / nf;
                    if (trying > 0 && _tuning.Count == TryThreads.Length)
                    {
                        _tunedThreads = _tuning.MinBy(kv => kv.Value).Key;
                        TtsNative.stts_set_threads(_tunedThreads);
                        GD.Print($"Voice: {_tunedThreads} threads is fastest here ({string.Join(", ", _tuning.Select(kv => $"{kv.Key}: {kv.Value * 1000:0} ms/frame"))})");
                    }
                    Callable.From(SaveTuning).CallDeferred();
                    } finally { Monitor.Exit(_native); }
                }
            }
            catch (Exception e) { GD.PrintErr("Voice: " + e.Message); }
            finally { _busy = false; }
            // More may have been queued while it finished.
            Callable.From(() => { if (!_busy && !_queue.IsEmpty && State == TtsState.Ready) StartWorker(); }).CallDeferred();
        });
    }

    public override void _Process(double delta)
    {
        // Turned down to nothing mid-reply: stop making it.
        if (Speaking && Silent()) { GD.Print("Voice: volume went to 0, stopped"); Stop(); }
        if (_req != null && IsInstanceValid(_req))
            DownloadProgress = Math.Clamp((_doneBytes + _req.GetDownloadedBytes()) / (double)ModelBytes, 0, 1);
        Feed();
    }

    /// <summary>Hand made audio to the player, as much as its buffer takes.</summary>
    private void Feed()
    {
        if (_rate <= 0) return;
        if (_carry == null && _pending.IsEmpty)
        {
            // Done when the buffer has drained.
            if (_playing && !_busy && _queue.IsEmpty && _playback != null && _playback.GetFramesAvailable() >= _bufferFrames - 64) { _player!.Stop(); _playback = null; _playing = false; }
            return;
        }
        if (_player == null)
        {
            _player = new AudioStreamPlayer { Stream = new AudioStreamGenerator { MixRate = _rate, BufferLength = 1.0f }, Bus = LlmVoice.Hooks.VoiceBus };
            AddChild(_player);
        }
        if (_playback == null)
        {
            // Not until enough is made (unless that's all there will be).
            double made = Interlocked.Read(ref _pendingSamples) / (double)(_rate * _channels);
            if (made < _lead && (_busy || !_queue.IsEmpty)) return;
            _player.Play();
            _playback = (AudioStreamGeneratorPlayback)_player.GetStreamPlayback();
            _bufferFrames = _playback.GetFramesAvailable();
            _playing = true;
        }
        int room = _playback.GetFramesAvailable();
        while (room > 0)
        {
            if (_carry == null) { if (!_pending.TryDequeue(out _carry)) break; _carryAt = 0; Interlocked.Add(ref _pendingSamples, -_carry.Length); }
            int frames = Math.Min(room, (_carry.Length - _carryAt) / _channels);
            if (frames <= 0) { _carry = null; continue; }
            var chunk = new Vector2[frames];
            for (int i = 0; i < frames; i++)
            {
                float l = _carry[_carryAt + i * _channels], r = _channels > 1 ? _carry[_carryAt + i * _channels + 1] : l;
                chunk[i] = new Vector2(l, r);
            }
            _playback.PushBuffer(chunk);
            _carryAt += frames * _channels;
            room -= frames;
            if (_carryAt >= _carry.Length) _carry = null;
        }
    }

    private int _bufferFrames;

    private void SaveTuning()
    {
        var cfg = new ConfigFile();
        cfg.Load(SettingsPath);
        cfg.SetValue("voice", "rtf", _rtf);
        if (_tunedThreads > 0 && LlmVoice.Hooks.Arg("tts-threads") == null) cfg.SetValue("voice", "threads", _tunedThreads);
        cfg.Save(SettingsPath);
    }

    private bool _silent;
    private ulong _silentAt;

    /// <summary>Nothing would be heard: the game's master bus is muted or at its floor, or the device's volume is 0 / muted
    /// (Android: media volume; desktop Linux: the default output via wpctl, else pactl). Unknown counts as audible.
    /// Checked at most once a second unless fresh.</summary>
    public bool Silent(bool fresh = false)
    {
        ulong now = Time.GetTicksMsec();
        if (!fresh && now - _silentAt < 1000) return _silent;
        _silentAt = now;
        return _silent = AudioServer.IsBusMute(0) || AudioServer.GetBusVolumeDb(0) <= -79f || LlmVoice.Hooks.VoiceMuted() || DeviceVolume() == 0;
    }

    /// <summary>The device's output volume 0..1 (0 when muted), or -1 if it can't be read.</summary>
    private static double DeviceVolume()
    {
        try
        {
            if (OS.HasFeature("android"))
            {
                var stt = SpeechToText.I;
                return stt.Activity() is { } a ? stt.Phone("mediaVolume", a).AsDouble() : -1;
            }
            if (OS.GetName() != "Linux") return -1;
            var o = new Godot.Collections.Array();
            if (OS.Execute("wpctl", new[] { "get-volume", "@DEFAULT_AUDIO_SINK@" }, o) == 0 && o.Count > 0)
            {
                string line = o[0].AsString();   // "Volume: 0.18" or "Volume: 0.18 [MUTED]"
                if (line.Contains("MUTED")) return 0;
                var m = Regex.Match(line, @"Volume:\s*([0-9.]+)");
                if (m.Success) return double.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
            }
            o.Clear();
            if (OS.Execute("pactl", new[] { "get-sink-mute", "@DEFAULT_SINK@" }, o) == 0 && o.Count > 0 && o[0].AsString().Contains("yes")) return 0;
            o.Clear();
            if (OS.Execute("pactl", new[] { "get-sink-volume", "@DEFAULT_SINK@" }, o) == 0 && o.Count > 0)
            {
                var ms = Regex.Matches(o[0].AsString(), @"(\d+)%");
                if (ms.Count > 0) return ms.Max(x => int.Parse(x.Groups[1].Value)) / 100.0;
            }
        }
        catch (Exception e) { GD.PrintErr("Voice: can't read the volume: " + e.Message); }
        return -1;
    }

    /// <summary>The assistant's text as plain speech: no markdown, links read as their words, bullets as pauses, units spelled out
    /// (<see cref="SpeechText"/>).</summary>
    public static string Plain(string md)
    {
        string s = Regex.Replace(md, @"```.*?```", " ", RegexOptions.Singleline);
        s = Regex.Replace(s, @"\[([^\]]*)\]\([^)]*\)", "$1");
        s = Regex.Replace(s, @"^\s*(#+|[-*•]|\d+[.)])\s+", "", RegexOptions.Multiline);
        s = Regex.Replace(s, @"[*_`#>|]", "");
        s = s.Replace("→", " to ").Replace("·", ",").Replace("—", ", ").Replace("–", " to ");
        return SpeechText.Expand(Regex.Replace(s, @"\s+", " ").Trim());   // units and shorthand spelled out
    }

    /// <summary>Split into sentences (each one utterance), merging short ones so the voice doesn't stop and start.</summary>
    public static string[] Sentences(string text)
    {
        var parts = Regex.Split(text, @"(?<=[.!?…])\s+(?=\S)").Where(p => p.Trim().Length > 0).ToList();
        var outp = new System.Collections.Generic.List<string>();
        foreach (var p in parts)
        {
            if (outp.Count > 0 && (outp[^1].Length < 40 || p.Length < 12) && outp[^1].Length + p.Length < 240) outp[^1] += " " + p;
            else outp.Add(p.Trim());
        }
        return outp.ToArray();
    }

    // ───────────── the model ─────────────

    /// <summary>The voice (~1.2 GB of weights plus what generating takes) beside the game: below this much memory the
    /// device's low-memory killer shuts the game down mid-sentence (a 4 GB Galaxy Tab Active4 Pro did), so it isn't
    /// downloaded or loaded there. 0 = no check.</summary>
    public const double MinMemoryGb = 3.0;   // trial: low-memory mode below LowMemoryBelowGb (was 5 without it)

    /// <summary>Below this much memory: low-memory mode (<see cref="LowMemory"/>).</summary>
    public const double LowMemoryBelowGb = 5.0;
    /// <summary>Low memory: the same Q8 backbone, but no weight repacking, so it stays a file mapping the OS can page out
    /// (only the experts in use are read) instead of an ~815 MB copy in RAM on ARM. A bit slower.
    /// <c>--tts-low-memory=0|1</c> forces it.</summary>
    public static bool LowMemory => LlmVoice.Hooks.Arg("tts-low-memory") is { } f ? f != "0"
        : TotalMemoryGb() is > 0 and < LowMemoryBelowGb;

    /// <summary>Not enough memory for the voice here: say so (a notice) and stay off instead of crashing.</summary>
    private bool TooLittleMemory()
    {
        if (MinMemoryGb <= 0 || LlmVoice.Hooks.Flag("tts-any-memory")) return false;
        double gb = TotalMemoryGb();
        if (gb <= 0 || gb >= MinMemoryGb) return false;   // unknown counts as enough
        Fail($"it needs about {MinMemoryGb:0} GB of memory and this device has {gb:0.0} GB");
        return true;
    }

    /// <summary>The device's memory: /proc/meminfo MemTotal (Godot's "physical" isn't filled in on Android), else Godot's. 0 = unknown.</summary>
    public static double TotalMemoryGb()
    {
        try
        {
            foreach (var line in File.ReadLines("/proc/meminfo"))
                if (line.StartsWith("MemTotal:") && long.TryParse(line.Split(' ', StringSplitOptions.RemoveEmptyEntries)[1], out long kb))
                    return kb * 1024 / 1e9;
        }
        catch (Exception) { }
        return Math.Max(0, OS.GetMemoryInfo()["physical"].AsInt64()) / 1e9;
    }

    private void Load()
    {
        if (TooLittleMemory()) return;
        State = TtsState.Loading;
        Detail = "loading the voice";
        LlamaNative.UseLibraryPath(LlmVoice.Hooks.LibraryPath);
        string dir = ModelDir;
        if (PinnedPool) _tunedThreads = AndroidThreads;   // pinned: a fixed count, no tuning (it was measured)
        int threads = int.TryParse(LlmVoice.Hooks.Arg("tts-threads"), out var tn) ? tn : _tunedThreads > 0 ? _tunedThreads : Threads;
        if (LlmVoice.Hooks.Arg("tts-threads") != null) _tunedThreads = threads;   // a dev run says how many: no tuning
        bool gpu = UseGpu;
        Task.Run(() =>
        {
            int r;
            string err = "";
            bool onGpu = false;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            lock (_native)
            try
            {
                string model = Path.Combine(dir, Files[1].name), mmproj = Path.Combine(dir, Files[0].name);
                bool low = LowMemory;
                if (LlmVoice.Hooks.Arg("tts-model") is { } dm) model = dm;   // dev: another backbone file (e.g. a Q4 to compare)
                TtsNative.stts_set_low_memory(low ? 1 : 0);
                if (low) GD.Print($"Voice: low-memory mode ({TotalMemoryGb():0.0} GB), {Path.GetFileName(model)}");
                if (QuantizeCodec)
                {
                    string q8 = Path.Combine(dir, CodecQ8File);
                    if (!File.Exists(q8))
                    {
                        // Once, after the download (or on a device that has the F32 from before).
                        Callable.From(() => Detail = "preparing the voice (once)").CallDeferred();
                        var cw = System.Diagnostics.Stopwatch.StartNew();
                        if (TtsNative.stts_convert_mmproj(mmproj, q8) != 0) throw new IOException("couldn't prepare the voice: " + TtsNative.LastError());
                        GD.Print($"Voice: codec converted to Q8 in {cw.Elapsed.TotalSeconds:0.0} s");
                    }
                    try { File.Delete(mmproj); } catch (IOException) { }
                    mmproj = q8;
                }
                TtsNative.stts_set_cpu(PinnedPool && !gpu ? threads : 0, 1, 50, 0);
                r = -1;
                if (gpu) File.WriteAllText(GpuTryingPath, "");   // a native crash can't be caught: noticed next launch
                try { r = TtsNative.stts_load_gpu(model, mmproj, threads, gpu ? 1 : 0); }
                // On the GPU, kept until its first sentence is made (a bad driver can also crash then).
                finally { if (gpu && (r != 0 || TtsNative.stts_on_gpu() != 1)) try { File.Delete(GpuTryingPath); } catch (IOException) { } }
                if (r != 0 && gpu)
                {
                    // The GPU wouldn't take it: the CPU always does.
                    GD.PrintErr("Voice: GPU load failed (" + TtsNative.LastError() + "), using the CPU");
                    TtsNative.stts_set_cpu(PinnedPool ? threads : 0, 1, 50, 0);
                    r = TtsNative.stts_load_gpu(model, mmproj, threads, 0);
                }
                if (r != 0) err = TtsNative.LastError();
                else onGpu = TtsNative.stts_on_gpu() == 1;
            }
            catch (Exception e) { r = -1; err = e is DllNotFoundException ? "voice library missing for this platform: " + e.Message
                : e is EntryPointNotFoundException ? "voice library out of date (" + e.Message + ")" : e.Message; }
            if (r == 0) GD.Print($"Voice: loaded on the {(onGpu ? "GPU" : "CPU")} in {sw.Elapsed.TotalSeconds:0.0} s");
            int rate = r == 0 ? TtsNative.stts_sample_rate() : 0, ch = r == 0 ? TtsNative.stts_channels() : 1;
            Callable.From(() =>
            {
                if (r != 0) { Fail(err); return; }
                OnGpu = onGpu;
                _rate = rate;
                _channels = Math.Max(1, ch);
                _level = new SpeechLevel(_rate, _channels);
                State = TtsState.Ready;
                Detail = "";
                Prepare();
            }).CallDeferred();
        });
    }

    /// <summary>A cloned voice: encode its clip now, in the background, so the first reply doesn't wait for it.</summary>
    private void Prepare()
    {
        string voice = Voice;
        if (!voice.Contains('/')) return;
        Preparing = true;
        Task.Run(() =>
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            lock (_native)
            {
                try { if (TtsNative.stts_begin(".", voice, "en", Speed) != 0) GD.PrintErr("Voice: " + TtsNative.LastError()); }
                catch (Exception e) { GD.PrintErr("Voice: " + e.Message); }
            }
            GD.Print($"Voice: prepared {Path.GetFileNameWithoutExtension(voice)} in {sw.Elapsed.TotalSeconds:0.0} s");
            Callable.From(() => Preparing = false).CallDeferred();
        });
    }

    private HttpRequest? _req;
    private int _fileIx;
    private long _doneBytes;

    private void Download()
    {
        if (State == TtsState.Downloading || TooLittleMemory()) return;
        Directory.CreateDirectory(ModelDir);
        _fileIx = 0;
        _doneBytes = 0;
        State = TtsState.Downloading;
        Detail = $"Voice · ~{ModelBytes / 1_000_000} MB";
        NextFile();
    }

    private void NextFile()
    {
        while (_fileIx < Files.Length && Have(Files[_fileIx].name)) _doneBytes += Files[_fileIx++].bytes;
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
        var err = req.Request(ModelUrl + name);
        if (err != Godot.Error.Ok) Fail($"download failed: {err}");
    }

    private void Fail(string why)
    {
        State = TtsState.Error;
        Detail = why;
        GD.PrintErr("Voice: " + why);
        LlmVoice.Hooks.Notice($"The voice is unavailable ({why}). Replies still come as text.");
    }

    /// <summary>Dev (--tts-say="text" [--tts-out=x.wav]): load the model, speak the text (or write it to a WAV), report the speed, quit.</summary>
    public async void SayAndQuit(string text)
    {
        if (!IsInsideTree()) await ToSignal(this, Node.SignalName.Ready);
        var tree = GetTree();
        if (State == TtsState.NoModel) { if (ModelPresent) Load(); else { GD.Print("[tts] no model in " + ModelDir); tree.Quit(); return; } }
        while (State == TtsState.Loading) await ToSignal(tree.CreateTimer(0.2), Godot.Timer.SignalName.Timeout);
        if (State != TtsState.Ready) { GD.Print($"[tts] {State}: {Detail}"); tree.Quit(); return; }
        var all = new System.Collections.Generic.List<float>();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        double first = -1;
        while (Preparing) await ToSignal(tree.CreateTimer(0.1), Godot.Timer.SignalName.Timeout);
        GD.Print($"[tts] ready after {sw.Elapsed.TotalSeconds:0.0} s");
        sw.Restart();
        await Task.Run(() =>
        {
            var buf = new float[16384];
            lock (_native)
            foreach (var s in Sentences(Plain(text)))
            {
                if (TtsNative.stts_begin(s, Voice, "en", Speed) != 0) { GD.Print("[tts] begin failed: " + TtsNative.LastError()); return; }
                _level?.BeginSentence();
                int made = 0;
                for (;;)
                {
                    int n = TtsNative.stts_next(buf, buf.Length);
                    if (n == -1) break;
                    if (n < 0) { GD.Print("[tts] failed: " + TtsNative.LastError()); return; }
                    if (n > 0 && first < 0) first = sw.Elapsed.TotalSeconds;
                    if (!LlmVoice.Hooks.Flag("tts-raw")) _level?.Process(buf, n);   // --tts-raw: as generated (to compare)
                    for (int i = 0; i < n; i++) all.Add(buf[i]);
                    made += n;
                }
                GD.Print("[tts]   " + TtsNative.Timings(made / Math.Max(1, _channels), _rate));
            }
        });
        double secs = all.Count / (double)Math.Max(1, _rate * _channels);
        GD.Print($"[tts] {secs:0.0} s of audio at {_rate} Hz × {_channels} in {sw.Elapsed.TotalSeconds:0.0} s (first audio after {first:0.00} s; real-time factor {sw.Elapsed.TotalSeconds / Math.Max(secs, 1e-6):0.00})");
        if (LlmVoice.Hooks.Arg("tts-out") is { } wav) { WriteWav(wav, all, _rate, _channels); GD.Print("[tts] wrote " + wav); }
        tree.Quit();
    }

    /// <summary>Dev (--tts-play="text"): through the real player (streaming), timing when it starts and stops sounding.</summary>
    public async void PlayAndQuit(string text)
    {
        if (!IsInsideTree()) await ToSignal(this, Node.SignalName.Ready);
        var tree = GetTree();
        if (State == TtsState.NoModel && ModelPresent) Load();
        while (State == TtsState.Loading) await ToSignal(tree.CreateTimer(0.2), Godot.Timer.SignalName.Timeout);
        if (State != TtsState.Ready) { GD.Print($"[tts] {State}: {Detail}"); tree.Quit(); return; }
        var t0 = Time.GetTicksMsec();
        Speak(text);
        double started = -1;
        while (Speaking)
        {
            await ToSignal(tree, SceneTree.SignalName.ProcessFrame);
            if (started < 0 && _playing) started = (Time.GetTicksMsec() - t0) / 1000.0;
        }
        GD.Print($"[tts] played: sound from {started:0.00} s, finished at {(Time.GetTicksMsec() - t0) / 1000.0:0.0} s");
        tree.Quit();
    }

    private static void WriteWav(string path, System.Collections.Generic.List<float> pcm, int rate, int ch)
    {
        using var w = new BinaryWriter(File.Create(path));
        int bytes = pcm.Count * 2;
        w.Write("RIFF"u8); w.Write(36 + bytes); w.Write("WAVEfmt "u8); w.Write(16); w.Write((short)1); w.Write((short)ch);
        w.Write(rate); w.Write(rate * ch * 2); w.Write((short)(ch * 2)); w.Write((short)16); w.Write("data"u8); w.Write(bytes);
        foreach (var f in pcm) w.Write((short)Math.Clamp(f * 32767f, -32768f, 32767f));
    }
}

/// <summary>The TTS half of libllmvoice (llmvoice.h, stts_*). Same library as <see cref="LlamaNative"/>.</summary>
internal static class TtsNative
{
    private const string Lib = "llmvoice";
    [DllImport(Lib)] public static extern int stts_load([MarshalAs(UnmanagedType.LPUTF8Str)] string model, [MarshalAs(UnmanagedType.LPUTF8Str)] string mmproj, int nThreads);
    [DllImport(Lib)] public static extern void stts_unload();
    [DllImport(Lib)] private static extern IntPtr stts_last_error();
    [DllImport(Lib)] public static extern int stts_sample_rate();
    [DllImport(Lib)] public static extern int stts_channels();
    [DllImport(Lib)] public static extern int stts_begin([MarshalAs(UnmanagedType.LPUTF8Str)] string text, [MarshalAs(UnmanagedType.LPUTF8Str)] string? voice,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? lang, float speed);
    [DllImport(Lib)] public static extern int stts_next([Out] float[] buf, int maxSamples);
    [DllImport(Lib)] public static extern void stts_timings(out double prompt, out double frames, out double codec, out int nFrames);
    [DllImport(Lib)] public static extern void stts_set_threads(int nThreads);
    [DllImport(Lib)] public static extern int stts_load_gpu([MarshalAs(UnmanagedType.LPUTF8Str)] string model, [MarshalAs(UnmanagedType.LPUTF8Str)] string mmproj, int nThreads, int gpu);
    [DllImport(Lib)] public static extern int stts_on_gpu();
    [DllImport(Lib)] public static extern void stts_set_cpu(int nThreads, int pin, int poll, int prio);
    [DllImport(Lib)] public static extern void stts_set_low_memory(int on);
    [DllImport(Lib)] public static extern int stts_convert_mmproj([MarshalAs(UnmanagedType.LPUTF8Str)] string inPath, [MarshalAs(UnmanagedType.LPUTF8Str)] string outPath);

    /// <summary>"3.1 s of audio in 1.1 s (prompt 0.31, frames 0.8; 46 frames, 2.82× real time)" for the utterance just made
    /// (speed: higher is faster).</summary>
    public static string Timings(int samples, int rate)
    {
        stts_timings(out double p, out double f, out double c, out int n);
        double audio = samples / (double)Math.Max(1, rate);
        return $"{audio:0.0} s of audio in {p + f + c:0.00} s (prompt {p:0.00}, frames {f:0.00}; {n} frames, {audio / Math.Max(p + f + c, 1e-6):0.00}× real time)";
    }
    public static string LastError() => Marshal.PtrToStringUTF8(stts_last_error()) ?? "";
}
