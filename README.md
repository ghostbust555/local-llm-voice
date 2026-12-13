# local-llm-voice

On-device chat models, text to speech and speech to text for C# and Godot 4, on desktop (Linux) and Android, on the CPU.

- **Chat:** a small C API over [llama.cpp](https://github.com/ggml-org/llama.cpp) (`sllm_*`). It loads a GGUF model and
  keeps up to three conversations ("slots") in one context. The conversation only grows: text is appended and nothing is
  re-evaluated, and a long fixed preamble can be saved to a file and restored on the next run. On the C# side you get an
  `IChatModel`, prompt formats with tool calling (Qwen-style ChatML, LFM2/LFM3), and an OpenAI-compatible client
  (OpenRouter or your own server) behind the same interface.
- **Text to speech:** [ZONOS3-Mini](https://huggingface.co/ggml-org/ZONOS3-Mini-GGUF) through llama.cpp's libmtmd audio
  generation (`stts_*`), in the same library. It streams a sentence at a time into a Godot `AudioStreamGenerator`, can
  clone a voice from a clip (encoded once and cached), and levels loudness across sentences.
  - On Android it runs on a pinned thread pool on the fast cores, with the codec converted to Q8 on the device. That
    reaches ~2.8× real time on a Pixel 9 Pro.
  - A low-memory mode keeps the backbone memory-mapped instead of repacked.
- **Speech to text:** NVIDIA Parakeet TDT 0.6B v2 or Cohere Transcribe 2 Nano through
  [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), on desktop and Android. On Android you can also use the phone's
  own recogniser (`android/java/llmvoice/LlmVoiceSpeech.java`).
  - It works press-and-hold: the transcript fills in while you speak.
  - It records from Godot's microphone.
  - The phone recogniser falls back between three ways of listening, because devices differ.

**No model files are included.** The C# side downloads them at run time (URLs below), or you can download them yourself.

## Layout

```
native/          libllmvoice: C/C++ over llama.cpp (pinned + patched), build scripts, voice benchmark (ttsbench/)
  src/llmvoice.h   the C API (chat: sllm_*, voice: stts_*)
  fetch-llama.sh   clones llama.cpp at the pinned commit and applies patches/
  patches/         raon-1-nano.patch (KRAFTON's Raon-1 nano architecture), zonos3.patch (voice clip cache, timings, thread pool)
csharp/          LlmVoice.csproj: P/Invoke bindings, chat formats, OpenAI-compatible client, Godot TTS/STT nodes
  Hooks.cs         what your app tells the library (notices, library path, audio bus, OpenRouter spend, ...)
android/java/    LlmVoiceSpeech.java: the Android system recogniser, called from C# through JavaClassWrapper
```

## Building the native library

```bash
native/build-linux.sh          # → native/bin/linux-x64/libllmvoice.so (CPU)
native/build-linux-cuda.sh     # → native/bin/linux-x64-cuda/libllmvoice.so (NVIDIA GPU; needs CUDA, see the script)
native/build-android.sh        # → native/bin/android-arm64/libllmvoice.so and libllmvoice_v82.so (in Docker)
```

Each script runs `fetch-llama.sh` first. The Android build:
- runs in Docker (`native/android-builder.Dockerfile`, built on first use), and keeps the NDK and CMake in Docker volumes;
- has the Vulkan backend on, for the voice on the phone's GPU (`VULKAN=0` for CPU-only; chat always runs on the CPU);
- makes two libraries:
  - `libllmvoice.so` uses i8mm, for fast Q4_0/Q8_0 kernels on Pixel-class phones;
  - `libllmvoice_v82.so` leaves it out, for cores without i8mm (Cortex-A78/A55), which would crash with SIGILL.

  `NativeLib.cs` picks one at run time from `/proc/cpuinfo`.

Voice benchmark (optional):
- `cmake --build native/build/linux --target ttsbench_cli` builds the desktop version.
- On a phone, run `native/ttsbench/build.sh` and then `MODEL_DIR=... native/ttsbench/run.sh line...`.

## Using it from C#

Add the files in `csharp/` to your Godot C# project, or reference `LlmVoice.csproj`. It needs the `GodotSharp` and
`org.k2fsa.sherpa.onnx` packages. Remove `LLMVOICE_STT` from the defines to build without sherpa-onnx.

On desktop, put `libllmvoice.so` where the loader finds it, or set `LlmVoice.Hooks.LibraryPath`. On Android, ship both
`.so` files in the APK.

```csharp
using LlmVoice;
using LlmVoice.Llm;
using LlmVoice.Speech;

Hooks.LibraryPath = "native/bin/linux-x64/libllmvoice.so";   // desktop
Hooks.Notice = msg => myUi.ShowToast(msg);                    // failures, and what still works

// Chat (blocking: load off the main thread)
var model = LlamaChatModel.Load("models/LFM2.5-1.2B-Instruct-Q4_0.gguf", new Lfm2Format(), contextSize: 8192);
var turn = await model.CompleteAsync(new ChatRequest("You are terse.", tools, messages, new SamplingOptions()),
    onText: t => GD.Print(t), ct);   // turn.Text, turn.ToolCalls

// Voice: a node; speaks sentence by sentence (downloads ~2 GB of model on first use)
var tts = new TextToSpeech(); AddChild(tts);
tts.Speak("Hello there.");

// Speech input: a node; hold to talk
var stt = new SpeechToText(); AddChild(stt);
stt.Heard += text => GD.Print(text);
stt.Press();  /* ... */  stt.Release();
```

The settings for voice, GPU, speech engine and so on are kept in `user://settings.cfg`, in the `[voice]` and `[speech]`
sections. Models go in `user://models`, and cloned-voice clips go in `user://voices`.

### Android speech recogniser

Copy `android/java/llmvoice/LlmVoiceSpeech.java` into your Godot Android build template at
`android/build/src/main/java/llmvoice/`. It needs the `RECORD_AUDIO` permission. If you move it to another package, set
`Hooks.AndroidRecognizerClass` to match.

## Models (downloaded, not included)

| What | Model | Source |
|---|---|---|
| Chat | LFM2.5 1.2B Instruct (Q4_0) | [LiquidAI/LFM2.5-1.2B-Instruct-GGUF](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF) |
| Chat | LFM3 1.7B (Q4_0) | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) |
| Chat | Raon-1 nano (Q4_K_M; needs `raon-1-nano.patch`) | [KRAFTON/Raon-1-nano-gguf](https://huggingface.co/KRAFTON/Raon-1-nano-gguf) |
| Voice | ZONOS3-Mini (Q8_0 backbone + F32 mmproj) | [ggml-org/ZONOS3-Mini-GGUF](https://huggingface.co/ggml-org/ZONOS3-Mini-GGUF) |
| Speech input | Parakeet TDT 0.6B v2 (int8) | [csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8) |
| Speech input | Cohere Transcribe 2 Nano (int4) | [Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int4](https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int4) |

Each model has its own license. Check it before you ship one.

## License

MIT (see LICENSE). llama.cpp is MIT. `native/patches/raon-1-nano.patch` carries code from KRAFTON's llama.cpp fork
([krafton-ai/llama.cpp](https://github.com/krafton-ai/llama.cpp)), under that fork's license.
