// A deliberately tiny, stable C API over llama.cpp for a C# (P/Invoke) or any C caller.
// One model; a few independent conversations ("slots", e.g. 0 = main chat, 1 = scratch) that share
// its context. All calls act on the selected slot. The conversation only ever grows: text is appended
// (prompt pieces) or generated (sampled tokens), and both land in the KV cache, so nothing is ever
// re-evaluated. Not thread-safe: call from one thread.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define SLLM_API __declspec(dllexport)
#else
#define SLLM_API __attribute__((visibility("default")))
#endif

// 0 on success. n_threads <= 0 picks a default. Runs on the CPU.
SLLM_API int32_t sllm_load(const char * model_path, int32_t n_ctx, int32_t n_threads);
// As sllm_load, offloading up to n_gpu_layers layers to a GPU backend if the library was built with one
// (the desktop CUDA build used for local tests). With no GPU backend it behaves like sllm_load.
SLLM_API int32_t sllm_load_gpu(const char * model_path, int32_t n_ctx, int32_t n_threads, int32_t n_gpu_layers);
// 1 if a GPU backend is compiled in and a device was found, else 0.
SLLM_API int32_t sllm_has_gpu(void);
SLLM_API void    sllm_unload(void);
SLLM_API const char * sllm_last_error(void);

// Choose the slot later calls act on (0..2). Returns 0, or < 0 for a bad slot.
SLLM_API int32_t sllm_select(int32_t slot);
// Replace slot dst with a copy of slot src (cheap: shares the cached prefix) and select dst.
// For a fixed prompt prefix reused with different endings: build it once in src, fork per request.
SLLM_API int32_t sllm_fork(int32_t src, int32_t dst);
// Drop the selected slot's conversation (its part of the KV cache).
SLLM_API void    sllm_reset(void);
// Save the selected slot (its KV / recurrent state and tokens) to a file, e.g. a long fixed preamble, so a
// later run can skip evaluating it. Only valid for the same model file and library build. 0 on success.
SLLM_API int32_t sllm_save(const char * path);
// Replace the selected slot with one saved by sllm_save. Returns the tokens restored, or < 0 (the slot is
// then empty).
SLLM_API int32_t sllm_restore(const char * path);
// Tokens in the selected slot, and the (shared) context size.
SLLM_API int32_t sllm_n_cached(void);
SLLM_API int32_t sllm_n_ctx(void);

// Tokenize (special tokens parsed) and evaluate text, appending it to the conversation.
// Returns tokens appended, or < 0 on error (-3: context full).
SLLM_API int32_t sllm_append(const char * text);

// Configure sampling for the next run of sllm_next calls. grammar may be NULL (GBNF otherwise).
SLLM_API int32_t sllm_begin(float temperature, float top_p, int32_t top_k, float repeat_penalty, uint32_t seed, const char * grammar);

// Sample one token, evaluate it (it joins the conversation) and write its text (special tokens
// rendered) to buf. Returns bytes written (>= 0), -1 at end of generation (the end token is still
// evaluated), -2 on error, -3 when the context is full.
SLLM_API int32_t sllm_next(char * buf, int32_t buf_size);

// Read a GGUF metadata string (e.g. "general.name"). Returns length or < 0.
SLLM_API int32_t sllm_meta(const char * key, char * buf, int32_t buf_size);

// ───── text to speech (src/llmvoice_tts.cpp): its own model and context, independent of the chat model ─────
// A TTS model is a backbone GGUF plus its mmproj (codec, voices), e.g. ZONOS3-Mini. Not thread-safe: one thread.

// 0 on success. n_threads <= 0 picks a default.
SLLM_API int32_t stts_load(const char * model_path, const char * mmproj_path, int32_t n_threads);
// The same, with gpu != 0 putting the backbone and codec on the GPU when the build has one (else CPU, as stts_load).
SLLM_API int32_t stts_load_gpu(const char * model_path, const char * mmproj_path, int32_t n_threads, int32_t gpu);
SLLM_API void    stts_unload(void);
// 1 if the loaded voice runs on the GPU.
SLLM_API int32_t stts_on_gpu(void);
SLLM_API const char * stts_last_error(void);
// Predefined voices of the model: how many, and each one's name (NULL past the end).
SLLM_API int32_t stts_voice_count(void);
SLLM_API const char * stts_voice_name(int32_t idx);
// Output format: samples per second and channels (interleaved).
SLLM_API int32_t stts_sample_rate(void);
SLLM_API int32_t stts_channels(void);
// Start speaking text (one utterance; earlier ones are dropped). voice: a predefined voice name, a path to an audio clip
// to clone (wav/mp3, its first 60 s; anything with a '/'), or NULL for the first predefined voice;
// lang: e.g. "en" (text normalisation), may be NULL. speed: 1 = the model's own pace (<= 0 means 1). Processes the
// prompt. 0 on success.
SLLM_API int32_t stts_begin(const char * text, const char * voice, const char * lang, float speed);
// Generate the next frame and copy the PCM (float, interleaved) produced so far into out. Returns samples written
// (>= 0; 0 while the decoder waits for more frames), -1 when the utterance is finished (all audio delivered), or
// -2 on error. Samples that don't fit stay queued for the next call.
SLLM_API int32_t stts_next(float * out, int32_t max_samples);
// Where the current utterance's time went (seconds): its prompt, the backbone's frames (incl. codebook heads; the
// codec may run inside step_gen too) and reading the audio out; frames generated.
// Change the backbone's CPU threads (the codec keeps the count it was loaded with).
SLLM_API void stts_set_threads(int32_t n_threads);
// The voice's CPU threads (backbone, codebook heads, codec) as one persistent pool: n_threads (0: none, ggml's per-graph threads), pin (1: the n_threads fastest
// cores, by the kernel's cpu_capacity or else the top clock; none when all alike), poll (0-100: how long threads spin waiting for work), prio
// (0 normal .. 3 realtime). Kept across loads until changed.
// Seconds per part of the frames since the last reset (benchmarks): codebook heads, sampling, codebook embedding,
// backbone decode, streamed codec.
// Most frames per streamed codec call (default 8; takes effect at the next load).
SLLM_API void stts_set_codec_chunk(int32_t frames);
SLLM_API void stts_profile(double * out5, int32_t reset);
SLLM_API void stts_set_cpu(int32_t n_threads, int32_t pin, int32_t poll, int32_t prio);
// Low memory (before stts_load): no weight repacking, so the backbone stays a file mapping (only the experts in use
// are paged in, and the OS can drop them) instead of a full copy in RAM (ARM repacks Q8_0/Q4_0 for dotprod/i8mm).
// Slower matmuls; for devices that can't hold the copy.
SLLM_API void stts_set_low_memory(int32_t on);
// Write the ZONOS3 mmproj with its generator matrices as Q8_0 (what the C# side loads: ~2× faster codec and heads on a
// phone, 356 MB instead of 1.1 GB). Streams; 0 or -1 (stts_last_error).
SLLM_API int32_t stts_convert_mmproj(const char * in_path, const char * out_path);
SLLM_API void stts_timings(double * prompt_s, double * frames_s, double * codec_s, int32_t * n_frames);

#ifdef __cplusplus
}
#endif
