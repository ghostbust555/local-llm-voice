// Text to speech over llama.cpp's libmtmd audio generation (see llmvoice.h). Mirrors tools/tts/tts.cpp
// (the reference driver), streaming: each stts_next() generates one frame and hands back whatever PCM the codec has made.
#include "llmvoice.h"

#include "common.h"
#include "chat.h"
#include "sampling.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <cstring>
#include <deque>
#include <fstream>
#include <thread>
#include <memory>
#include <string>
#include <vector>

namespace {

// The CPU threads (backbone, codebook heads, codec): a persistent pool (else ggml starts and stops threads for every graph: dozens per frame).
struct cpu_cfg { int n_threads = 0; int pin = 0; int poll = 50; int prio = 0; };
ggml_threadpool * g_pool = nullptr;
cpu_cfg g_cpu;

struct tts_state {
    common_init_result_ptr init;
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    common_sampler * smpl = nullptr;
    mtmd::context_ptr mctx;
    common_chat_templates_ptr tmpls;
    mtmd_helper::gen_audio gen;
    mtmd::bitmap_ptr voice;
    std::string voice_name;

    // the utterance in progress
    bool active = false, stop = false, flushed = false;
    llama_token sampled = LLAMA_TOKEN_NULL;
    std::vector<float> h_prompt;
    const float * h_state = nullptr;
    int32_t n_frames = 0, max_frames = 0;
    std::deque<float> pending;
    bool on_gpu = false;
    // seconds spent, this utterance: the prompt, the backbone (frames) and the codec (audio)
    double t_prompt = 0, t_frames = 0, t_codec = 0;
};

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::unique_ptr<tts_state> g;
std::string g_err;

int32_t fail(const std::string & e) { g_err = e; return -2; }

// Queue whatever audio the generator has ready.
bool take_output() {
    const double t0 = now_s();
    struct add_t { double t0; ~add_t() { g->t_codec += now_s() - t0; } } add{t0};
    int32_t rate = 0;
    const char * data = nullptr;
    size_t len = 0;
    if (g->gen.get_output(&rate, &data, &len, nullptr) != 0) return false;
    const float * f = reinterpret_cast<const float *>(data);
    g->pending.insert(g->pending.end(), f, f + len / sizeof(float));
    return true;
}

} // namespace

extern "C" {

static void apply_cpu();

SLLM_API int32_t stts_load(const char * model_path, const char * mmproj_path, int32_t n_threads) {
    return stts_load_gpu(model_path, mmproj_path, n_threads, 0);
}

static bool g_low_memory = false;
SLLM_API void stts_set_low_memory(int32_t on) { g_low_memory = on != 0; }

SLLM_API int32_t stts_load_gpu(const char * model_path, const char * mmproj_path, int32_t n_threads, int32_t gpu) {
    stts_unload();
    g_err.clear();
    llama_backend_init();
    auto st = std::make_unique<tts_state>();

    common_params params;
    params.model.path = model_path;
    params.mmproj.path = mmproj_path;
    params.embedding = true;   // the generator reads the backbone's hidden state
    params.n_ctx = 4096;
    // gpu: the backbone and the codec on the GPU (Vulkan on Android, CUDA on the desktop CUDA build); else CPU only.
    const bool use_gpu = gpu != 0 && llama_supports_gpu_offload();
    params.n_gpu_layers = use_gpu ? 999 : 0;
    params.mmproj_use_gpu = use_gpu;
    if (!use_gpu) { params.devices = { nullptr }; params.no_op_offload = true; }
    st->on_gpu = use_gpu;
    // What the command-line parser would fill in: thread counts (left at -1 they size buffers from garbage).
    if (n_threads > 0) params.cpuparams.n_threads = n_threads;
    postprocess_cpu_params(params.cpuparams, nullptr);
    params.cpuparams_batch.n_threads = params.cpuparams.n_threads;
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);
    params.fit_params = false;
    if (g_low_memory) params.no_extra_bufts = true;   // keep the backbone mapped, not copied (stts_set_low_memory)
    st->init = common_init_from_params(params);
    st->model = st->init->model();
    st->lctx = st->init->context();
    st->smpl = st->init->sampler(0);
    if (!st->model || !st->lctx) { g_err = "failed to load the speech model"; return -1; }

    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu = use_gpu;
    mp.n_threads = params.cpuparams.n_threads;
    mp.print_timings = false;
    st->mctx.reset(mtmd_init_from_file(mmproj_path, st->model, mp));
    if (!st->mctx) { g_err = "failed to load the speech codec (mmproj)"; return -1; }
    if (mtmd_gen_audio_get_info(st->mctx.get()).type == MTMD_GEN_AUDIO_TYPE_NONE) { g_err = "this mmproj can't generate audio"; return -1; }
    st->tmpls = common_chat_templates_init(st->model, "");
    st->gen.init(st->lctx, st->mctx.get());
    if (!st->gen.valid()) { g_err = "the context can't run this model's audio generation"; return -1; }
    g = std::move(st);
    apply_cpu();   // the threadpool settings, if any were made
    return 0;
}

// Cores to keep the threads on (pin=1): the n fastest, ranked by the kernel's per-core capacity (which knows the core
// design, not just the clock) or else the top clock. None (any core) when they all rank the same or can't be read.
// Fills mask; returns how many cores it holds (0: no pinning).
static int fastest_cores(bool * mask, int n) {
    const int n_cpu = std::min((int) std::thread::hardware_concurrency(), (int) GGML_MAX_N_THREADS);
    auto read = [](int cpu, const char * file) {
        long v = 0;
        std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + file);
        in >> v;
        return v;
    };
    std::vector<long> score(n_cpu);
    for (int i = 0; i < n_cpu; i++) score[i] = read(i, "cpu_capacity");
    if (*std::max_element(score.begin(), score.end()) <= 0)
        for (int i = 0; i < n_cpu; i++) score[i] = read(i, "cpufreq/cpuinfo_max_freq");
    const auto [lo, hi] = std::minmax_element(score.begin(), score.end());
    if (n_cpu == 0 || *hi <= 0 || *lo == *hi) return 0;
    std::vector<int> order(n_cpu);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
    const int k = std::min(n, n_cpu);
    for (int i = 0; i < k; i++) mask[order[i]] = true;
    return k;
}

static void free_pool() {
    if (g && g->lctx) llama_detach_threadpool(g->lctx);
    if (g && g->mctx) mtmd_set_cpu_threadpool(g->mctx.get(), nullptr);
    if (g_pool) { ggml_threadpool_free(g_pool); g_pool = nullptr; }
}

static void apply_cpu() {
    free_pool();
    if (!g || !g->lctx || g_cpu.n_threads <= 0) return;
    ggml_threadpool_params tp = ggml_threadpool_params_default(g_cpu.n_threads);
    tp.poll = (uint32_t) std::max(0, std::min(100, g_cpu.poll));
    tp.prio = (ggml_sched_priority) std::max(0, std::min(3, g_cpu.prio));
    if (g_cpu.pin) {
        fastest_cores(tp.cpumask, g_cpu.n_threads);
        tp.strict_cpu = false;   // the threads may move between those cores
    }
    g_pool = ggml_threadpool_new(&tp);
    if (g_pool) {
        llama_attach_threadpool(g->lctx, g_pool, g_pool);
        mtmd_set_cpu_threadpool(g->mctx.get(), g_pool);   // the codec and codebook heads too
        llama_set_n_threads(g->lctx, g_cpu.n_threads, g_cpu.n_threads);
    }
}

// The mmproj with its generator matrices as Q8_0 (heads, codebook embeddings, the codec's transformer): on a phone the
// codec and heads run ~2× faster and the file is a third the size. Streams one tensor at a time.
static bool convert_tensor(const char * name, ggml_tensor * t) {
    return std::strncmp(name, "a.gen.", 6) == 0 && t->type == GGML_TYPE_F32 && ggml_n_dims(t) == 2 && t->ne[0] % 32 == 0 &&
           t->ne[1] > 1 && std::strstr(name, ".bias") == nullptr;
}

SLLM_API int32_t stts_convert_mmproj(const char * in_path, const char * out_path) {
    g_err.clear();
    ggml_context * meta = nullptr;
    gguf_init_params ip = { /*no_alloc*/ true, &meta };
    gguf_context * in = gguf_init_from_file(in_path, ip);
    if (!in) { g_err = std::string("can't read ") + in_path; return -1; }
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    const int64_t n = gguf_get_n_tensors(in);
    for (int64_t i = 0; i < n; i++) {
        const char * name = gguf_get_tensor_name(in, i);
        ggml_tensor * t = ggml_get_tensor(meta, name);
        gguf_add_tensor(out, t);
        if (convert_tensor(name, t)) gguf_set_tensor_type(out, name, GGML_TYPE_Q8_0);
    }
    const std::string part = std::string(out_path) + ".part";
    FILE * fi = std::fopen(in_path, "rb");
    FILE * fo = std::fopen(part.c_str(), "wb");
    bool ok = fi && fo;
    if (ok) {
        std::vector<uint8_t> hdr(gguf_get_meta_size(out));
        gguf_get_meta_data(out, hdr.data());
        ok = std::fwrite(hdr.data(), 1, hdr.size(), fo) == hdr.size();
    }
    const size_t align = gguf_get_alignment(out), base = gguf_get_data_offset(in);
    std::vector<uint8_t> src, dst;
    for (int64_t i = 0; ok && i < n; i++) {
        const char * name = gguf_get_tensor_name(in, i);
        ggml_tensor * t = ggml_get_tensor(meta, name);
        src.resize(gguf_get_tensor_size(in, i));
        ok = std::fseek(fi, (long) (base + gguf_get_tensor_offset(in, i)), SEEK_SET) == 0 && std::fread(src.data(), 1, src.size(), fi) == src.size();
        if (!ok) break;
        const uint8_t * data = src.data();
        size_t size = src.size();
        if (convert_tensor(name, t)) {
            dst.resize(ggml_row_size(GGML_TYPE_Q8_0, t->ne[0]) * t->ne[1]);
            size = ggml_quantize_chunk(GGML_TYPE_Q8_0, (const float *) src.data(), dst.data(), 0, t->ne[1], t->ne[0], nullptr);
            data = dst.data();
        }
        static const uint8_t zeros[64] = {};
        const size_t pad = (align - size % align) % align;
        ok = std::fwrite(data, 1, size, fo) == size && std::fwrite(zeros, 1, pad, fo) == pad;
    }
    if (fi) std::fclose(fi);
    if (fo && std::fclose(fo) != 0) ok = false;
    gguf_free(out);
    gguf_free(in);
    ggml_free(meta);
    if (ok) ok = std::rename(part.c_str(), out_path) == 0;
    if (!ok) { std::remove(part.c_str()); if (g_err.empty()) g_err = std::string("couldn't write ") + out_path; return -1; }
    return 0;
}

SLLM_API void stts_set_cpu(int32_t n_threads, int32_t pin, int32_t poll, int32_t prio) {
    g_cpu = { n_threads, pin, poll, prio };
    apply_cpu();
}

SLLM_API void stts_unload(void) {
    free_pool();
    g.reset();
}

SLLM_API const char * stts_last_error(void) { return g_err.c_str(); }

SLLM_API int32_t stts_voice_count(void) {
    return g ? mtmd_gen_audio_get_info(g->mctx.get()).n_voices : 0;
}

SLLM_API const char * stts_voice_name(int32_t idx) {
    return g ? mtmd_gen_audio_voice_name(g->mctx.get(), idx) : nullptr;
}

SLLM_API int32_t stts_sample_rate(void) {
    return g ? mtmd_gen_audio_get_info(g->mctx.get()).sample_rate : 0;
}

SLLM_API int32_t stts_channels(void) {
    if (!g) return 0;
    int32_t c = mtmd_gen_audio_get_info(g->mctx.get()).n_channels;
    return c > 0 ? c : 1;
}

SLLM_API int32_t stts_begin(const char * text, const char * voice, const char * lang, float speed) {
    if (!g) return fail("no speech model loaded");
    try {
        g->active = false;
        g->pending.clear();
        g->gen.reset();
        llama_memory_clear(llama_get_memory(g->lctx), true);
        common_sampler_reset(g->smpl);

        // The voice: a predefined one (the first when none is named) or a clip to clone (a path: "/..."), kept while
        // it's the same. A clone goes through the release's speaker encoder (its first 60 s), like --tts-speaker-file.
        std::string want = voice && *voice ? voice : "";
        if (want.empty() && stts_voice_count() > 0) want = stts_voice_name(0);
        const bool clone = want.find('/') != std::string::npos;
        if (!want.empty() && (want != g->voice_name || !g->voice)) {
            if (clone) {
                auto w = mtmd_helper_bitmap_init_from_file(g->mctx.get(), want.c_str(), false, mtmd_helper_init_opt_default());
                g->voice.reset(w.bitmap);
                if (!g->voice) return fail("can't read the voice clip " + want);
                mtmd_bitmap_set_id(g->voice.get(), want.c_str());   // its encoding is cached by this id
            } else {
                g->voice.reset(mtmd_gen_audio_get_voice(g->mctx.get(), want.c_str()));
                if (!g->voice) return fail("unknown voice " + want);
            }
            g->voice_name = want;
        }

        std::string l = lang ? lang : "";
        std::string prompt = common_chat_get_tts_prompt(g->tmpls.get(), text, l, clone ? std::string() : g->voice_name, [&](const std::string & word) {
            char buf[512];
            return mtmd_gen_audio_g2p(g->mctx.get(), word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
        });
        if (prompt.empty()) prompt = text;

        mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
        inp.stream = true;
        inp.seq_id = 0;
        inp.prompt = prompt.c_str();
        inp.prompt_len = prompt.size();
        inp.speaker_ref = g->voice.get();
        inp.lang = l.c_str();
        inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        if (speed > 0 && speed != 1.0f) inp.speed = speed;
        g->t_prompt = g->t_frames = g->t_codec = 0;
        const double t0 = now_s();
        if (g->gen.set_input(&inp) != 0) return fail("the model rejected the input");
        for (;;) {
            int32_t r = g->gen.step_prompt(llama_n_batch(g->lctx));
            if (r < 0) return fail("prompt processing failed");
            if (r == 0) break;
        }
        g->sampled = common_sampler_sample(g->smpl, g->lctx, -1);
        common_sampler_accept(g->smpl, g->sampled, true);
        g->t_prompt = now_s() - t0;
        const float * h = llama_get_embeddings_ith(g->lctx, -1);
        g->h_prompt.assign(h, h + llama_model_n_embd(g->model));
        g->h_state = g->h_prompt.data();
        g->n_frames = 0;
        g->max_frames = g->gen.max_frames(-1);
        g->stop = g->flushed = false;
        g->active = true;
        return 0;
    } catch (const std::exception & e) {
        return fail(e.what());
    }
}

SLLM_API int32_t stts_next(float * out, int32_t max_samples) {
    if (!g) return fail("no speech model loaded");
    if (g->active && !g->stop && (g->max_frames <= 0 || g->n_frames < g->max_frames)) {
        const float * h_next = nullptr;
        bool stop = false;
        const double t0 = now_s();
        if (g->gen.step_gen(g->sampled, g->h_state, &h_next, &stop) != 0) { g->active = false; return fail("frame generation failed"); }
        if (!h_next) stop = true;
        else {
            g->n_frames++;
            g->h_state = h_next;
            if (!stop) {
                g->sampled = common_sampler_sample(g->smpl, g->lctx, -1);
                common_sampler_accept(g->smpl, g->sampled, true);
            }
        }
        g->stop = stop;
        g->t_frames += now_s() - t0;
        if (!take_output()) { g->active = false; return fail("reading the audio failed"); }
    } else if (g->active && !g->flushed) {
        // The end: push the last frames through the decoder.
        g->stop = true;
        g->flushed = true;
        if (g->gen.flush() != 0 || !take_output()) { g->active = false; return fail("finishing the audio failed"); }
    }
    if (g->pending.empty()) {
        if (!g->active || g->flushed) { g->active = false; return -1; }
        return 0;
    }
    int32_t n = (int32_t) std::min<size_t>(g->pending.size(), (size_t) std::max(0, max_samples));
    for (int32_t i = 0; i < n; i++) { out[i] = g->pending.front(); g->pending.pop_front(); }
    return n;
}

SLLM_API int32_t stts_on_gpu(void) { return g && g->on_gpu ? 1 : 0; }

SLLM_API void stts_set_threads(int32_t n_threads) {
    if (!g || n_threads <= 0) return;
    if (g_pool) { g_cpu.n_threads = n_threads; apply_cpu(); }
    else llama_set_n_threads(g->lctx, n_threads, n_threads);
}

SLLM_API void stts_set_codec_chunk(int32_t frames) { mtmd_helper_gen_audio_zonos3_set_stream_frames(frames); }

SLLM_API void stts_profile(double * out5, int32_t reset) { mtmd_helper_gen_audio_zonos3_profile(out5, reset != 0); }

SLLM_API void stts_timings(double * prompt_s, double * frames_s, double * codec_s, int32_t * n_frames) {
    if (!g) return;
    if (prompt_s) *prompt_s = g->t_prompt;
    if (frames_s) *frames_s = g->t_frames;
    if (codec_s) *codec_s = g->t_codec;
    if (n_frames) *n_frames = g->n_frames;
}

} // extern "C"
