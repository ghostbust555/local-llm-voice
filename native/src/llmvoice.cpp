#include "llmvoice.h"

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "llama.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {
llama_model *         g_model = nullptr;
llama_context *       g_ctx = nullptr;
const llama_vocab *   g_vocab = nullptr;
llama_sampler *       g_smpl = nullptr;
constexpr int         kSlots = 3;
int32_t               g_n_cached[kSlots] = {}; // tokens per slot (= llama sequence id)
std::vector<llama_token> g_tokens[kSlots];      // the tokens themselves, saved with a slot's state
int                   g_slot = 0;
std::string           g_error;
bool                  g_backend = false;

// Errors only, unless LLMVOICE_LLAMA_LOG is set (then everything, for diagnosing speed/config).
void quiet_log(ggml_log_level level, const char * text, void *) {
    static const bool verbose = getenv("LLMVOICE_LLAMA_LOG") != nullptr;
    if (verbose || level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int32_t total_cached() { int32_t t = 0; for (int s = 0; s < kSlots; s++) t += g_n_cached[s]; return t; }

// Evaluate tokens at the end of the current slot's sequence (logits for the last one only).
int32_t decode(std::vector<llama_token> & toks) {
    if (toks.empty()) return 0;
    if (total_cached() + (int32_t) toks.size() > (int32_t) llama_n_ctx(g_ctx)) { g_error = "context full"; return -3; }
    const int32_t n_batch = (int32_t) llama_n_batch(g_ctx);
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    for (size_t i = 0; i < toks.size(); i += n_batch) {
        int32_t n = (int32_t) std::min<size_t>(n_batch, toks.size() - i);
        batch.n_tokens = n;
        for (int32_t j = 0; j < n; j++) {
            batch.token[j] = toks[i + j];
            batch.pos[j] = g_n_cached[g_slot] + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = g_slot;
            batch.logits[j] = (i + j == toks.size() - 1);
        }
        if (llama_decode(g_ctx, batch) != 0) { llama_batch_free(batch); g_error = "decode failed"; return -2; }
        g_n_cached[g_slot] += n;
        g_tokens[g_slot].insert(g_tokens[g_slot].end(), toks.begin() + i, toks.begin() + i + n);
    }
    llama_batch_free(batch);
    return (int32_t) toks.size();
}
}

extern "C" {

int32_t sllm_load(const char * model_path, int32_t n_ctx, int32_t n_threads) {
    // Chat runs CPU-only: identical on desktop and phone, and off the GPU.
    return sllm_load_gpu(model_path, n_ctx, n_threads, 0);
}

int32_t sllm_has_gpu(void) {
    if (!g_backend) { llama_log_set(quiet_log, nullptr); llama_backend_init(); g_backend = true; }
    return llama_supports_gpu_offload() ? 1 : 0;
}

int32_t sllm_load_gpu(const char * model_path, int32_t n_ctx, int32_t n_threads, int32_t n_gpu_layers) {
    sllm_unload();
    if (!g_backend) { llama_log_set(quiet_log, nullptr); llama_backend_init(); g_backend = true; }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers > 0 ? n_gpu_layers : 0;
    // No GPU layers: no GPU at all (the Android build has Vulkan for the voice; chat stays exactly as it was on the CPU).
    static ggml_backend_dev_t cpu_only[] = { nullptr };
    if (n_gpu_layers <= 0) mp.devices = cpu_only;
    g_model = llama_model_load_from_file(model_path, mp);
    if (!g_model) { g_error = std::string("could not load model: ") + model_path; return -1; }
    g_vocab = llama_model_get_vocab(g_model);
    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx > 0 ? n_ctx : 4096;
    cp.n_batch = 512;
    cp.n_seq_max = kSlots;
    cp.kv_unified = true; // slots share one buffer, so the main conversation can use nearly all of it
    int hw = (int) std::thread::hardware_concurrency();
    int t = n_threads > 0 ? n_threads : std::max(1, std::min(hw > 4 ? hw - 2 : hw, 6));
    cp.n_threads = t;
    cp.n_threads_batch = t;
    if (n_gpu_layers <= 0) cp.op_offload = false;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { g_error = "could not create context"; llama_model_free(g_model); g_model = nullptr; return -2; }
    for (auto & n : g_n_cached) n = 0;
    for (auto & t : g_tokens) t.clear();
    g_slot = 0;
    return 0;
}

void sllm_unload(void) {
    if (g_smpl) { llama_sampler_free(g_smpl); g_smpl = nullptr; }
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    g_vocab = nullptr;
    for (auto & n : g_n_cached) n = 0;
    for (auto & t : g_tokens) t.clear();
    g_slot = 0;
}

const char * sllm_last_error(void) { return g_error.c_str(); }

void sllm_reset(void) {
    if (!g_ctx) return;
    llama_memory_seq_rm(llama_get_memory(g_ctx), g_slot, -1, -1); // whole sequence: fine for hybrid models
    g_n_cached[g_slot] = 0;
    g_tokens[g_slot].clear();
}

int32_t sllm_select(int32_t slot) {
    if (slot < 0 || slot >= kSlots) { g_error = "bad slot"; return -2; }
    g_slot = slot;
    return 0;
}

int32_t sllm_fork(int32_t src, int32_t dst) {
    if (!g_ctx) { g_error = "no model"; return -2; }
    if (src < 0 || src >= kSlots || dst < 0 || dst >= kSlots || src == dst) { g_error = "bad slot"; return -2; }
    auto * mem = llama_get_memory(g_ctx);
    llama_memory_seq_rm(mem, dst, -1, -1);
    llama_memory_seq_cp(mem, src, dst, -1, -1); // whole sequence, incl. the recurrent/conv state
    g_n_cached[dst] = g_n_cached[src];
    g_tokens[dst] = g_tokens[src];
    g_slot = dst;
    return 0;
}

int32_t sllm_save(const char * path) {
    if (!g_ctx) { g_error = "no model"; return -2; }
    const auto & toks = g_tokens[g_slot];
    size_t n = llama_state_seq_save_file(g_ctx, path, g_slot, toks.data(), toks.size());
    if (n == 0) { g_error = std::string("could not save state: ") + path; return -2; }
    return 0;
}

int32_t sllm_restore(const char * path) {
    if (!g_ctx) { g_error = "no model"; return -2; }
    auto * mem = llama_get_memory(g_ctx);
    llama_memory_seq_rm(mem, g_slot, -1, -1);
    g_n_cached[g_slot] = 0;
    g_tokens[g_slot].clear();
    std::vector<llama_token> toks(llama_n_ctx(g_ctx));
    size_t n_toks = 0;
    size_t r = llama_state_seq_load_file(g_ctx, path, g_slot, toks.data(), toks.size(), &n_toks);
    if (r == 0 || total_cached() + (int32_t) n_toks > (int32_t) llama_n_ctx(g_ctx)) {
        llama_memory_seq_rm(mem, g_slot, -1, -1);
        g_error = std::string("could not restore state: ") + path;
        return -2;
    }
    toks.resize(n_toks);
    g_tokens[g_slot] = std::move(toks);
    g_n_cached[g_slot] = (int32_t) n_toks;
    return (int32_t) n_toks;
}

int32_t sllm_n_cached(void) { return g_n_cached[g_slot]; }
int32_t sllm_n_ctx(void) { return g_ctx ? (int32_t) llama_n_ctx(g_ctx) : 0; }

int32_t sllm_append(const char * text) {
    if (!g_ctx) { g_error = "no model"; return -2; }
    int32_t len = (int32_t) strlen(text);
    std::vector<llama_token> toks(len + 8);
    int32_t n = llama_tokenize(g_vocab, text, len, toks.data(), (int32_t) toks.size(), false, true);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(g_vocab, text, len, toks.data(), (int32_t) toks.size(), false, true); }
    if (n < 0) { g_error = "tokenize failed"; return -2; }
    toks.resize(n);
    return decode(toks);
}

int32_t sllm_begin(float temperature, float top_p, int32_t top_k, float repeat_penalty, uint32_t seed, const char * grammar) {
    if (!g_ctx) { g_error = "no model"; return -2; }
    if (g_smpl) llama_sampler_free(g_smpl);
    g_smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (grammar && *grammar) {
        llama_sampler * gs = llama_sampler_init_grammar(g_vocab, grammar, "root");
        if (!gs) { g_error = "bad grammar"; return -2; }
        llama_sampler_chain_add(g_smpl, gs);
    }
    if (repeat_penalty > 1.0f) llama_sampler_chain_add(g_smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(g_vocab), 64, repeat_penalty, 0.0f, 0.0f));
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(g_smpl, llama_sampler_init_greedy());
    } else {
        if (top_k > 0) llama_sampler_chain_add(g_smpl, llama_sampler_init_top_k(top_k));
        if (top_p > 0.0f && top_p < 1.0f) llama_sampler_chain_add(g_smpl, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_dist(seed));
    }
    return 0;
}

int32_t sllm_next(char * buf, int32_t buf_size) {
    if (!g_ctx || !g_smpl) { g_error = "not ready"; return -2; }
    llama_token tok = llama_sampler_sample(g_smpl, g_ctx, -1); // logits of the last decode (this slot)
    llama_sampler_accept(g_smpl, tok);
    std::vector<llama_token> one{tok};
    int32_t r = decode(one);
    if (r < 0) return r;
    if (llama_vocab_is_eog(g_vocab, tok)) return -1;
    int32_t n = llama_token_to_piece(g_vocab, tok, buf, buf_size, 0, true);
    return n < 0 ? 0 : n;
}

int32_t sllm_meta(const char * key, char * buf, int32_t buf_size) {
    if (!g_model) return -1;
    return llama_model_meta_val_str(g_model, key, buf, buf_size);
}

}
