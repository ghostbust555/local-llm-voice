#include "bench_core.h"
#include "../src/llmvoice.h"
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <fstream>

static std::string fmt(const char * f, ...) {
    char b[512];
    va_list a;
    va_start(a, f);
    std::vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}

static void write_wav(const std::string & path, const std::vector<float> & pcm, int rate) {
    std::ofstream w(path, std::ios::binary);
    auto u32 = [&](uint32_t v) { w.write((const char *) &v, 4); };
    auto u16 = [&](uint16_t v) { w.write((const char *) &v, 2); };
    uint32_t bytes = (uint32_t) pcm.size() * 2;
    w.write("RIFF", 4); u32(36 + bytes); w.write("WAVEfmt ", 8); u32(16); u16(1); u16(1);
    u32(rate); u32(rate * 2); u16(2); u16(16); w.write("data", 4); u32(bytes);
    for (float f : pcm) { int v = (int) (f * 32767.0f); u16((uint16_t) (int16_t) (v > 32767 ? 32767 : v < -32768 ? -32768 : v)); }
}

// Speak until `frames` frames are made (or the text ends); fills pcm, returns false on error.
static bool speak(const char * voice, int frames, std::vector<float> & pcm) {
    static const char * text = "Captain, the scouts have surveyed Mars. It has ice at the poles, so a refinery there could "
                               "make hydrogen for the drive, and the miners could start on the belt next.";
    static std::vector<float> buf(1 << 16);
    pcm.clear();
    if (stts_begin(text, voice, "en", 1.0f) != 0) return false;
    for (int k; (k = stts_next(buf.data(), (int) buf.size())) >= 0;) {
        pcm.insert(pcm.end(), buf.begin(), buf.begin() + k);
        double p, f, c; int n;
        stts_timings(&p, &f, &c, &n);
        if (n >= frames) break;
    }
    return true;
}

int run_bench(const std::string & dir, const std::vector<std::string> & lines, const std::string & wav_dir,
              const std::function<void(const std::string &)> & status, const std::function<void(const std::string &)> & result) {
    using clk = std::chrono::steady_clock;
    const auto start = clk::now();
    auto elapsed = [&] { return std::chrono::duration<double>(clk::now() - start).count(); };
    const std::string model = dir + "/ZONOS3-Mini-Q8_0.gguf";
    std::string mmproj = dir + "/mmproj-ZONOS3-Mini-F32.gguf", voice, loaded_mmproj;
    int loaded_chunk = -1, loaded_cthreads = -1, n = 0, total = 0;
    for (const auto & l : lines) if (l.find('=') == std::string::npos) total++;
    std::vector<float> pcm;
    const char * v = nullptr;
    for (const auto & l : lines) {
        if (l.rfind("mmproj=", 0) == 0) { mmproj = l.find('/') != std::string::npos ? l.substr(7) : dir + "/" + l.substr(7); continue; }
        if (l.rfind("voice=", 0) == 0) { voice = l.substr(6); v = voice.c_str(); continue; }
        if (elapsed() > kBudgetSeconds - 5) { result(fmt("out of time: skipped %d of %d", total - n, total)); break; }
        int th = 0, pin = 0, poll = 50, prio = 0, chunk = 8, cth = 4;
        std::sscanf(l.c_str(), "%d:%d:%d:%d:%d:%d", &th, &pin, &poll, &prio, &chunk, &cth);
        const std::string mm = mmproj.substr(mmproj.rfind('/') + 1);
        if (mmproj != loaded_mmproj || chunk != loaded_chunk || cth != loaded_cthreads) {
            status(fmt("loading %s (chunk %d, %d codec threads)…", mm.c_str(), chunk, cth));
            stts_set_codec_chunk(chunk);
            stts_set_cpu(0, 0, 50, 0);
            const auto t0 = clk::now();
            if (stts_load(model.c_str(), mmproj.c_str(), cth) != 0) { result(fmt("load failed: %s", stts_last_error())); return 1; }
            result(fmt("%s chunk %d, %d codec thr: loaded %.1fs", mm.c_str(), chunk, cth, std::chrono::duration<double>(clk::now() - t0).count()));
            loaded_mmproj = mmproj; loaded_chunk = chunk; loaded_cthreads = cth;
            stts_set_threads(cth);
            status("warming up…");
            if (!speak(v, 8, pcm)) { result(fmt("failed: %s", stts_last_error())); return 1; }
        }
        n++;
        status(fmt("%d of %d: %s", n, total, l.c_str()));
        stts_set_cpu(th, pin, poll, prio);
        if (th <= 0) stts_set_threads(cth);
        stts_profile(nullptr, 1);
        if (!speak(v, kFrames, pcm)) { result(fmt("failed: %s", stts_last_error())); return 1; }
        double p, f, c, pr[5]; int nf;
        stts_timings(&p, &f, &c, &nf);
        stts_profile(pr, 0);
        if (nf <= 0) { result(l + ": no frames"); continue; }
        const double ms = f / nf * 1000, speed = (2940.0 / 44100.0) / (f / nf);
        if (!wav_dir.empty()) write_wav(wav_dir + fmt("/bench-%d.wav", n), pcm, stts_sample_rate());
        result(fmt("%-16s %5.2f×  %5.1f ms  [heads %.1f  backbone %.1f  codec %.1f  other %.1f]", l.c_str(), speed, ms,
                   pr[0] / nf * 1000, pr[3] / nf * 1000, pr[4] / nf * 1000, (pr[1] + pr[2]) / nf * 1000));
    }
    stts_set_cpu(0, 0, 50, 0);
    stts_unload();
    status(fmt("done in %.0f s", elapsed()));
    return 0;
}
