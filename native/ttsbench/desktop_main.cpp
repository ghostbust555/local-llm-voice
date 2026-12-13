// Desktop runner: ttsbench_cli <model dir> [line ...]   (lines as in bench_core.h; TTS_WAV_DIR to save the audio)
#include "bench_core.h"
#include <cstdio>
#include <cstdlib>

#include "../src/llmvoice.h"

int main(int argc, char ** argv) {
    if (argc == 4 && std::string(argv[1]) == "--convert") {   // the on-device mmproj conversion (stts_convert_mmproj)
        int r = stts_convert_mmproj(argv[2], argv[3]);
        if (r != 0) std::fprintf(stderr, "%s\n", stts_last_error());
        return r;
    }
    if (argc < 2) { std::fprintf(stderr, "usage: %s model_dir [mmproj=FILE | voice=NAME | threads:pin:poll:prio[:chunk[:codec_threads]] ...]\n", argv[0]); return 2; }
    std::vector<std::string> lines(argv + 2, argv + argc);
    if (lines.empty()) lines = { "0:0:50:0", "3:0:100:0" };
    const char * wd = std::getenv("TTS_WAV_DIR");
    auto print = [](const std::string & l) { std::printf("%s\n", l.c_str()); std::fflush(stdout); };
    return run_bench(argv[1], lines, wd ? wd : "", [](const std::string &) {}, print);
}
