// The voice benchmark (dev only): the shared runner behind the desktop CLI and the Android app.
#pragma once
#include <functional>
#include <string>
#include <vector>

// Lines, in order: "mmproj=FILE" (the codec file for what follows; a path, or a name in the model's directory),
// "voice=NAME", or a config "threads:pin:poll:prio[:chunk[:codec_threads]]" — threads 0 = ggml's own per-graph threads;
// pin 1 = off the slowest cores; poll 0-100; prio 0-3; chunk = most frames per codec call (8); codec_threads (4).
// Each config makes kFrames frames (~3 s of audio) and reports its speed against real time (2× = twice as fast as it
// plays) and where a frame's time goes. The whole run stops at kBudgetSeconds. status() gets the current activity,
// result() each finished line. wav_dir: if set, each config's audio is written there as bench-N.wav.
constexpr int kFrames = 45;
constexpr double kBudgetSeconds = 60;
int run_bench(const std::string & model_dir, const std::vector<std::string> & lines, const std::string & wav_dir,
              const std::function<void(const std::string &)> & status, const std::function<void(const std::string &)> & result);
