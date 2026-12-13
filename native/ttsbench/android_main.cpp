// JNI for the benchmark app's screen (ttsbench/java): run() does the benchmark from files/bench.cfg (lines as in
// bench_core.h; defaults if empty), writing results to logcat (tag ttsbench) and files/bench.txt (then "DONE"), and each
// config's audio to files/bench-N.wav; status() is what the screen shows.
#include "bench_core.h"
#include <android/log.h>
#include <jni.h>
#include <fstream>
#include <mutex>

static std::mutex g_mu;
static std::string g_status = "starting…", g_results;

extern "C" JNIEXPORT void JNICALL Java_com_ghostbust555_ttsbench_Main_run(JNIEnv * env, jclass, jstring jdir) {
    const char * c = env->GetStringUTFChars(jdir, nullptr);
    std::string dir = c;
    env->ReleaseStringUTFChars(jdir, c);
    std::ofstream res(dir + "/bench.txt");
    auto result = [&](const std::string & l) {
        __android_log_print(ANDROID_LOG_INFO, "ttsbench", "%s", l.c_str());
        res << l << "\n";
        res.flush();
        std::lock_guard<std::mutex> lk(g_mu);
        g_results += l + "\n";
    };
    auto status = [&](const std::string & s) {
        __android_log_print(ANDROID_LOG_INFO, "ttsbench", "· %s", s.c_str());
        std::lock_guard<std::mutex> lk(g_mu);
        g_status = s;
    };
    std::vector<std::string> lines;
    std::ifstream in(dir + "/bench.cfg");
    for (std::string l; std::getline(in, l);) if (!l.empty() && l[0] != '#') lines.push_back(l);
    if (lines.empty()) lines = { "0:0:50:0", "4:1:50:0", "4:1:100:2" };
    run_bench(dir, lines, dir, status, result);
    result("DONE");
}

extern "C" JNIEXPORT jstring JNICALL Java_com_ghostbust555_ttsbench_Main_status(JNIEnv * env, jclass) {
    std::lock_guard<std::mutex> lk(g_mu);
    return env->NewStringUTF((g_status + "\n\n" + g_results).c_str());
}
