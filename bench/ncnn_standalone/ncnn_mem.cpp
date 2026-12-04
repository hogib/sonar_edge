// M14: ncnn latency and peak memory as a standalone program (no Python).
//   ncnn_mem MODEL.param MODEL.bin W H C THREADS
// 10 warm-up runs, then 3 x 50 timed runs on a fixed pseudo-random input of W x H x C.
// Prints one JSON line: mean ms per repeat, VmHWM before loading the model and at the end.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "net.h"

static long vm_kb(const char* key) {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    size_t n = std::strlen(key);
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, key, n) == 0) { v = std::atol(line + n + 1); break; }
    std::fclose(f);
    return v;
}

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: %s model.param model.bin W H C threads\n", argv[0]);
        return 2;
    }
    const int w = std::atoi(argv[3]), h = std::atoi(argv[4]), c = std::atoi(argv[5]), t = std::atoi(argv[6]);
    const long hwm_start = vm_kb("VmHWM:");

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = t;
    if (net.load_param(argv[1]) || net.load_model(argv[2])) {
        std::fprintf(stderr, "cannot load %s / %s\n", argv[1], argv[2]);
        return 1;
    }
    const long hwm_loaded = vm_kb("VmHWM:");
    const std::vector<const char*>& ins = net.input_names();
    const std::vector<const char*>& outs = net.output_names();

    ncnn::Mat in(w, h, c);
    unsigned s = 12345u;
    for (int i = 0; i < (int)in.total(); i++) {
        s = s * 1664525u + 1013904223u;
        ((float*)in.data)[i] = (float)(s >> 8) / 16777216.0f;  // [0, 1)
    }
    auto run = [&]() {
        ncnn::Extractor ex = net.create_extractor();
        ex.input(ins[0], in);
        for (const char* o : outs) {
            ncnn::Mat out;
            ex.extract(o, out);
        }
    };
    for (int i = 0; i < 10; i++) run();
    double rep[3];
    for (int r = 0; r < 3; r++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 50; i++) run();
        auto t1 = std::chrono::steady_clock::now();
        rep[r] = std::chrono::duration<double, std::milli>(t1 - t0).count() / 50.0;
    }
    const double mean = (rep[0] + rep[1] + rep[2]) / 3.0;
    std::printf("{\"model\": \"%s\", \"threads\": %d, \"input\": [%d, %d, %d], \"mean_ms\": %.3f, "
                "\"repeats_ms\": [%.3f, %.3f, %.3f], \"vmhwm_start_kb\": %ld, \"vmhwm_loaded_kb\": %ld, "
                "\"vmhwm_end_kb\": %ld, \"vmrss_end_kb\": %ld}\n",
                argv[1], t, c, h, w, mean, rep[0], rep[1], rep[2], hwm_start, hwm_loaded, vm_kb("VmHWM:"),
                vm_kb("VmRSS:"));
    return 0;
}
