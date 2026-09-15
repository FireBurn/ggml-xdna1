// Cost of individual AIE2 vector operations on one NPU core.
//
//   test-aie-opcost <design-dir>      (kernel/build_opcost.sh)
//
// Each variant of kernel/aie/opcost.cc runs an operation N times in one
// dispatch; the per-operation cost is the dispatch time minus an empty
// dispatch, divided by N.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "xdna1-driver.h"

using namespace ggml_xdna1;
using clk = std::chrono::steady_clock;

static std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    std::vector<uint8_t> v((size_t)f.tellg());
    f.seekg(0);
    f.read((char*)v.data(), (std::streamsize)v.size());
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <design-dir>\n", argv[0]); return 2; }
    const std::string d = argv[1];
    const auto pdi = slurp(d + "/main.pdi"), insts = slurp(d + "/insts.bin");
    Xdna1Driver drv;
    if (!drv.init("/dev/accel/accel0", 1) || !drv.load_pdi(pdi.data(), pdi.size())) return 1;
    auto in = drv.alloc_bo(16), out = drv.alloc_bo(16);
    if (!drv.setup_pipeline(0, insts.data(), insts.size(), { in.get(), out.get() })) return 1;

    auto run = [&](int variant, int n) {
        int32_t cmd[4] = { variant, n, 0, 0 };
        std::memcpy(in->host_ptr, cmd, sizeof(cmd));
        in->sync_to_device();
        uint64_t seq = 0;
        const auto t0 = clk::now();
        if (!drv.submit_async(0, { in.get(), out.get() }, &seq) || !drv.wait_gemm_seq(seq, 60000) ||
            !drv.command_completed(0)) { fprintf(stderr, "dispatch failed\n"); exit(1); }
        return std::chrono::duration<double, std::nano>(clk::now() - t0).count();
    };
    auto best = [&](int variant, int n) {
        double b = 1e30;
        for (int r = 0; r < 5; ++r) b = std::min(b, run(variant, n));
        return b;
    };
    const char* names[] = { "dispatch", "feedback baseline", "requant acc64 (today)", "requant int32 x int16 -> acc48",
                            "requant int16 x int16 -> acc32", "shift int32 -> int8 only", "unaligned load32 + store32",
                            "fsr4_3x3 pixel block (4 px, 16 -> 16)" };
    const int products[] = { 0, 0, 0, 0, 0, 0, 0, 36 * 256 };
    run(0, 0);
    const double base = best(0, 0);
    printf("empty dispatch: %.1f us\n", base / 1e3);
    const int N = 200000;
    for (int v = 1; v <= 7; ++v) {
        const double t1 = best(v, N) - base, t2 = best(v, 2 * N) - base;
        printf("%-42s %7.2f ns per op (2N/N time %.2f)", names[v], t2 / (2 * N), t2 / t1);
        if (products[v]) printf("  -> %5.1f GMAC/s", products[v] / (t2 / (2 * N)));
        printf("\n");
    }
    return 0;
}
