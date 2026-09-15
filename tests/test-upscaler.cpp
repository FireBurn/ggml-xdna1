// Runs the upscaler IRON design (kernel/gen_upscaler.py) on the NPU and checks
// it bit-exactly against kernel/upscaler_export.py's reference.
//
//   test-upscaler <design-dir> <net-dir> [iters]
//
// design-dir holds main.pdi, insts.bin and design.json; net-dir holds
// test_in.bin and test_out.bin for the same width and height.
// XDNA1_DUMP=<file> writes the first frame's output there.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "xdna1-driver.h"

using namespace ggml_xdna1;
using clk = std::chrono::steady_clock;

static std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    std::vector<uint8_t> v((size_t)f.tellg());
    f.seekg(0);
    f.read((char*)v.data(), v.size());
    return v;
}

// design.json is written by gen_upscaler.py; only integers are needed.
static long json_int(const std::string& text, const char* key) {
    const std::string k = std::string("\"") + key + "\":";
    size_t at = text.find(k);
    if (at == std::string::npos) { fprintf(stderr, "design.json lacks %s\n", key); exit(1); }
    return strtol(text.c_str() + at + k.size(), nullptr, 10);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <design-dir> <net-dir> [iters]\n", argv[0]);
        return 2;
    }
    const std::string ddir = argv[1], ndir = argv[2];
    const int iters = argc > 3 ? atoi(argv[3]) : 20;
    const auto pdi = slurp(ddir + "/main.pdi");
    const auto insts = slurp(ddir + "/insts.bin");
    const auto design = slurp(ddir + "/design.json");
    const std::string dj(design.begin(), design.end());
    const size_t in_bytes = (size_t)json_int(dj, "in_bytes"), out_bytes = (size_t)json_int(dj, "out_bytes");
    const double macs = (double)json_int(dj, "macs");
    const auto input = slurp(ndir + "/test_in.bin");
    const auto expect = slurp(ndir + "/test_out.bin");
    if (input.size() != in_bytes || expect.size() != out_bytes) {
        fprintf(stderr, "test vectors (%zu, %zu bytes) do not match the design (%zu, %zu)\n",
                input.size(), expect.size(), in_bytes, out_bytes);
        return 2;
    }

    Xdna1Driver drv;
    if (!drv.init("/dev/accel/accel0", 1)) return 1;
    if (!drv.load_pdi(pdi.data(), pdi.size())) return 1;
    auto bo_in = drv.alloc_bo(in_bytes, BoType::Dev);
    auto bo_out = drv.alloc_bo(out_bytes, BoType::Dev);
    if (!bo_in || !bo_out) return 1;
    std::memcpy(bo_in->host_ptr, input.data(), in_bytes);
    bo_in->sync_to_device();
    if (!drv.setup_pipeline(0, insts.data(), insts.size(), { bo_in.get(), bo_out.get() })) return 1;

    auto frame = [&](bool check, long* bad, double* late_us) {
        std::memset(bo_out->host_ptr, 0xA5, out_bytes);
        bo_out->sync_to_device();
        uint64_t seq = 0;
        if (!drv.submit_async(0, { bo_in.get(), bo_out.get() }, &seq) || !drv.wait_gemm_seq(seq, 60000)) exit(1);
        if (!check) return;
        if (!drv.command_completed(0)) { fprintf(stderr, "NPU command did not complete\n"); exit(1); }
        bo_out->sync_from_device();
        // The fence can precede the tail of the output; allow it to land.
        const auto t0 = clk::now();
        do {
            *bad = 0;
            const uint8_t* o = (const uint8_t*)bo_out->host_ptr;
            for (size_t i = 0; i < out_bytes; ++i) *bad += o[i] != expect[i];
            *late_us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
        } while (*bad && *late_us < 500e3);
    };

    long bad = 0;
    double late = 0;
    frame(true, &bad, &late);
    if (const char* dump = getenv("XDNA1_DUMP")) {
        // The NPU's output as it stands, for comparing against the reference offline.
        std::ofstream(dump, std::ios::binary).write((const char*)bo_out->host_ptr, (std::streamsize)out_bytes);
    }
    if (bad) {
        const uint8_t* o = (const uint8_t*)bo_out->host_ptr;
        size_t first = 0;
        while (first < out_bytes && o[first] == expect[first]) ++first;
        printf("FAIL  %ld of %zu output bytes differ from the reference; first at byte %zu (npu %u, ref %u)\n",
               bad, out_bytes, first, o[first], expect[first]);
        return 1;
    }
    printf("PASS  bit-exact against the reference (%zu output bytes)\n", out_bytes);

    const auto t0 = clk::now();
    for (int i = 0; i < iters; ++i) frame(false, nullptr, nullptr);
    const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / iters;
    printf("      %.0f us/frame | %.1f MMAC/frame | %.1f GMAC/s over 4 cores | %.2f MB/s in, %.2f MB/s out\n",
           us, macs / 1e6, macs / us / 1e3, in_bytes / us, out_bytes / us);
    return 0;
}
