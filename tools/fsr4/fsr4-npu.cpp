// FSR4's INT8 passes 1-12 on the NPU, checked against the fixed-point model.
//
//   fsr4-npu <design-root> <export-dir> [frames] [first] [last]
//
// design-root holds kernel/gen_fsr4.py's pass<N> designs; export-dir is
// tools/fsr4/fsr4_fixed.py --export's output (scratch_input.bin and
// fixed_after_pass<N>.bin). First every pass runs once from the fixed-point
// model's own input and its whole scratch buffer is compared byte for byte;
// then `frames` chained runs of passes first..last are timed.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "xdna1-fsr4.h"

using namespace ggml_xdna1;
using clk = std::chrono::steady_clock;

static std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    std::vector<uint8_t> v((size_t)f.tellg());
    f.seekg(0);
    f.read((char*)v.data(), (std::streamsize)v.size());
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <design-root> <export-dir> [frames] [first] [last]\n", argv[0]);
        return 2;
    }
    const std::string root = argv[1], exp = argv[2];
    const int frames = argc > 3 ? atoi(argv[3]) : 5;
    const int first = argc > 4 ? atoi(argv[4]) : 1;
    const int last = argc > 5 ? atoi(argv[5]) : 12;

    Fsr4Npu npu;
    if (!npu.init(root, first, last)) return 2;
    printf("%d passes on %d contexts, %d strips each\n", last - first + 1, npu.contexts(),
           npu.pass(first)->strips * npu.pass(first)->windows);

    const auto input = slurp(exp + "/scratch_input.bin");
    int bad = 0;
    for (int n = first; n <= last; ++n) {
        auto scratch = n == 1 ? input : slurp(exp + "/fixed_after_pass" + std::to_string(n - 1) + ".bin");
        const auto want = slurp(exp + "/fixed_after_pass" + std::to_string(n) + ".bin");
        Fsr4Npu::Timing t;
        if (!npu.run_pass(n, scratch.data(), &t)) return 1;
        if (const char* dump = getenv("FSR4_DUMP")) {  // for debugging a mismatch
            std::ofstream(std::string(dump) + "/npu_after_pass" + std::to_string(n) + ".bin", std::ios::binary)
                .write((const char*)scratch.data(), (std::streamsize)scratch.size());
        }
        const Fsr4Pass& p = *npu.pass(n);
        size_t diff = 0, first_diff = 0;
        for (size_t i = 0; i < want.size(); ++i)
            if (scratch[i] != want[i] && diff++ == 0) first_diff = i;
        printf("pass%-3d %-8s %4dx%-4d x%-3d -> %4dx%-4d x%-3d  %s", n, p.op.c_str(), p.in.w, p.in.h, p.in.c, p.out.w,
               p.out.h, p.out.c, diff ? "MISMATCH" : "bit-exact");
        if (diff) {
            const size_t rel = first_diff - p.out.offset, row = (size_t)p.out.w * p.out.c;
            printf(" (%zu bytes, first at y=%zu x=%zu c=%zu: npu %d want %d)", diff, rel / row, rel % row / p.out.c,
                   rel % p.out.c, (int8_t)scratch[first_diff], (int8_t)want[first_diff]);
            ++bad;
        }
        printf("  pack %.1f ms, NPU %.1f ms, unpack %.1f ms\n", t.pack_us / 1e3, t.npu_us / 1e3, t.unpack_us / 1e3);
    }

    std::vector<double> npu_us(last + 1), all_us(last + 1);
    double frame_us = 0;
    std::vector<uint8_t> scratch;
    for (int f = 0; f < frames; ++f) {
        scratch = first == 1 ? input : slurp(exp + "/fixed_after_pass" + std::to_string(first - 1) + ".bin");
        const auto t0 = clk::now();
        for (int n = first; n <= last; ++n) {
            Fsr4Npu::Timing t;
            if (!npu.run_pass(n, scratch.data(), &t)) return 1;
            npu_us[n] += t.npu_us;
            all_us[n] += t.pack_us + t.npu_us + t.unpack_us;
        }
        frame_us += std::chrono::duration<double, std::micro>(clk::now() - t0).count();
    }
    if (frames > 0) {
        const auto want = slurp(exp + "/fixed_after_pass" + std::to_string(last) + ".bin");
        const bool same = std::memcmp(scratch.data(), want.data(), want.size()) == 0;
        double macs = 0, npu_total = 0;
        printf("\nchained passes %d-%d over %d frames: %s\n", first, last, frames,
               same ? "final scratch bit-exact" : "final scratch MISMATCH");
        for (int n = first; n <= last; ++n) {
            const Fsr4Pass& p = *npu.pass(n);
            macs += p.macs * p.strips;
            npu_total += npu_us[n] / frames;
            printf("  pass%-3d NPU %7.1f ms  with pack/unpack %7.1f ms  %6.1f GMAC/s\n", n, npu_us[n] / frames / 1e3,
                   all_us[n] / frames / 1e3, p.macs * p.strips / (npu_us[n] / frames / 1e6) / 1e9);
        }
        printf("  frame: %.1f ms (%.2f fps), NPU %.1f ms; %.2f GMAC per frame, %.1f GMAC/s on the NPU\n",
               frame_us / frames / 1e3, 1e6 / (frame_us / frames), npu_total / 1e3, macs / 1e9,
               macs / (npu_total / 1e6) / 1e9);
        if (!same) ++bad;
    }
    return bad ? 1 : 0;
}
