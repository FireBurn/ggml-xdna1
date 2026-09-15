// A whole LR frame through the upscaler on four NPU columns.
//
//   test-upscaler-frame <design-dir> <net-dir> [frames] [contexts]
//
// The design (kernel/gen_upscaler.py --windows T, width 32) is run through
// ConvRunner (src/xdna1-conv.h), which cuts the frame into overlapping 32-px
// windows, deals them to one hardware context per column and stitches the
// valid centres back. The result is compared bit-exactly with
// kernel/upscaler_export.py --frame's whole-frame reference.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "xdna1-conv.h"

using namespace ggml_xdna1;
using clk = std::chrono::steady_clock;

static constexpr int HALO = 4;  // one pixel per 3x3 layer

static std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    std::vector<uint8_t> v((size_t)f.tellg());
    f.seekg(0);
    f.read((char*)v.data(), (std::streamsize)v.size());
    return v;
}

static long json_int(const std::string& text, const char* key) {
    const std::string k = std::string("\"") + key + "\":";
    size_t at = text.find(k);
    if (at == std::string::npos) { fprintf(stderr, "json lacks %s\n", key); exit(1); }
    return strtol(text.c_str() + at + k.size(), nullptr, 10);
}

// "frame": [W, H] in net.json
static void json_frame(const std::string& text, int* w, int* h) {
    size_t at = text.find("\"frame\":");
    if (at == std::string::npos || text.compare(at + 8, 5, " null") == 0) {
        fprintf(stderr, "net.json has no frame; export with --frame W H\n");
        exit(1);
    }
    at = text.find('[', at);
    char* end = nullptr;
    *w = (int)strtol(text.c_str() + at + 1, &end, 10);
    *h = (int)strtol(end + 1, nullptr, 10);
}

static double us(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <design-dir> <net-dir> [frames] [contexts]\n", argv[0]);
        return 2;
    }
    const std::string ddir = argv[1], ndir = argv[2];
    const int frames = argc > 3 ? atoi(argv[3]) : 10;
    const int nctx = argc > 4 ? atoi(argv[4]) : 4;

    ConvDesign design;
    std::string err;
    if (!ConvDesign::load(ddir, design, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    const auto net_txt = slurp(ndir + "/net.json");
    const std::string nj(net_txt.begin(), net_txt.end());
    const uint8_t q_const = (uint8_t)json_int(nj, "q_in_const");
    int W = 0, H = 0;
    json_frame(nj, &W, &H);
    const auto rgb = slurp(ndir + "/frame_rgb.bin");
    const auto ref = slurp(ndir + "/frame_ref.bin");

    ConvRunner runner;
    if (!runner.init(design, nctx, W, H, HALO)) return 2;
    printf("      frame %dx%d -> %zu windows of %d px, %d per context x %d contexts\n", W, H,
           runner.windows().size(), design.width, design.windows, nctx);

    // The network's input: R, G, B, four zero channels and the bias constant.
    std::vector<uint8_t> hwc((size_t)W * H * design.in_channels);
    auto build_input = [&] {
        for (size_t i = 0; i < (size_t)W * H; ++i) {
            uint8_t* px = hwc.data() + i * design.in_channels;
            std::memset(px, 0, design.in_channels);
            px[0] = rgb[i * 3]; px[1] = rgb[i * 3 + 1]; px[2] = rgb[i * 3 + 2];
            px[design.in_channels - 1] = q_const;
        }
    };
    std::vector<uint8_t> map((size_t)design.out_channels * H * W);

    build_input();
    runner.pack(0, hwc.data());
    if (!runner.run(0)) { fprintf(stderr, "NPU dispatch failed\n"); return 1; }
    // The fence can precede the tail of the output; allow it to land.
    long bad = 0;
    const auto tc = clk::now();
    do {
        runner.stitch(0, map.data());
        bad = 0;
        for (size_t i = 0; i < map.size(); ++i) bad += map[i] != ref[i];
    } while (bad && us(tc, clk::now()) < 500e3);
    if (bad) {
        size_t first = 0;
        while (map[first] == ref[first]) ++first;
        printf("FAIL  %ld of %zu values differ from the reference; first at channel %zu, row %zu, column %zu "
               "(npu %u, ref %u)\n", bad, map.size(), first / ((size_t)H * W), first / W % H, first % W,
               map[first], ref[first]);
        return 1;
    }
    printf("PASS  %dx%d frame bit-exact against the whole-frame reference\n", W, H);

    double t_pack = 0, t_npu = 0, t_stitch = 0;
    for (int f = 0; f < frames; ++f) {
        const auto t0 = clk::now();
        build_input();
        runner.pack(0, hwc.data());
        const auto t1 = clk::now();
        if (!runner.run(0)) return 1;
        const auto t2 = clk::now();
        runner.stitch(0, map.data());
        const auto t3 = clk::now();
        t_pack += us(t0, t1) / frames; t_npu += us(t1, t2) / frames; t_stitch += us(t2, t3) / frames;
    }
    const double total = t_pack + t_npu + t_stitch;
    printf("      per frame: pack %.1f ms, NPU %.1f ms, stitch %.1f ms -> %.1f fps (NPU alone %.1f fps); "
           "%.1f GMAC/s over %d contexts\n", t_pack / 1e3, t_npu / 1e3, t_stitch / 1e3, 1e6 / total, 1e6 / t_npu,
           design.macs * nctx / t_npu / 1e3, nctx);
    return 0;
}
