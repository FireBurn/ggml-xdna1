#pragma once
// Row-streaming convolution designs on the NPU.
//
// kernel/gen_upscaler.py compiles a chain of conv2dk3 layers, one per compute
// tile, that streams images of a fixed width and height row by row; a dispatch
// carries `windows` such images back to back. mlir-aie's vector conv2dk3 is
// only correct 32 px wide, so a wider frame is cut into overlapping windows:
// each carries a halo of one pixel per 3x3 layer on both sides, except at the
// frame's own edges, where the kernel's zero border is the frame border.
// ConvRunner deals the windows to one hardware context per NPU column,
// dispatches them together and stitches the valid centres back.
//
// Rows use conv2dk3's layout: C channels (a multiple of 8) at width W are
// stored as [C/8 blocks][W pixels][8 channels].

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xdna1-driver.h"

namespace ggml_xdna1 {

// A compiled design directory: main.pdi, insts.bin and design.json.
struct ConvDesign {
    int width = 0, height = 0, windows = 1;  // per dispatch
    int in_channels = 0, out_channels = 0;
    size_t in_bytes = 0, out_bytes = 0;
    double macs = 0;                          // multiply-accumulates per dispatch
    std::vector<uint8_t> pdi, insts;

    static bool load(const std::string& dir, ConvDesign& out, std::string* err = nullptr);
};

// Columns [start, start + width) are sent; output columns [lo, hi) are kept.
struct ConvWindow {
    int start, lo, hi;
};

// Windows of `window_width` covering `frame_width`, each overlapping its
// neighbours by `halo` pixels per side.
std::vector<ConvWindow> conv_plan_windows(int frame_width, int window_width, int halo);

class ConvRunner {
public:
    // `sets` independent input/output buffer pairs per context, so a caller can
    // keep one frame on the NPU while filling the next. With host_buffers the
    // runner allocates them from each context's heap; otherwise every pair has
    // to be supplied with use_imported() before use.
    bool init(const ConvDesign& design, int contexts, int frame_width, int frame_height, int halo,
              int sets = 1, bool host_buffers = true);

    // Wraps another device's dma-bufs as a set's buffers on one context.
    bool use_imported(int set, int ctx, int in_dmabuf, size_t in_size, int out_dmabuf, size_t out_size);

    // Cuts an interleaved frame (in_channels bytes per pixel) into the set's
    // input buffers and flushes them for the NPU.
    void pack(int set, const uint8_t* frame_hwc);

    bool submit(int set);
    bool wait(int set, uint32_t timeout_ms = 60000);
    bool run(int set) { return submit(set) && wait(set); }

    // Writes the valid centre of every window into a channel-planar frame of
    // out_channels x frame_height x frame_width bytes.
    void stitch(int set, uint8_t* frame_chw) const;

    const std::vector<ConvWindow>& windows() const { return m_windows; }
    int contexts() const { return (int)m_ctx.size(); }
    const ConvDesign& design() const { return *m_design; }
    BufferObject* input(int set, int ctx) const { return m_ctx[ctx]->in[set].get(); }
    BufferObject* output(int set, int ctx) const { return m_ctx[ctx]->out[set].get(); }

private:
    struct Context {
        Xdna1Driver drv;
        std::vector<std::unique_ptr<BufferObject>> in, out;
        std::vector<uint64_t> seq;
    };
    const ConvDesign* m_design = nullptr;
    int m_frame_width = 0, m_frame_height = 0;
    std::vector<ConvWindow> m_windows;
    std::vector<std::unique_ptr<Context>> m_ctx;
};

} // namespace ggml_xdna1
