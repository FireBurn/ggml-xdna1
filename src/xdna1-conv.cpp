#include "xdna1-conv.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace ggml_xdna1 {

namespace {

bool slurp(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    out.resize((size_t)f.tellg());
    f.seekg(0);
    f.read((char*)out.data(), (std::streamsize)out.size());
    return (bool)f;
}

// design.json is written by kernel/gen_upscaler.py; only integers are needed.
bool json_int(const std::string& text, const char* key, long& value) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t at = text.find(k);
    if (at == std::string::npos) return false;
    value = strtol(text.c_str() + at + k.size(), nullptr, 10);
    return true;
}

} // namespace

bool ConvDesign::load(const std::string& dir, ConvDesign& d, std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return false;
    };
    std::vector<uint8_t> json;
    if (!slurp(dir + "/main.pdi", d.pdi)) return fail("cannot read " + dir + "/main.pdi");
    if (!slurp(dir + "/insts.bin", d.insts)) return fail("cannot read " + dir + "/insts.bin");
    if (!slurp(dir + "/design.json", json)) return fail("cannot read " + dir + "/design.json");
    const std::string text(json.begin(), json.end());
    long w = 0, h = 0, t = 1, ib = 0, ob = 0, macs = 0;
    if (!json_int(text, "width", w) || !json_int(text, "height", h) || !json_int(text, "in_bytes", ib) ||
        !json_int(text, "out_bytes", ob) || !json_int(text, "macs", macs))
        return fail("design.json lacks width, height, in_bytes, out_bytes or macs");
    json_int(text, "windows", t);  // designs from before --windows carry one image
    const long pixels = w * h * t;
    if (w <= 0 || h <= 0 || t <= 0 || ib % pixels || ob % pixels)
        return fail("design.json sizes are inconsistent");
    d.width = (int)w;
    d.height = (int)h;
    d.windows = (int)t;
    d.in_bytes = (size_t)ib;
    d.out_bytes = (size_t)ob;
    d.in_channels = (int)(ib / pixels);
    d.out_channels = (int)(ob / pixels);
    d.macs = (double)macs;
    if (d.in_channels % 8 || d.out_channels % 8) return fail("channel counts are not multiples of 8");
    return true;
}

std::vector<ConvWindow> conv_plan_windows(int frame_width, int window_width, int halo) {
    std::vector<ConvWindow> ws;
    if (frame_width < window_width || window_width <= 2 * halo) return ws;
    const int stride = window_width - 2 * halo;
    int prev_hi = 0;
    for (int start = 0;; start += stride) {
        start = std::min(start, frame_width - window_width);
        const int lo = std::max(prev_hi, start == 0 ? 0 : start + halo);
        const int hi = start + window_width >= frame_width ? frame_width : start + window_width - halo;
        ws.push_back({ start, lo, hi });
        prev_hi = hi;
        if (hi == frame_width) break;
    }
    return ws;
}

bool ConvRunner::init(const ConvDesign& design, int contexts, int frame_width, int frame_height, int halo,
                      int sets, bool host_buffers) {
    m_design = &design;
    m_frame_width = frame_width;
    m_frame_height = frame_height;
    if (frame_height != design.height || contexts <= 0 || sets <= 0) {
        fprintf(stderr, "[xdna1-conv] frame height %d does not match the design's %d\n", frame_height, design.height);
        return false;
    }
    m_windows = conv_plan_windows(frame_width, design.width, halo);
    if (m_windows.empty() || (int)m_windows.size() > contexts * design.windows) {
        fprintf(stderr, "[xdna1-conv] %zu windows of %d px do not fit %d contexts of %d windows\n",
                m_windows.size(), design.width, contexts, design.windows);
        return false;
    }
    m_ctx.clear();
    for (int c = 0; c < contexts; ++c) {
        auto x = std::make_unique<Context>();
        if (!x->drv.init("/dev/accel/accel0", 1) || !x->drv.load_pdi(design.pdi.data(), design.pdi.size()))
            return false;
        x->in.resize(sets);
        x->out.resize(sets);
        x->seq.assign(sets, 0);
        for (int s = 0; s < sets && host_buffers; ++s) {
            x->in[s] = x->drv.alloc_bo(design.in_bytes, BoType::Dev);
            x->out[s] = x->drv.alloc_bo(design.out_bytes, BoType::Dev);
            if (!x->in[s] || !x->out[s]) return false;
            if (!x->drv.setup_pipeline(s, design.insts.data(), design.insts.size(), { x->in[s].get(), x->out[s].get() }))
                return false;
        }
        m_ctx.push_back(std::move(x));
    }
    return true;
}

bool ConvRunner::use_imported(int set, int ctx, int in_dmabuf, size_t in_size, int out_dmabuf, size_t out_size) {
    Context& x = *m_ctx[ctx];
    x.in[set] = x.drv.import_dmabuf(in_dmabuf, in_size);
    x.out[set] = x.drv.import_dmabuf(out_dmabuf, out_size);
    return x.in[set] && x.out[set] &&
           x.drv.setup_pipeline(set, m_design->insts.data(), m_design->insts.size(), { x.in[set].get(), x.out[set].get() });
}

void ConvRunner::pack(int set, const uint8_t* src) {
    const ConvDesign& d = *m_design;
    const int C = d.in_channels, W = d.width, H = d.height, per = d.windows;
    for (size_t c = 0; c < m_ctx.size(); ++c) {
        uint8_t* dst = (uint8_t*)m_ctx[c]->in[set]->host_ptr;
        for (int k = 0; k < per; ++k) {
            // unused slots repeat the last window so every dispatch is full
            const ConvWindow& w = m_windows[std::min(c * per + k, m_windows.size() - 1)];
            for (int y = 0; y < H; ++y) {
                const uint8_t* row = src + ((size_t)y * m_frame_width + w.start) * C;
                uint8_t* out = dst + ((size_t)k * H + y) * W * C;
                for (int b = 0; b < C / 8; ++b)
                    for (int x = 0; x < W; ++x)
                        std::memcpy(out + ((size_t)b * W + x) * 8, row + (size_t)x * C + b * 8, 8);
            }
        }
        m_ctx[c]->in[set]->sync_to_device();
    }
}

bool ConvRunner::submit(int set) {
    for (auto& x : m_ctx)
        if (!x->drv.submit_async(set, { x->in[set].get(), x->out[set].get() }, &x->seq[set])) return false;
    return true;
}

bool ConvRunner::wait(int set, uint32_t timeout_ms) {
    for (auto& x : m_ctx)
        if (!x->drv.wait_gemm_seq(x->seq[set], timeout_ms) || !x->drv.command_completed(set)) return false;
    return true;
}

void ConvRunner::stitch(int set, uint8_t* dst) const {
    const ConvDesign& d = *m_design;
    const int C = d.out_channels, W = d.width, H = d.height, per = d.windows;
    for (size_t i = 0; i < m_windows.size(); ++i) {
        const ConvWindow& w = m_windows[i];
        BufferObject* bo = m_ctx[i / per]->out[set].get();
        bo->sync_from_device();
        const uint8_t* src = (const uint8_t*)bo->host_ptr + (i % per) * (size_t)H * W * C;
        for (int y = 0; y < H; ++y) {
            const uint8_t* row = src + (size_t)y * W * C;
            for (int ch = 0; ch < C; ++ch) {
                const size_t base = (size_t)(ch / 8) * W * 8 + ch % 8;
                uint8_t* out = dst + ((size_t)ch * H + y) * m_frame_width;
                for (int x = w.lo; x < w.hi; ++x) out[x] = row[base + (size_t)(x - w.start) * 8];
            }
        }
    }
}

} // namespace ggml_xdna1
