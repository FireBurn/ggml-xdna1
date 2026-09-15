#include "xdna1-fsr4.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>

namespace ggml_xdna1 {

namespace {

using clk = std::chrono::steady_clock;

double us_since(clk::time_point t) {
    return std::chrono::duration<double, std::micro>(clk::now() - t).count();
}

bool slurp(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    out.resize((size_t)f.tellg());
    f.seekg(0);
    f.read((char*)out.data(), (std::streamsize)out.size());
    return (bool)f;
}

// design.json is flat and written by kernel/gen_fsr4.py.
bool json_long(const std::string& text, const char* key, long& value) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t at = text.find(k);
    if (at == std::string::npos) return false;
    value = strtol(text.c_str() + at + k.size(), nullptr, 10);
    return true;
}

bool json_string(const std::string& text, const char* key, std::string& value) {
    const std::string k = std::string("\"") + key + "\": \"";
    const size_t at = text.find(k);
    if (at == std::string::npos) return false;
    const size_t end = text.find('"', at + k.size());
    value = text.substr(at + k.size(), end - at - k.size());
    return true;
}

// Runs fn(strip) for every strip on its own thread.
template <typename F>
void each_strip(int n, F fn) {
    std::vector<std::thread> ts;
    for (int s = 1; s < n; ++s) ts.emplace_back(fn, s);
    fn(0);
    for (auto& t : ts) t.join();
}

} // namespace

bool Fsr4Pass::load(const std::string& dir, int number, Fsr4Pass& p, std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return false;
    };
    std::vector<uint8_t> json;
    if (!slurp(dir + "/main.pdi", p.pdi)) return fail("cannot read " + dir + "/main.pdi");
    if (!slurp(dir + "/insts.bin", p.insts)) return fail("cannot read " + dir + "/insts.bin");
    if (!slurp(dir + "/design.json", json)) return fail("cannot read " + dir + "/design.json");
    const std::string t(json.begin(), json.end());
    long v[20] = {};
    const char* keys[] = { "strips", "strip_width", "halo", "out_width", "out_rows", "in_bytes", "skip_bytes",
                           "out_bytes", "macs", "in_w", "in_h", "in_c", "in_offset", "out_w", "out_h", "out_c",
                           "out_offset", "skip_w", "skip_h", "skip_c" };
    for (int i = 0; i < 20; ++i)
        if (!json_long(t, keys[i], v[i])) return fail(dir + "/design.json lacks " + keys[i]);
    long skip_offset = 0, windows = 1;
    json_long(t, "windows", windows);  // designs from before windows carry one
    if (!json_long(t, "skip_offset", skip_offset) || !json_string(t, "op", p.op))
        return fail(dir + "/design.json lacks skip_offset or op");
    p.number = number;
    p.strips = (int)v[0];
    p.windows = (int)windows;
    p.strip_width = (int)v[1];
    p.halo = (int)v[2];
    p.out_width = (int)v[3];
    p.out_rows = (int)v[4];
    p.in_bytes = (size_t)v[5];
    p.skip_bytes = (size_t)v[6];
    p.out_bytes = (size_t)v[7];
    p.macs = (double)v[8];
    p.in = { (int)v[9], (int)v[10], (int)v[11], (size_t)v[12] };
    p.out = { (int)v[13], (int)v[14], (int)v[15], (size_t)v[16] };
    p.skip = { (int)v[17], (int)v[18], (int)v[19], (size_t)skip_offset };
    if (p.strips <= 0 || p.windows <= 0 || p.in.w != p.strips * p.windows * p.strip_width || p.in.c % 8 || p.out.c % 8)
        return fail(dir + "/design.json geometry is inconsistent");
    return true;
}

const Fsr4Pass* Fsr4Npu::pass(int number) const {
    for (const auto& p : m_passes)
        if (p.number == number) return &p;
    return nullptr;
}

bool Fsr4Npu::init(const std::string& root, int first, int last) {
    m_passes.clear();
    m_ctx.clear();
    std::string err;
    for (int n = first; n <= last; ++n) {
        Fsr4Pass p;
        if (!Fsr4Pass::load(root + "/pass" + std::to_string(n), n, p, &err)) {
            fprintf(stderr, "[xdna1-fsr4] %s\n", err.c_str());
            return false;
        }
        if (!m_passes.empty() && p.strips != m_passes[0].strips) {
            fprintf(stderr, "[xdna1-fsr4] pass%d has %d strips, pass%d %d\n", n, p.strips, first, m_passes[0].strips);
            return false;
        }
        m_passes.push_back(std::move(p));
    }
    size_t in_max = 0, skip_max = 1, out_max = 0;
    std::vector<std::pair<const uint8_t*, size_t>> pdis;
    for (const auto& p : m_passes) {
        in_max = std::max(in_max, p.in_bytes);
        skip_max = std::max(skip_max, p.skip_bytes);
        out_max = std::max(out_max, p.out_bytes);
        pdis.emplace_back(p.pdi.data(), p.pdi.size());
    }
    for (int s = 0; s < m_passes[0].strips; ++s) {
        auto x = std::make_unique<Context>();
        if (!x->drv.init("/dev/accel/accel0", 1)) return false;
        if (x->drv.load_kernels(pdis) != pdis.size()) {
            fprintf(stderr, "[xdna1-fsr4] context %d: registering %zu passes failed\n", s, pdis.size());
            return false;
        }
        x->in = x->drv.alloc_bo(in_max, BoType::Dev);
        x->skip = x->drv.alloc_bo(skip_max, BoType::Dev);
        x->out = x->drv.alloc_bo(out_max, BoType::Dev);
        if (!x->in || !x->skip || !x->out) return false;
        m_ctx.push_back(std::move(x));
    }
    return true;
}

// Strips of a tensor into the kernels' row layout, [c/8 blocks][w px][8 ch]:
// columns [x0, x0 + w) of every row, zero outside the frame.
static void strip_rows(const uint8_t* scratch, const Fsr4Tensor& t, int x0, int w, uint8_t* dst) {
    const int C = t.c, B = C / 8;
    const size_t row = (size_t)C * w;
    std::memset(dst, 0, row * t.h);
    const int lo = std::max(0, -x0), hi = std::min(w, t.w - x0);
    for (int y = 0; y < t.h; ++y) {
        const uint8_t* src = scratch + t.offset + (size_t)y * t.w * C;
        uint8_t* d = dst + (size_t)y * row;
        for (int b = 0; b < B; ++b)
            for (int i = lo; i < hi; ++i)
                std::memcpy(d + ((size_t)b * w + i) * 8, src + (size_t)(x0 + i) * C + b * 8, 8);
    }
}

void Fsr4Npu::pack(const Fsr4Pass& p, int column, const uint8_t* scratch, Context& x) const {
    // every pass but k2s2 starts with a 3x3 and takes one halo pixel per side
    const int sw = p.strip_width, in_halo = p.op == "k2s2" ? 0 : 1;
    const size_t in_per = p.in_bytes / p.windows, skip_per = p.skip_bytes / p.windows;
    for (int k = 0; k < p.windows; ++k) {
        const int s = column * p.windows + k;
        strip_rows(scratch, p.in, s * sw - in_halo, sw + 2 * in_halo, (uint8_t*)x.in->host_ptr + k * in_per);
        if (p.skip_bytes)
            strip_rows(scratch, p.skip, s * p.out_width, p.out_width, (uint8_t*)x.skip->host_ptr + k * skip_per);
    }
    x.in->sync_to_device(p.in_bytes);
    if (p.skip_bytes) x.skip->sync_to_device(p.skip_bytes);
}

void Fsr4Npu::unpack(const Fsr4Pass& p, int column, uint8_t* scratch, Context& x) const {
    x.out->sync_from_device(p.out_bytes);
    const Fsr4Tensor& t = p.out;
    const int C = t.c, B = C / 8, w = p.out_width;
    // an output strip covers frame columns [x0, x0 + keep) from its pixel `lo`
    const int keep = p.halo ? p.strip_width : w;
    const int lo = p.halo;
    const size_t row = (size_t)C * w, out_per = p.out_bytes / p.windows;
    for (int k = 0; k < p.windows; ++k) {
        const uint8_t* src = (const uint8_t*)x.out->host_ptr + k * out_per;
        const int x0 = (column * p.windows + k) * keep;
        for (int y = 0; y < t.h; ++y) {
            const uint8_t* r = src + (size_t)y * row;
            uint8_t* dst = scratch + t.offset + (size_t)y * t.w * C;
            for (int b = 0; b < B; ++b)
                for (int i = 0; i < keep; ++i)
                    std::memcpy(dst + (size_t)(x0 + i) * C + b * 8, r + ((size_t)b * w + lo + i) * 8, 8);
        }
    }
}

bool Fsr4Npu::run_pass(int number, uint8_t* scratch, Timing* timing) {
    const Fsr4Pass* p = pass(number);
    if (!p) return false;
    const int cu = (int)(p - m_passes.data());
    const int n = (int)m_ctx.size();
    Timing t;

    auto t0 = clk::now();
    each_strip(n, [&](int s) { pack(*p, s, scratch, *m_ctx[s]); });
    t.pack_us = us_since(t0);

    t0 = clk::now();
    std::vector<uint64_t> seq(n);
    bool ok = true;
    for (int s = 0; s < n && ok; ++s) {
        Context& x = *m_ctx[s];
        std::vector<const BufferObject*> args = { x.in.get() };
        if (p->skip_bytes) args.push_back(x.skip.get());
        args.push_back(x.out.get());
        ok = x.drv.setup_pipeline(0, p->insts.data(), p->insts.size(), args, cu) &&
             x.drv.submit_async(0, args, &seq[s]);
    }
    for (int s = 0; s < n && ok; ++s)
        ok = m_ctx[s]->drv.wait_gemm_seq(seq[s], 60000) && m_ctx[s]->drv.command_completed(0);
    t.npu_us = us_since(t0);
    if (!ok) {
        fprintf(stderr, "[xdna1-fsr4] pass%d failed on the NPU\n", number);
        return false;
    }

    t0 = clk::now();
    each_strip(n, [&](int s) { unpack(*p, s, scratch, *m_ctx[s]); });
    t.unpack_us = us_since(t0);
    if (timing) *timing = t;
    return true;
}

} // namespace ggml_xdna1
