// GGML backend for the AMD XDNA1 / AIE2 NPU.
//
// Scope, deliberately narrow: GGML_OP_MUL_MAT, 2-D, INT8 on the NPU, for
// shapes a compiled kernel exists for. Everything else falls back to the CPU
// backend via supports_op() returning false.
//
// Decode is intentionally left on the CPU. The NPU needs INT8 weights (2.6 GB
// for a 2.6B model against 1.59 GB of Q4_K_M) and reaches ~19 GB/s through the
// shim against ~65 GB/s of DDR5 for the CPU, so single-token decode cannot win
// here regardless of kernel quality. XDNA1_MIN_BATCH (default 64) sets the
// smallest src1 column count that will be offloaded.

#include "ggml-xdna1.h"
#include "xdna1-driver.h"
#include "xdna1-tiling.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <chrono>

using namespace ggml_xdna1;

// Set XDNA1_PROFILE=1 to print where mul_mat time goes.
static bool xdna1_profile() { static bool p = getenv("XDNA1_PROFILE") != nullptr; return p; }
static double g_t_wq = 0, g_t_aq = 0, g_t_acp = 0, g_t_bpk = 0, g_t_npu = 0, g_t_out = 0;
struct Stopwatch {
    std::chrono::high_resolution_clock::time_point t0;
    double* sink;
    explicit Stopwatch(double* s) : t0(std::chrono::high_resolution_clock::now()), sink(s) {}
    ~Stopwatch() { if (xdna1_profile()) *sink += std::chrono::duration<double, std::milli>(
                       std::chrono::high_resolution_clock::now() - t0).count(); }
};

#define XDNA1_LOG(fmt, ...) fprintf(stderr, "[xdna1] " fmt "\n", ##__VA_ARGS__)

namespace {

constexpr int TILE = XDNA1_TILE;  // 64

// The driver's device heap. All three operands of one dispatch live here at
// once: A and B are M*K bytes each (B is replicated per M-tile) and C is
// M*64*4. A kernel needing more than this cannot be used, and must not be
// allowed to size the shared buffers -- one oversized kernel in the directory
// would otherwise fail allocation and disable the whole backend.
constexpr size_t HEAP_BYTES = 64ull * 1024 * 1024;

size_t dispatch_bytes(int M, int K, int N) {
    return 2ull * M * K + (size_t)M * N * sizeof(int32_t);
}

struct Kernel {
    int M = 0, K = 0, N = 0;
    std::vector<uint8_t> pdi;
    std::vector<uint8_t> insts;
    int cu = 0;
    bool ready = false;   // pipeline configured for the current BOs
};

struct PackedWeight {
    std::vector<int8_t> a;      // packed to the kernel's tile layout
    std::vector<float>  scale;  // per output row (length M)
    int M = 0, K = 0;
};

struct xdna1_context {
    Xdna1Driver drv;
    std::vector<Kernel> kernels;
    std::unique_ptr<BufferObject> bo_a, bo_b, bo_c;
    size_t cap_a = 0, cap_b = 0, cap_c = 0;

    std::unordered_map<const void*, PackedWeight> wcache;

    // scratch
    std::vector<float>   f32;
    std::vector<int8_t>  q8;
    std::vector<float>   bscale;
    std::vector<int8_t>  bblock;
    std::vector<int32_t> cbuf;

    int  min_batch = 64;
    bool ok = false;
    std::mutex mtx;
};

std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t n = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

// Reads kernels/gemm_<M>x<K>x<N>/{main.pdi,insts.bin}
std::vector<Kernel> discover_kernels(const std::string& dir) {
    std::vector<Kernel> out;
    DIR* d = opendir(dir.c_str());
    if (!d) return out;
    while (dirent* e = readdir(d)) {
        int M, K, N;
        if (sscanf(e->d_name, "gemm_%dx%dx%d", &M, &K, &N) != 3) continue;
        // Require an exact name match, so experimental variants such as
        // gemm_2304x2304x64_c4 are not silently picked up -- multi-core
        // kernels currently hang the NPU (see README).
        char canon[64];
        snprintf(canon, sizeof(canon), "gemm_%dx%dx%d", M, K, N);
        if (strcmp(canon, e->d_name) != 0) continue;
        if (N != TILE) continue;  // only N == 64 kernels are usable here
        if (dispatch_bytes(M, K, N) > HEAP_BYTES) {
            XDNA1_LOG("skipping %s: needs %zu MiB of the %zu MiB device heap",
                      e->d_name, dispatch_bytes(M, K, N) >> 20, HEAP_BYTES >> 20);
            continue;
        }
        Kernel k;
        k.M = M; k.K = K; k.N = N;
        k.pdi   = read_file(dir + "/" + e->d_name + "/main.pdi");
        k.insts = read_file(dir + "/" + e->d_name + "/insts.bin");
        if (!k.pdi.empty() && !k.insts.empty()) out.push_back(std::move(k));
    }
    closedir(d);
    std::sort(out.begin(), out.end(), [](const Kernel& a, const Kernel& b) {
        return std::tie(a.K, a.M) < std::tie(b.K, b.M);
    });
    return out;
}

const Kernel* find_kernel(const xdna1_context* ctx, int64_t M, int64_t K) {
    for (const auto& k : ctx->kernels) if (k.M == M && k.K == K) return &k;
    return nullptr;
}

// dst[m*K + k] = row-major f32 view of src0, dequantised
void dequant_rows(const ggml_tensor* t, float* dst, int64_t M, int64_t K) {
    const auto* tr = ggml_get_type_traits(t->type);
    const char* base = static_cast<const char*>(t->data);
    for (int64_t m = 0; m < M; ++m) {
        const char* row = base + m * t->nb[1];
        float* out = dst + m * K;
        if (t->type == GGML_TYPE_F32)      std::memcpy(out, row, K * sizeof(float));
        else if (tr && tr->to_float)       tr->to_float(row, out, K);
        else                               std::memset(out, 0, K * sizeof(float));
    }
}

} // namespace

// ---------------------------------------------------------------- buffer type

static const char* xdna1_buft_name(ggml_backend_buffer_type_t) { return "XDNA1"; }
static void* xdna1_buf_get_base(ggml_backend_buffer_t b) { return b->context; }
static void  xdna1_buf_free(ggml_backend_buffer_t b) { free(b->context); }
static void  xdna1_buf_set(ggml_backend_buffer_t, ggml_tensor* t, const void* d, size_t off, size_t n) {
    std::memcpy(static_cast<char*>(t->data) + off, d, n);
}
static void  xdna1_buf_get(ggml_backend_buffer_t, const ggml_tensor* t, void* d, size_t off, size_t n) {
    std::memcpy(d, static_cast<const char*>(t->data) + off, n);
}
static void  xdna1_buf_memset(ggml_backend_buffer_t, ggml_tensor* t, uint8_t v, size_t off, size_t n) {
    std::memset(static_cast<char*>(t->data) + off, v, n);
}
static bool  xdna1_buf_cpy(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {
    if (!ggml_backend_buffer_is_host(src->buffer)) return false;
    std::memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}
static void  xdna1_buf_clear(ggml_backend_buffer_t b, uint8_t v) { std::memset(b->context, v, b->size); }

static const ggml_backend_buffer_i xdna1_buffer_i = {
    /* .free_buffer   = */ xdna1_buf_free,
    /* .get_base      = */ xdna1_buf_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ xdna1_buf_memset,
    /* .set_tensor    = */ xdna1_buf_set,
    /* .get_tensor    = */ xdna1_buf_get,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ xdna1_buf_cpy,
    /* .clear         = */ xdna1_buf_clear,
    /* .reset         = */ NULL,
};

static ggml_backend_buffer_t xdna1_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    void* p = std::aligned_alloc(64, ((size + 63) / 64) * 64);
    if (!p) return NULL;
    return ggml_backend_buffer_init(buft, xdna1_buffer_i, p, size);
}
static size_t xdna1_buft_align(ggml_backend_buffer_type_t) { return 64; }
static bool   xdna1_buft_is_host(ggml_backend_buffer_type_t) { return true; }

static ggml_backend_buffer_type xdna1_buft = {
    /* .iface = */ {
        /* .get_name       = */ xdna1_buft_name,
        /* .alloc_buffer   = */ xdna1_buft_alloc,
        /* .get_alignment  = */ xdna1_buft_align,
        /* .get_max_size   = */ NULL,
        /* .get_alloc_size = */ NULL,
        /* .is_host        = */ xdna1_buft_is_host,
    },
    /* .device  = */ NULL,
    /* .context = */ NULL,
};

// -------------------------------------------------------------------- mul_mat

static bool xdna1_mul_mat(xdna1_context* ctx, const ggml_tensor* src0,
                          const ggml_tensor* src1, ggml_tensor* dst) {
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];

    const Kernel* kern = find_kernel(ctx, M, K);
    if (!kern) return false;

    GemmShape shape{ (int)M, (int)K, TILE };
    if (!shape.valid()) return false;

    // --- weights: dequantise, per-row INT8 quantise, pack. Cached by pointer.
    auto it = ctx->wcache.find(src0->data);
    if (it == ctx->wcache.end()) {
        Stopwatch sw(&g_t_wq);
        PackedWeight w;
        w.M = (int)M; w.K = (int)K;
        w.scale.resize(M);
        ctx->f32.resize((size_t)M * K);
        dequant_rows(src0, ctx->f32.data(), M, K);

        std::vector<int8_t> rows((size_t)M * K);
        for (int64_t m = 0; m < M; ++m) {
            const float* r = ctx->f32.data() + m * K;
            float mx = 0.0f;
            for (int64_t k = 0; k < K; ++k) mx = std::max(mx, std::fabs(r[k]));
            const float s = mx / 127.0f;
            w.scale[m] = s;
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            int8_t* q = rows.data() + m * K;
            for (int64_t k = 0; k < K; ++k)
                q[k] = (int8_t)std::lround(std::max(-127.0f, std::min(127.0f, r[k] * inv)));
        }
        w.a.resize(shape.a_elems());
        pack_a(rows.data(), w.a.data(), shape);
        it = ctx->wcache.emplace(src0->data, std::move(w)).first;
    }
    const PackedWeight& w = it->second;

    // --- activations: per-column INT8 quantise (a column of B is a row of src1)
    const int64_t n_blocks = (N + TILE - 1) / TILE;
    ctx->f32.resize((size_t)N * K);
    ctx->q8.resize((size_t)N * K);
    ctx->bscale.assign(N, 0.0f);
    {
        Stopwatch sw(&g_t_aq);
        const auto* tr = ggml_get_type_traits(src1->type);
        const char* base = static_cast<const char*>(src1->data);
        for (int64_t n = 0; n < N; ++n) {
            const char* row = base + n * src1->nb[1];
            float* out = ctx->f32.data() + n * K;
            if (src1->type == GGML_TYPE_F32) std::memcpy(out, row, K * sizeof(float));
            else if (tr && tr->to_float)     tr->to_float(row, out, K);
            else                             std::memset(out, 0, K * sizeof(float));

            float mx = 0.0f;
            for (int64_t k = 0; k < K; ++k) mx = std::max(mx, std::fabs(out[k]));
            const float s = mx / 127.0f;
            ctx->bscale[n] = s;
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            int8_t* q = ctx->q8.data() + n * K;
            for (int64_t k = 0; k < K; ++k)
                q[k] = (int8_t)std::lround(std::max(-127.0f, std::min(127.0f, out[k] * inv)));
        }
    }

    { Stopwatch sw(&g_t_acp);
      std::memcpy(ctx->bo_a->host_ptr, w.a.data(), w.a.size());
      ctx->bo_a->sync_to_device(w.a.size()); }

    ctx->cbuf.resize(shape.c_elems());
    float* dst_f = static_cast<float*>(dst->data);

    for (int64_t blk = 0; blk < n_blocks; ++blk) {
        // B tile block: columns [blk*64, blk*64+64), zero padded.
        // The stream wants B repeated once per M-tile, but with a single N-tile
        // every repeat is byte-identical, so build one copy and replicate it.
        Stopwatch* swb = new Stopwatch(&g_t_bpk);
        const size_t kspan = (size_t)shape.kt() * TILE * TILE;
        ctx->bblock.assign(kspan, 0);
        for (int kt = 0; kt < shape.kt(); ++kt) {
            int8_t* tile = ctx->bblock.data() + (size_t)kt * TILE * TILE;
            const int64_t kbase = kt * TILE;
            for (int n = 0; n < TILE; ++n) {
                const int64_t gn = blk * TILE + n;
                if (gn >= N) continue;
                const int8_t* col = ctx->q8.data() + (size_t)gn * K + kbase;
                for (int k = 0; k < TILE; ++k) tile[tile_off_b(k, n)] = col[k];
            }
        }
        // Replicate straight into the device buffer; staging it in a host
        // vector first would double this copy, and it is the largest one here.
        int8_t* bdst = static_cast<int8_t*>(ctx->bo_b->host_ptr);
        for (int mt = 0; mt < shape.mt(); ++mt)
            std::memcpy(bdst + (size_t)mt * kspan, ctx->bblock.data(), kspan);
        ctx->bo_b->sync_to_device(shape.b_elems());
        delete swb;

        // Re-arm the pipeline for this shape's kernel. The instruction stream
        // is a few hundred bytes, so re-patching per dispatch is far cheaper
        // than keeping a pipeline slot per kernel (there are only four).
        if (!ctx->drv.setup_gemm_pipeline(0, kern->insts.data(), kern->insts.size(),
                                          *ctx->bo_a, *ctx->bo_b, *ctx->bo_c, kern->cu)) {
            return false;
        }

        uint64_t seq = 0;
        { Stopwatch sw(&g_t_npu);
        if (!ctx->drv.submit_gemm_async(0, *ctx->bo_a, *ctx->bo_b, *ctx->bo_c, &seq)) return false;
        if (!ctx->drv.wait_gemm_seq(seq, 60000)) return false;
        ctx->bo_c->sync_from_device(shape.c_elems() * sizeof(int32_t)); }

        Stopwatch swo(&g_t_out);
        const int32_t* c = static_cast<const int32_t*>(ctx->bo_c->host_ptr);
        // dst is column-major in this layout (ne0 = M is contiguous), so walk
        // n on the outside and m on the inside: that makes the writes
        // sequential instead of striding by M floats per element.
        const int n_valid = (int)std::min<int64_t>(TILE, N - blk * TILE);
        for (int n = 0; n < n_valid; ++n) {
            const int64_t gn = blk * TILE + n;
            const float sb = ctx->bscale[gn];
            float* out = dst_f + gn * M;
            for (int mt = 0; mt < shape.mt(); ++mt) {
                const int32_t* tile = c + (size_t)mt * TILE * TILE;
                const float* sa = w.scale.data() + mt * TILE;
                float* o = out + mt * TILE;
                for (int m = 0; m < TILE; ++m)
                    o[m] = (float)tile[tile_off_c(m, n)] * sa[m] * sb;
            }
        }
    }
    return true;
}

// ------------------------------------------------------------------- backend

static const char* xdna1_get_name(ggml_backend_t) { return "XDNA1"; }

static void xdna1_free(ggml_backend_t backend) {
    if (xdna1_profile()) {
        const double tot = g_t_wq + g_t_aq + g_t_acp + g_t_bpk + g_t_npu + g_t_out;
        XDNA1_LOG("profile (ms): weight-quant %.0f  act-quant %.0f  A-copy %.0f  "
                  "B-pack %.0f  NPU %.0f  output %.0f  | total %.0f",
                  g_t_wq, g_t_aq, g_t_acp, g_t_bpk, g_t_npu, g_t_out, tot);
    }
    delete static_cast<xdna1_context*>(backend->context);
    delete backend;
}

static enum ggml_status xdna1_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) {
    auto* ctx = static_cast<xdna1_context*>(backend->context);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor* node = cgraph->nodes[i];
        if (ggml_is_empty(node)) continue;
        // View-like nodes carry no computation but the scheduler still places
        // them in a backend's split, so they must be tolerated as no-ops.
        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                continue;
            default:
                break;
        }
        if (node->op != GGML_OP_MUL_MAT) {
            // supports_op() only ever accepts MUL_MAT, so reaching here means
            // the scheduler and this switch disagree. Fail loudly rather than
            // leave the destination holding stale data.
            XDNA1_LOG("unsupported op %s reached graph_compute", ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }
        if (!xdna1_mul_mat(ctx, node->src[0], node->src[1], node)) {
            XDNA1_LOG("mul_mat failed for %lldx%lld", (long long)node->src[0]->ne[1],
                      (long long)node->src[0]->ne[0]);
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_i xdna1_backend_i = {
    /* .get_name            = */ xdna1_get_name,
    /* .free                = */ xdna1_free,
    /* .set_tensor_async    = */ NULL,
    /* .get_tensor_async    = */ NULL,
    /* .set_tensor_2d_async = */ NULL,
    /* .get_tensor_2d_async = */ NULL,
    /* .cpy_tensor_async    = */ NULL,
    /* .synchronize         = */ NULL,
    /* .graph_plan_create   = */ NULL,
    /* .graph_plan_free     = */ NULL,
    /* .graph_plan_update   = */ NULL,
    /* .graph_plan_compute  = */ NULL,
    /* .graph_compute       = */ xdna1_graph_compute,
    /* .event_record        = */ NULL,
    /* .event_wait          = */ NULL,
    /* .graph_optimize      = */ NULL,
};

// -------------------------------------------------------------------- device

static ggml_backend_device xdna1_device;
static ggml_backend_reg    xdna1_reg_obj;

static const char* xdna1_dev_name(ggml_backend_dev_t) { return "xdna1"; }
static const char* xdna1_dev_desc(ggml_backend_dev_t) { return "AMD Ryzen AI NPU (XDNA1 / AIE2)"; }
static void xdna1_dev_memory(ggml_backend_dev_t, size_t* free_, size_t* total) {
    *total = 64ull * 1024 * 1024;   // device heap
    *free_ = *total;
}
static enum ggml_backend_dev_type xdna1_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }

static bool xdna1_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    if (!op || op->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor* a = op->src[0];
    const ggml_tensor* b = op->src[1];
    if (!a || !b) return false;
    if (op->type != GGML_TYPE_F32) return false;
    if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) return false;
    if (a->ne[0] % TILE || a->ne[1] % TILE) return false;
    if (!ggml_is_contiguous(b)) return false;

    auto* ctx = static_cast<xdna1_context*>(dev->context);
    if (!ctx || !ctx->ok) return false;
    if (b->ne[1] < ctx->min_batch) return false;   // decode stays on the CPU
    return find_kernel(ctx, a->ne[1], a->ne[0]) != nullptr;
}

static bool xdna1_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);
}
static ggml_backend_buffer_type_t xdna1_dev_buft(ggml_backend_dev_t) { return &xdna1_buft; }

static ggml_backend_t xdna1_dev_init(ggml_backend_dev_t dev, const char*) {
    return ggml_backend_xdna1_init();
}

static void xdna1_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name        = xdna1_dev_name(dev);
    props->description = xdna1_dev_desc(dev);
    props->type        = xdna1_dev_type(dev);
    xdna1_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = { /*async*/ false, /*host_buffer*/ false, /*buffer_from_host_ptr*/ false, /*events*/ false };
}

static const ggml_backend_device_i xdna1_device_i = {
    /* .get_name             = */ xdna1_dev_name,
    /* .get_description      = */ xdna1_dev_desc,
    /* .get_memory           = */ xdna1_dev_memory,
    /* .get_type             = */ xdna1_dev_type,
    /* .get_props            = */ xdna1_dev_props,
    /* .init_backend         = */ xdna1_dev_init,
    /* .get_buffer_type      = */ xdna1_dev_buft,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ xdna1_dev_supports_op,
    /* .supports_buft        = */ xdna1_dev_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// ----------------------------------------------------------------------- reg

static xdna1_context* g_ctx = nullptr;

static bool xdna1_bring_up() {
    if (g_ctx) return g_ctx->ok;
    auto* ctx = new xdna1_context();

    const char* dir = getenv("XDNA1_KERNELS");
    ctx->kernels = discover_kernels(dir ? dir : "kernels");
    if (ctx->kernels.empty()) {
        XDNA1_LOG("no kernels found in %s -- set XDNA1_KERNELS", dir ? dir : "kernels");
        g_ctx = ctx;
        return false;
    }
    if (const char* mb = getenv("XDNA1_MIN_BATCH")) ctx->min_batch = atoi(mb);

    if (!ctx->drv.init("/dev/accel/accel0", 1)) { g_ctx = ctx; return false; }

    std::vector<std::pair<const uint8_t*, size_t>> pdis;
    for (auto& k : ctx->kernels) pdis.emplace_back(k.pdi.data(), k.pdi.size());
    const size_t n_cu = ctx->drv.load_kernels(pdis);
    if (n_cu != ctx->kernels.size()) {
        XDNA1_LOG("registered %zu of %zu kernels as CUs", n_cu, ctx->kernels.size());
        g_ctx = ctx;
        return false;
    }
    for (size_t i = 0; i < ctx->kernels.size(); ++i) ctx->kernels[i].cu = (int)i;

    // BOs sized for the largest kernel
    for (const auto& k : ctx->kernels) {
        GemmShape s{ k.M, k.K, k.N };
        ctx->cap_a = std::max(ctx->cap_a, s.a_elems());
        ctx->cap_b = std::max(ctx->cap_b, s.b_elems());
        ctx->cap_c = std::max(ctx->cap_c, s.c_elems() * sizeof(int32_t));
    }
    ctx->bo_a = ctx->drv.alloc_bo(ctx->cap_a, BoType::Dev);
    ctx->bo_b = ctx->drv.alloc_bo(ctx->cap_b, BoType::Dev);
    ctx->bo_c = ctx->drv.alloc_bo(ctx->cap_c, BoType::Dev);
    if (!ctx->bo_a || !ctx->bo_b || !ctx->bo_c) { g_ctx = ctx; return false; }

    ctx->ok = true;
    XDNA1_LOG("ready: %zu kernels, min_batch=%d, heap a/b/c = %zu/%zu/%zu KiB",
              ctx->kernels.size(), ctx->min_batch,
              ctx->cap_a / 1024, ctx->cap_b / 1024, ctx->cap_c / 1024);
    g_ctx = ctx;
    return true;
}

static ggml_guid_t xdna1_guid(void) {
    static ggml_guid g = { 0x58,0x44,0x4e,0x41,0x31,0x00,0x00,0x00,
                           0x41,0x49,0x45,0x32,0x00,0x00,0x00,0x01 };
    return &g;
}

bool ggml_backend_is_xdna1(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, xdna1_guid());
}

ggml_backend_t ggml_backend_xdna1_init(void) {
    if (!xdna1_bring_up()) return NULL;
    return new ggml_backend{
        /* .guid    = */ xdna1_guid(),
        /* .iface   = */ xdna1_backend_i,
        /* .device  = */ &xdna1_device,
        /* .context = */ g_ctx,
    };
}

static const char* xdna1_reg_name(ggml_backend_reg_t) { return "XDNA1"; }
static size_t xdna1_reg_dev_count(ggml_backend_reg_t) { return xdna1_bring_up() ? 1 : 0; }
static ggml_backend_dev_t xdna1_reg_dev(ggml_backend_reg_t reg, size_t) {
    xdna1_device.iface   = xdna1_device_i;
    xdna1_device.reg     = reg;
    xdna1_device.context = g_ctx;
    xdna1_buft.device    = &xdna1_device;
    return &xdna1_device;
}

static const ggml_backend_reg_i xdna1_reg_i = {
    /* .get_name         = */ xdna1_reg_name,
    /* .get_device_count = */ xdna1_reg_dev_count,
    /* .get_device       = */ xdna1_reg_dev,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_xdna1_reg(void) {
    xdna1_reg_obj.api_version = GGML_BACKEND_API_VERSION;
    xdna1_reg_obj.iface       = xdna1_reg_i;
    xdna1_reg_obj.context     = NULL;
    return &xdna1_reg_obj;
}

extern "C" {
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void) {
    return ggml_backend_xdna1_reg();
}
}
