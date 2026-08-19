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
#include "xdna1-kernel.h"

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
#include <condition_variable>
#include <functional>
#include <thread>
#include <immintrin.h>

using namespace ggml_xdna1;

// Set XDNA1_PROFILE=1 to print where mul_mat time goes.
static bool xdna1_profile() { static bool p = getenv("XDNA1_PROFILE") != nullptr; return p; }
static double g_t_wq = 0, g_t_aq = 0, g_t_acp = 0, g_t_bpk = 0, g_t_npu = 0, g_t_out = 0;
static double g_t_bup = 0, g_t_hw = 0, g_t_aup = 0, g_t_cget = 0;
// Sinks are only ever written from the calling thread; phases that fan out to
// the pool are timed around the whole pool.run() call, giving wall time.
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

// A hardware context accepts at most this many compute units. Exceeding it
// makes CONFIG_HWCTX fail, which previously took the whole backend down and
// let llama.cpp fall back to the CPU without saying so.
constexpr size_t MAX_CUS = 32;

size_t dispatch_bytes(int M, int K, int N) {
    return 2ull * M * K + (size_t)M * N * sizeof(int32_t);
}

struct Kernel {
    int M = 0, K = 0, N = 0;
    int cores = 1;        // core tiles per column this kernel drives
    size_t b_elems = 0;
    std::vector<uint8_t> pdi;
    std::vector<uint8_t> insts;
    int cu = 0;
    bool ready = false;   // pipeline configured for the current BOs
};

struct PackedWeight {
    std::vector<int8_t> a;      // packed per shard, so a shard's slice is contiguous
    std::vector<float>  scale;  // per output row (length M)
    int M = 0, K = 0;
    int shards = 0, cores = 0;  // layout this packing was produced for
};

// How a matmul is spread over the device: `shards` hardware contexts, each
// driving `cores` core tiles in its column. More total cores is better, and
// four-core kernels need M/shards to be a multiple of 64*4.
struct Split { int shards = 0, cores = 0; };

// One hardware context. The firmware serialises commands within a context but
// partitions spatially across them, so N contexts driven from N threads run N
// GEMMs genuinely in parallel -- measured at 4.05x for four. A multi-worker
// kernel does not achieve this; it hangs (see README).
struct Shard {
    Xdna1Driver drv;
    std::unique_ptr<BufferObject> bo_a, bo_c;
    // Two B buffers: block i+1 is packed and uploaded while block i runs on the
    // NPU. Uploads used to sit in the shadow of a blocking wait.
    std::unique_ptr<BufferObject> bo_b[2];
    std::vector<int32_t> cstage;   // C for the shard's whole M range
    // Which weight slice currently sits in bo_a, so it is not re-uploaded for
    // every N-block. Weights do not change between blocks of the same matmul.
    const void* a_src = nullptr;
    size_t      a_off = SIZE_MAX;
};

// Fixed pool, so a dispatch does not pay thread creation. Shard 0 runs on the
// calling thread.
class ShardPool {
public:
    void start(int n) {
        m_n = n;
        for (int i = 1; i < n; ++i) m_th.emplace_back([this, i] { loop(i); });
    }
    ~ShardPool() {
        { std::unique_lock<std::mutex> lk(m_m); m_stop = true; }
        m_go.notify_all();
        for (auto& t : m_th) t.join();
    }
    void run(int n, const std::function<void(int)>& fn) {
        if (n <= 1) { fn(0); return; }
        { std::unique_lock<std::mutex> lk(m_m);
          m_fn = &fn; m_active = n - 1; ++m_epoch; m_upto = n; }
        m_go.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lk(m_m);
        m_done.wait(lk, [&] { return m_active == 0; });
    }
private:
    void loop(int idx) {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(m_m);
            m_go.wait(lk, [&] { return m_stop || (m_epoch != seen && idx < m_upto); });
            if (m_stop) return;
            seen = m_epoch;
            const auto* fn = m_fn;
            lk.unlock();
            (*fn)(idx);
            lk.lock();
            if (--m_active == 0) m_done.notify_one();
        }
    }
    std::vector<std::thread> m_th;
    std::mutex m_m;
    std::condition_variable m_go, m_done;
    const std::function<void(int)>* m_fn = nullptr;
    uint64_t m_epoch = 0;
    int m_active = 0, m_upto = 0, m_n = 1;
    bool m_stop = false;
};

struct xdna1_context {
    std::vector<std::unique_ptr<Shard>> shards;
    ShardPool pool;
    std::vector<Kernel> kernels;

    std::unordered_map<const void*, PackedWeight> wcache;

    // scratch
    std::vector<float>   f32;
    std::vector<int8_t>  q8;
    std::vector<float>   bscale;
    std::vector<int8_t>  bblock[2];   // packed B, double buffered, shared by all shards

    // Per-context device buffer capacities. A shape whose dispatch does not fit
    // these must not be offloaded: the kernel's DMA lengths come from the
    // shape, so an oversized dispatch reads past the buffer and hangs the NPU.
    size_t cap_a = 0, cap_b = 0, cap_c = 0;
    int  min_batch = 64;
    bool ok = false;
    std::mutex mtx;
};

// Kernels are synthesised from a built-in template (see xdna1-kernel.h), so
// there is no kernel directory, no build step per shape, and no mlir-aie at
// deploy time. Shapes are registered lazily as the model asks for them.
// With kernels synthesised on demand there is no shape catalogue to search:
// a shard uses a kernel for exactly its own M. It must still fit the device
// buffers -- see xdna1_context::cap_a.
bool dispatch_fits(const xdna1_context* ctx, int64_t M, int64_t K) {
    const size_t a = (size_t)M * K;                       // packed A, bytes
    const size_t b = a;                                   // B replicated per M-tile
    const size_t c = (size_t)M * TILE * sizeof(int32_t);
    return a <= ctx->cap_a && b <= ctx->cap_b && c <= ctx->cap_c;
}

// Splitting a shard's M across several dispatches was measured and always
// loses: it shrinks the B upload (which is per matmul) but multiplies the
// weight upload and the submit count, which are per dispatch. One dispatch per
// shard it is.
const Kernel* find_kernel(const xdna1_context* ctx, int64_t M, int64_t K, int cores) {
    for (const auto& k : ctx->kernels)
        if (k.M == M && k.K == K && k.cores == cores) return &k;
    return nullptr;
}

Split choose_split(const xdna1_context* ctx, int64_t M, int64_t K) {
    Split best;
    int best_total = 0;
    for (int n = (int)ctx->shards.size(); n >= 1; --n) {
        if (M % n) continue;
        const int64_t Mw = M / n;
        for (int c : { XDNA1_CORES_MAX, 1 }) {
            if (!kernel_shape_supported(Mw, K, TILE, c)) continue;
            if (!dispatch_fits(ctx, Mw, K)) continue;
            const int total = n * c;
            if (total > best_total) { best_total = total; best = { n, c }; }
        }
    }
    return best;
}

// Synthesises the kernel for a shape and registers it as a compute unit on
// every context, if it is not registered already. Called from mul_mat, so a
// model pays this once per distinct GEMM shape.
const Kernel* ensure_kernel(xdna1_context* ctx, int64_t M, int64_t K, int cores) {
    if (const Kernel* k = find_kernel(ctx, M, K, cores)) return k;
    if (!kernel_shape_supported(M, K, TILE, cores) || !dispatch_fits(ctx, M, K)) return nullptr;
    if (ctx->kernels.size() >= MAX_CUS) {
        XDNA1_LOG("cannot add %lldx%lld: already at the %zu compute-unit limit",
                  (long long)M, (long long)K, MAX_CUS);
        return nullptr;
    }

    KernelBlob blob;
    if (!synthesise_kernel(M, K, TILE, blob, cores)) return nullptr;

    Kernel k;
    k.M = (int)M; k.K = (int)K; k.N = TILE; k.cores = cores;
    k.pdi = std::move(blob.pdi);
    k.insts = std::move(blob.insts);
    k.b_elems = (size_t)M * K / cores;
    k.cu = (int)ctx->kernels.size();
    ctx->kernels.push_back(std::move(k));

    std::vector<std::pair<const uint8_t*, size_t>> pdis;
    for (auto& e : ctx->kernels) pdis.emplace_back(e.pdi.data(), e.pdi.size());
    for (auto& sh : ctx->shards) {
        if (sh->drv.load_kernels(pdis) != ctx->kernels.size()) {
            XDNA1_LOG("failed to register %zu compute units", ctx->kernels.size());
            ctx->kernels.pop_back();
            return nullptr;
        }
    }
    return &ctx->kernels.back();
}

// Largest number of shards this matmul can be split across.
int shard_count(const xdna1_context* ctx, int64_t M, int64_t K) {
    for (int n = (int)ctx->shards.size(); n > 1; --n)
        if (M % (n * TILE) == 0 && kernel_shape_supported(M / n, K, TILE)
            && dispatch_fits(ctx, M / n, K)) return n;
    return 1;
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

// Row absolute maximum, and quantise a row to INT8 with one scale.
// std::lround plus the clamp does not auto-vectorise, and this runs over tens
// of millions of elements per prefill, so it is worth doing by hand.
float row_absmax(const float* x, int64_t n) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
        acc = _mm512_max_ps(acc, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
    float mx = _mm512_reduce_max_ps(acc);
    for (; i < n; ++i) mx = std::max(mx, std::fabs(x[i]));
    return mx;
#else
    float mx = 0.0f;
    for (int64_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(x[i]));
    return mx;
#endif
}

void quantize_row(const float* x, int8_t* q, int64_t n, float inv) {
#if defined(__AVX512F__)
    const __m512 vinv = _mm512_set1_ps(inv);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512  v  = _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv);
        __m512i vi = _mm512_cvtps_epi32(v);          // round-to-nearest-even
        vi = _mm512_max_epi32(_mm512_min_epi32(vi, _mm512_set1_epi32(127)),
                              _mm512_set1_epi32(-127));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q + i), _mm512_cvtepi32_epi8(vi));
    }
    for (; i < n; ++i)
        q[i] = (int8_t)std::lround(std::max(-127.0f, std::min(127.0f, x[i] * inv)));
#else
    for (int64_t i = 0; i < n; ++i)
        q[i] = (int8_t)std::lround(std::max(-127.0f, std::min(127.0f, x[i] * inv)));
#endif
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

    const Split sp = choose_split(ctx, M, K);
    if (!sp.shards) return false;
    const int nsh = sp.shards;
    const int64_t Mw = M / nsh;                      // rows per shard
    const Kernel* kern = ensure_kernel(ctx, Mw, K, sp.cores);
    if (!kern) return false;
    if (xdna1_profile()) {
        static std::unordered_map<uint64_t,int> seen;
        const uint64_t key = ((uint64_t)M << 32) | (uint32_t)K;
        if (!seen[key]++)
            XDNA1_LOG("split %5lldx%-5lld -> %d shards x %d cores (%d tiles), Mw=%lld",
                      (long long)M, (long long)K, sp.shards, sp.cores,
                      sp.shards * sp.cores, (long long)Mw);
    }
    const int64_t Mk = Mw, chunks = 1;

    GemmShape full{ (int)M,  (int)K, TILE };         // packing layout for the weight
    GemmShape part{ (int)Mk, (int)K, TILE };         // what one dispatch covers
    if (!full.valid() || !part.valid()) return false;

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
            const float mx = row_absmax(r, K);
            const float s = mx / 127.0f;
            w.scale[m] = s;
            quantize_row(r, rows.data() + m * K, K, s > 0.0f ? 1.0f / s : 0.0f);
        }
        // Packed per shard, so a shard's slice stays contiguous whichever stream
        // order the kernel wants: one core is M-tile major, four cores deal
        // M-tiles round-robin across the column.
        w.shards = nsh; w.cores = sp.cores;
        w.a.resize(full.a_elems());
        {
            const size_t a_slice = part.a_elems();
            for (int sh = 0; sh < nsh; ++sh)
                pack_a(rows.data() + (size_t)sh * Mw * K,
                       w.a.data() + (size_t)sh * a_slice, part, sp.cores);
        }
        it = ctx->wcache.emplace(src0->data, std::move(w)).first;
    }
    const PackedWeight& w = it->second;
    if (w.shards != nsh || w.cores != sp.cores) return false;   // layout must match

    // --- activations: per-column INT8 quantise (a column of B is a row of src1)
    const int64_t n_blocks = (N + TILE - 1) / TILE;
    if (src1->type != GGML_TYPE_F32) ctx->f32.resize((size_t)N * K);
    ctx->q8.resize((size_t)N * K);
    ctx->bscale.assign(N, 0.0f);
    {
        Stopwatch sw(&g_t_aq);
        const auto* tr = ggml_get_type_traits(src1->type);
        const bool is_f32 = src1->type == GGML_TYPE_F32;
        const char* base = static_cast<const char*>(src1->data);
        for (int64_t n = 0; n < N; ++n) {
            const char* row = base + n * src1->nb[1];
            // For an f32 source, read the row in place: copying it into a
            // scratch buffer first is a full N*K memcpy for nothing.
            const float* in;
            if (is_f32) {
                in = reinterpret_cast<const float*>(row);
            } else {
                float* tmp = ctx->f32.data() + n * K;
                if (tr && tr->to_float) tr->to_float(row, tmp, K);
                else                    std::memset(tmp, 0, K * sizeof(float));
                in = tmp;
            }

            const float mx = row_absmax(in, K);
            const float s = mx / 127.0f;
            ctx->bscale[n] = s;
            quantize_row(in, ctx->q8.data() + n * K, K, s > 0.0f ? 1.0f / s : 0.0f);
        }
    }


    float* dst_f = static_cast<float*>(dst->data);
    bool ok = true;

    // Pack one B block for the given N-block into ctx->bblock[slot].
    // Packing is a gather over K-tiles writing disjoint destinations, so it
    // splits across the shard pool rather than running alone on the calling
    // thread while the other threads wait.
    auto pack_block = [&](int64_t blk, int slot) {
        Stopwatch sw(&g_t_bpk);
        const size_t kspan = (size_t)part.kt() * TILE * TILE;
        const int n_valid = (int)std::min<int64_t>(TILE, N - blk * TILE);
        auto& bb = ctx->bblock[slot];
        bb.assign(kspan, 0);
        const int n_kt = part.kt();
        ctx->pool.run(nsh, [&](int t) {
            for (int kt = t; kt < n_kt; kt += nsh) {
                int8_t* tile = bb.data() + (size_t)kt * TILE * TILE;
                const int64_t kbase = kt * TILE;
                for (int n = 0; n < n_valid; ++n) {
                    const int8_t* col = ctx->q8.data() + (size_t)(blk * TILE + n) * K + kbase;
                    for (int k = 0; k < TILE; ++k) tile[tile_off_b(k, n)] = col[k];
                }
            }
        });
    };

    // Upload B (and A on first use) for a block. Safe to run while another
    // block is on the NPU, because the two use different B buffers and
    // different driver pipeline slots.
    std::vector<uint64_t> seq(nsh, 0);
    auto upload = [&](int slot) {
        ctx->pool.run(nsh, [&](int sh) {
            Shard& S = *ctx->shards[sh];
            const size_t kspan = (size_t)part.kt() * TILE * TILE;
            {
                Stopwatch* tb = (sh == 0) ? new Stopwatch(&g_t_bup) : nullptr;
                int8_t* bdst = static_cast<int8_t*>(S.bo_b[slot]->host_ptr);
                const size_t reps = kern->b_elems / kspan;
                for (size_t r = 0; r < reps; ++r)
                    std::memcpy(bdst + r * kspan, ctx->bblock[slot].data(), kspan);
                S.bo_b[slot]->sync_to_device(kern->b_elems);
                delete tb;
            }
            const size_t a_chunk = part.a_elems();
            const size_t a_off = (size_t)sh * a_chunk;
            if (S.a_src != w.a.data() || S.a_off != a_off) {
                Stopwatch* ta = (sh == 0) ? new Stopwatch(&g_t_aup) : nullptr;
                std::memcpy(S.bo_a->host_ptr, w.a.data() + a_off, a_chunk);
                S.bo_a->sync_to_device(a_chunk);
                S.a_src = w.a.data();
                S.a_off = a_off;
                delete ta;
            }
        });
    };

    auto submit = [&](int slot) {
        ctx->pool.run(nsh, [&](int sh) {
            Shard& S = *ctx->shards[sh];
            if (!S.drv.setup_gemm_pipeline(slot, kern->insts.data(), kern->insts.size(),
                                           *S.bo_a, *S.bo_b[slot], *S.bo_c, kern->cu)) { ok = false; return; }
            if (!S.drv.submit_gemm_async(slot, *S.bo_a, *S.bo_b[slot], *S.bo_c, &seq[sh])) ok = false;
        });
    };

    // Wait for a submitted block and read its C back.
    auto wait_and_fetch = [&](int slot) {
        Stopwatch sw(&g_t_hw);
        ctx->pool.run(nsh, [&](int sh) {
            Shard& S = *ctx->shards[sh];
            if (!S.drv.wait_gemm_seq(seq[sh], 60000)) { ok = false; return; }
            S.bo_c->sync_from_device(part.c_elems() * sizeof(int32_t));
            std::memcpy(S.cstage.data(), S.bo_c->host_ptr, part.c_elems() * sizeof(int32_t));
        });
    };

    // Each shard owns a disjoint row range of dst, so scaling parallelises too.
    auto scale_out = [&](int64_t blk) {
        Stopwatch sw(&g_t_out);
        const int n_valid = (int)std::min<int64_t>(TILE, N - blk * TILE);
        const int mt_shard = (int)(Mw / TILE);
        ctx->pool.run(nsh, [&](int sh) {
            const int32_t* c = ctx->shards[sh]->cstage.data();
            const int64_t m_base = (int64_t)sh * Mw;
            for (int n = 0; n < n_valid; ++n) {
                const int64_t gn = blk * TILE + n;
                const float sb = ctx->bscale[gn];
                float* out = dst_f + gn * M + m_base;
                for (int mt = 0; mt < mt_shard; ++mt) {
                    const int32_t* tile = c + (size_t)mt * TILE * TILE;
                    const float* sa = w.scale.data() + m_base + mt * TILE;
                    float* o = out + mt * TILE;
                    for (int m = 0; m < TILE; ++m)
                        o[m] = (float)tile[tile_off_c(m, n)] * sa[m] * sb;
                }
            }
        });
    };

    // Software pipeline: stage block i+1 while block i is on the NPU.
    pack_block(0, 0);
    upload(0);
    submit(0);
    if (!ok) return false;

    for (int64_t blk = 0; blk < n_blocks; ++blk) {
        const int slot = (int)(blk & 1);
        // Stage the next block while this one is on the NPU.
        if (blk + 1 < n_blocks) { pack_block(blk + 1, slot ^ 1); upload(slot ^ 1); }
        wait_and_fetch(slot);
        if (!ok) return false;
        if (blk + 1 < n_blocks) submit(slot ^ 1);
        scale_out(blk);
        if (!ok) return false;
    }
    return true;
}

// ------------------------------------------------------------------- backend

static const char* xdna1_get_name(ggml_backend_t) { return "XDNA1"; }

static void xdna1_free(ggml_backend_t backend) {
    // The context is a process-wide singleton shared by every backend instance
    // (g_ctx), so it must outlive any one of them. Deleting it here left g_ctx
    // dangling, and because bring_up() returns early when g_ctx is non-null,
    // the next llama_context silently ran on freed memory -- which showed up as
    // a second benchmark in the same process being ~40% slower with the profile
    // counters frozen, since no work reached the device at all.
    if (xdna1_profile()) {
        XDNA1_LOG("profile wall (ms): weight-quant %.0f  act-quant %.0f  B-pack %.0f  "
                  "dispatch %.0f [B-up %.0f  A-up %.0f  hw %.0f  C-get %.0f]  output %.0f",
                  g_t_wq, g_t_aq, g_t_bpk, g_t_npu, g_t_bup, g_t_aup, g_t_hw, g_t_cget, g_t_out);
    }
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
    // A kernel need only cover a divisor of the per-shard M; the shard chunks.
    const int64_t M = a->ne[1], K = a->ne[0];
    return choose_split(ctx, M, K).shards != 0;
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

    if (const char* mb = getenv("XDNA1_MIN_BATCH")) ctx->min_batch = atoi(mb);

    // NPU1 has four columns. Commands serialise within a hardware context but
    // run in parallel across contexts, so take one context per column.
    int want = 4;
    if (const char* e = getenv("XDNA1_CONTEXTS")) want = std::max(1, atoi(e));

    // Sized for the largest dispatch the heap allows, since shapes are not
    // known until the model runs.
    // Two B buffers plus A and C must fit one 64 MB device heap.
    const size_t cap_a = 20ull << 20, cap_b = 14ull << 20, cap_c = 8ull << 20;
    ctx->cap_a = cap_a; ctx->cap_b = cap_b; ctx->cap_c = cap_c;

    for (int i = 0; i < want; ++i) {
        auto sh = std::make_unique<Shard>();
        if (!sh->drv.init("/dev/accel/accel0", 1)) break;
        sh->bo_a    = sh->drv.alloc_bo(cap_a, BoType::Dev);
        sh->bo_b[0] = sh->drv.alloc_bo(cap_b, BoType::Dev);
        sh->bo_b[1] = sh->drv.alloc_bo(cap_b, BoType::Dev);
        sh->bo_c    = sh->drv.alloc_bo(cap_c, BoType::Dev);
        if (!sh->bo_a || !sh->bo_b[0] || !sh->bo_b[1] || !sh->bo_c) break;
        sh->cstage.resize(cap_c / sizeof(int32_t));
        ctx->shards.push_back(std::move(sh));
    }
    if (ctx->shards.empty()) {
        XDNA1_LOG("could not create any hardware context");
        g_ctx = ctx;
        return false;
    }
    ctx->pool.start((int)ctx->shards.size());

    ctx->ok = true;
    XDNA1_LOG("ready: %zu hardware contexts, kernels synthesised on demand, "
              "min_batch=%d, per-context a/b/c = %zu/%zu/%zu MiB",
              ctx->shards.size(), ctx->min_batch,
              cap_a >> 20, cap_b >> 20, cap_c >> 20);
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
