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
#include <unordered_set>
#include <limits>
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
static double g_t_bup = 0, g_t_hw = 0, g_t_aup = 0, g_t_cget = 0, g_t_apf = 0;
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

// K granularity the template can express. The accumulation loop is software
// pipelined four deep, so kt must be a multiple of 4; anything else silently
// produces wrong results (kt of 5, 6, 7, 9, 10 and 11 were all measured wrong).
constexpr int64_t XDNA1_K_ALIGN = 256;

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
    int nt = 1;           // N-tiles per dispatch; block width is 64*nt
    size_t b_elems = 0;
    std::vector<uint8_t> pdi;
    std::vector<uint8_t> insts;
    int cu = 0;
    bool ready = false;   // pipeline configured for the current BOs
};

// Cheap identity for a cached weight. The cache is keyed by data pointer, and
// a pointer only identifies a tensor while that allocation lives: ggml is free
// to release a tensor and hand the same address to the next one, at which point
// the cache would serve the previous tensor's packed bytes. Model weights
// outlive the process so this never fires during inference, but
// test-backend-ops recycles buffers between cases and it fires constantly --
// 42 of 365 MUL_MAT cases passed in a batch and every one of them passed when
// run on its own. Sampling 32 words is constant time, so it is checked on every
// hit rather than trusted.
struct WeightId {
    size_t   nbytes = 0;
    int      type = -1;
    int64_t  ne0 = 0, ne1 = 0;
    uint64_t sample = 0;
    bool operator==(const WeightId& o) const {
        return nbytes == o.nbytes && type == o.type && ne0 == o.ne0 && ne1 == o.ne1
            && sample == o.sample;
    }
};

WeightId weight_id(const void* data, size_t nbytes, int type, int64_t ne0, int64_t ne1) {
    WeightId id;
    id.nbytes = nbytes;
    id.type   = type;
    id.ne0    = ne0;
    id.ne1    = ne1;
    const auto* p = static_cast<const unsigned char*>(data);
    const size_t words = id.nbytes / sizeof(uint64_t);
    uint64_t h = 1469598103934665603ull;                 // FNV-1a offset basis
    if (words) {
        const size_t step = words > 32 ? words / 32 : 1;
        for (size_t i = 0; i < words; i += step) {
            uint64_t v;
            std::memcpy(&v, p + i * sizeof(uint64_t), sizeof(v));
            h = (h ^ v) * 1099511628211ull;
        }
    }
    id.sample = h;
    return id;
}

struct PackedWeight {
    std::vector<int8_t> a;      // packed per shard, so a shard's slice is contiguous
    std::vector<float>  scale;  // per padded output row (length shards*Mw)
    int64_t Mw = 0, Kp = 0;     // padded shape this packing was produced for
    int shards = 0, cores = 0;  // layout this packing was produced for
    int nt = 1;
    WeightId id;                // what was packed, so a recycled address is caught
    uint64_t gen = 0;           // unique per packing; identifies it to a shard
};

// One hardware context. The firmware serialises commands within a context but
// partitions spatially across them, so N contexts driven from N threads run N
// GEMMs genuinely in parallel -- measured at 4.05x for four. A multi-worker
// kernel does not achieve this; it hangs (see README).
struct Shard {
    Xdna1Driver drv;
    std::unique_ptr<BufferObject> bo_c;
    // Two B buffers: block i+1 is packed and uploaded while block i runs on the
    // NPU. Uploads used to sit in the shadow of a blocking wait.
    std::unique_ptr<BufferObject> bo_b[2];
    std::unique_ptr<BufferObject> bo_a[2];
    std::vector<int32_t> cstage;   // C for the shard's whole M range
    // Which weight slice each A buffer holds, so it is not re-uploaded for
    // every N-block. Identified by generation rather than by w.a.data(): that
    // is a heap pointer, and the allocator hands the same address back after a
    // cache entry is dropped, so a repacked weight compared equal and the
    // upload was skipped -- leaving the device computing against the previous
    // weight's bytes.
    //
    // Two A buffers so the next matmul's weights can be uploaded while this
    // one is still on the device. The upload sits in each matmul's prologue,
    // where the device has nothing to do, and skipping it entirely measured
    // 391 -> 423 t/s on Gemma-2 pp512 -- an 8% ceiling that only overlapping
    // can collect. Affordable because the shim B replay cut the B buffers from
    // 12 MiB to one K column.
    uint64_t a_gen[2] = {0, 0};
    size_t   a_off[2] = {SIZE_MAX, SIZE_MAX};
    int      a_slot = 0;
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

    // The packed weight cache holds a full INT8 copy of every offloaded
    // weight -- one byte per parameter, against roughly half that for Q4_K_M.
    // Left unbounded a large model simply runs the box out of memory, so
    // admission is decided once per weight and a declined weight stays on the
    // CPU for the life of the process. XDNA1_CACHE_MB sets a hard ceiling;
    // otherwise entries are admitted while MemAvailable stays above the
    // reserve, which adapts to whatever else is running.
    // Cost-model calibration. Swept directly against llama-bench on an idle
    // machine (Ryzen 9 8945HS, 8 threads, Gemma-4-E2B Q4_K_M), rather than
    // reasoned about -- the first attempt at deriving it from the CPU's
    // effective MAC rate was wrong in both directions:
    //
    //   gate     pp128            pp512
    //   480      251.2  0.83x     353.5  1.20x
    //   550      275.4  0.91x     352.7  1.20x
    //   620      285.1  0.94x     319.7  1.08x
    //   CPU      301.8            295.0
    //
    // 550 is the best balance. Declining the marginal shapes is worth more
    // than running them -- it beats the first calibration (300) by 7% at
    // pp512 -- and short prompts, which were 0.72x when this started, are now
    // 0.91x. Raise it towards 620 if short prompts are what matters.
    double derate = 2.8;
    double cpu_mac_rate = 550e9;
    bool   force = false;               // XDNA1_FORCE: offload regardless

    size_t cache_budget = 0;              // 0 = follow MemAvailable instead
    size_t cache_reserve = 2ull << 30;
    size_t cache_used = 0;
    std::unordered_set<const void*> admitted, declined;
    // Largest batch each shape has ever been asked about. supports_op() must
    // be a stable function of the op: llama.cpp reserves the graph at n_ubatch
    // and allocates against that split, so a shape accepted at reserve time and
    // declined at run time makes the scheduler disagree with its own
    // allocation. Measured on Gemma-4 pp128 in a context reserved for 512:
    // 196.5 t/s against 299.0 when the answer is consistent -- a 34% loss with
    // no work offloaded at all. The reservation pass comes first and carries
    // the largest batch, so latching the maximum pins the answer from the
    // start.
    std::unordered_map<uint64_t, int64_t> gate_n;

    // Which weight follows which, learned as the graph runs. Looking ahead
    // inside one graph_compute call is not enough: the scheduler splits the
    // graph wherever a CPU op intervenes, and an FFN's matmuls are separated by
    // elementwise work, so a split often holds a single matmul and has no next
    // node to point at. The order is identical every prefill, so remembering it
    // gives a prefetch target from the second prefill onwards.
    std::unordered_map<const void*, const void*> succ;
    const void* last_w = nullptr;
    std::mutex admit_mtx;
};

// A field of /proc/meminfo, in bytes, or 0 if it cannot be read.
size_t meminfo(const char* want) {
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    while (f >> key) {
        if (key == want) { f >> kb; return kb * 1024; }
        f.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
}

// Decides, once per weight tensor, whether its INT8 copy may be cached.
// Both supports_op() and mul_mat() go through here, so the scheduler never
// hands us a matmul whose weight we would then refuse.
bool admit_weight(xdna1_context* ctx, const void* p, size_t bytes) {
    std::lock_guard<std::mutex> lk(ctx->admit_mtx);
    if (ctx->admitted.count(p)) return true;
    if (ctx->declined.count(p)) return false;

    // The budget has to be a number, not a live MemAvailable reading: the
    // scheduler asks supports_op() about every node while planning the graph,
    // long before a single byte is packed, so a live reading would wave the
    // whole model through and only discover the shortfall as the OOM killer.
    // Snapshot it on the first admission -- by then the model is resident, so
    // what is left is genuinely what the cache may take.
    if (!ctx->cache_budget) {
        // Two bounds, and the tighter one wins. Half of MemAvailable is the
        // obvious one but is not sufficient on its own: a memory-mapped GGUF is
        // page cache, which MemAvailable counts as free, so a 17 GiB model is
        // invisible in that number and the ceiling comes out large enough to
        // thrash it straight back out (measured: an 18.1 GiB ceiling on this
        // 46 GiB box drove a 27B model to 40 GiB RSS and constant reclaim).
        // A quarter of MemTotal keeps the cache from being the largest single
        // thing in the machine regardless of what the page cache looks like.
        const size_t avail = meminfo("MemAvailable:"), total = meminfo("MemTotal:");
        size_t lim = avail / 2;
        if (total && total / 4 < lim) lim = total / 4;
        ctx->cache_budget = lim > ctx->cache_reserve ? lim - ctx->cache_reserve : 0;
        XDNA1_LOG("weight cache ceiling %.1f GiB (min of half the %.1f GiB "
                  "MemAvailable and a quarter of %.1f GiB MemTotal, less a %.1f GiB "
                  "reserve; override with XDNA1_CACHE_MB)",
                  ctx->cache_budget / 1073741824.0, avail / 1073741824.0,
                  total / 1073741824.0, ctx->cache_reserve / 1073741824.0);
    }
    // Packing stages an f32 copy of the weight and an unpacked INT8 copy, so a
    // single entry transiently costs about six times its cached size.
    const bool ok = ctx->cache_used + bytes <= ctx->cache_budget &&
                    bytes * 6 <= ctx->cache_budget;
    if (!ok) {
        // One line, not one per weight: a large model declines hundreds.
        if (ctx->declined.empty())
            XDNA1_LOG("weight cache full at %.1f GiB -- the weights that did not "
                      "fit stay on the CPU (set XDNA1_CACHE_MB to change the ceiling)",
                      ctx->cache_used / 1073741824.0);
        ctx->declined.insert(p);
        return false;
    }
    ctx->admitted.insert(p);
    ctx->cache_used += bytes;
    return true;
}

// Kernels are synthesised from a built-in template (see xdna1-kernel.h), so
// there is no kernel directory, no build step per shape, and no mlir-aie at
// deploy time. Shapes are registered lazily as the model asks for them.
// With kernels synthesised on demand there is no shape catalogue to search:
// a shard uses a kernel for exactly its own M. It must still fit the device
// buffers -- see xdna1_context::cap_a.
bool dispatch_fits(const xdna1_context* ctx, int64_t M, int64_t K, int cores, int nt) {
    const size_t a = (size_t)M * K;                       // packed A, bytes
    // Four cores replay one K column from the shim descriptor; one core has no
    // such descriptor and needs B replicated to the length of A.
    const size_t b = cores > 1 ? (size_t)K * TILE * nt : a;
    const size_t c = (size_t)M * TILE * nt * sizeof(int32_t);
    return a <= ctx->cap_a && b <= ctx->cap_b && c <= ctx->cap_c;
}

// Splitting a shard's M across several dispatches was measured and always
// loses: it shrinks the B upload (which is per matmul) but multiplies the
// weight upload and the submit count, which are per dispatch. One dispatch per
// shard it is.
const Kernel* find_kernel(const xdna1_context* ctx, int64_t M, int64_t K, int cores, int nt) {
    for (const auto& k : ctx->kernels)
        if (k.M == M && k.K == K && k.cores == cores && k.nt == nt) return &k;
    return nullptr;
}

static inline int64_t round_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// Index of the C tile for local M-tile `mt` and N-tile `j` in the stream the
// kernel emits. The join assembles one output object per N-tile from all
// `cores` cores, so the order is (group, nt, core); with nt == 1 that collapses
// to plain M-tile order.
static inline size_t c_tile_index(int mt, int j, int nt, int cores) {
    if (cores == 1) return (size_t)mt * nt + j;
    const int g = mt / cores, i = mt % cores;
    return ((size_t)g * nt + j) * cores + i;
}

// Offset, in packed elements, of tile (mt, kt) within one shard's A slice.
// One core walks (mt, nt, kt) with nt == 1; four cores are dealt M-tiles
// round-robin out of the MemTile, which makes the order (group, kt, core).
static inline size_t a_tile_offset(int mt, int kt, int n_kt, int cores) {
    const size_t tile = (size_t)TILE * TILE;
    if (cores == 1) return ((size_t)mt * n_kt + kt) * tile;
    const int g = mt / cores, i = mt % cores;
    return (((size_t)g * n_kt + kt) * cores + i) * tile;
}

// A dispatch plan for one matmul shape. Both M and K are padded up to what the
// template can express -- K to a multiple of 256 because the accumulation loop
// is pipelined four deep, M to a multiple of 64*cores because the M-tiles are
// dealt round-robin. Padded rows and columns are zero-filled, which for an
// integer MAC contributes nothing, so the result is exact; the only cost is the
// wasted work, and predicted_rate() prices that in when choosing between plans.
struct Plan {
    int shards = 0, cores = 0;
    int nt = 1;          // N-tiles a dispatch covers; block width is 64*nt
    int64_t Mw = 0;      // padded rows per shard; shard s covers [s*Mw, (s+1)*Mw)
    int64_t Kp = 0;      // padded K
    double rate = 0.0;   // predicted useful MAC/s for the whole matmul
    int64_t bw() const { return (int64_t)TILE * nt; }   // columns per dispatch
    bool valid() const { return shards > 0; }
};

// Time model for one matmul, from the constants fitted to kernel
// microbenchmarks (85.3 us fixed overhead, 19.1 GB/s shim DMA, 242 GMAC/s per
// core tile) scaled by XDNA1_DERATE. The derate is not a fudge factor for its
// own sake: a dispatch issued from the backend measures ~2.8x the model's
// prediction, and that gap is documented and unexplained in
// docs/optimisations-tried.md. Predicting raw kernel time here would make every
// shape look like a win.
//
// Returned as a rate over *useful* MACs (M*K*N, not the padded shape) so plans
// that pad heavily are penalised exactly as much as the waste costs.
double predicted_rate(const xdna1_context* ctx, int64_t M, int64_t K, int64_t N,
                      const Plan& p) {
    const double bw = 19.1e9, mac_per_core = 242e9, overhead = 85.3e-6;
    const double cu_switch = 97e-6;             // measured, once per matmul
    const int64_t n_blocks = (N + p.bw() - 1) / p.bw();

    // A is streamed whole on every dispatch, so widening the block (nt > 1)
    // divides the A traffic by nt without changing anything else. That is the
    // whole point of the wide accumulator, and it only pays because DMA is
    // additive with compute here rather than overlapped.
    const double a_bytes = (double)p.Mw * p.Kp;
    const double b_bytes = (double)p.Kp * TILE * p.nt;   // one K column per group
    const double c_bytes = (double)p.Mw * p.bw() * sizeof(int32_t);
    const double macs_blk = (double)p.Mw * p.Kp * p.bw();

    const double per_block = overhead + (b_bytes + c_bytes) / bw
                           + macs_blk / (mac_per_core * p.cores);
    // n_blocks + 1, not n_blocks: the block loop is software pipelined, so the
    // first block's pack and upload are hidden behind nothing and the last
    // block's output scaling has no successor to overlap with. That is one
    // block's worth of un-overlapped work per matmul however long the prompt
    // is, which is why short prompts lose -- at pp128 there are only two blocks
    // to amortise it over against eight at pp512. Without this term the model's
    // dependence on batch size is too shallow to tell the two cases apart, and
    // no single threshold serves both.
    //
    // Shards run concurrently on separate hardware contexts, so the matmul
    // takes one shard's time, not the sum.
    const double t = ctx->derate * (cu_switch + a_bytes / bw + (n_blocks + 1) * per_block);
    return t > 0 ? (double)M * K * N / t : 0.0;
}

// Picks the fastest way to run one matmul, or an invalid plan if there is none.
Plan choose_plan(const xdna1_context* ctx, int64_t M, int64_t K, int64_t N) {
    Plan best;
    for (int n = (int)ctx->shards.size(); n >= 1; --n) {
        for (int c : { XDNA1_CORES_MAX, 1 }) {
            for (int nt = XDNA1_NT_MAX; nt >= 1; --nt) {
                // The wide accumulator needs kt a multiple of 12 rather than 4,
                // so it pads K harder. predicted_rate() prices that against the
                // A traffic it saves and the comparison decides.
                const int64_t Kp = round_up(K, xdna1_k_align(nt));
                const int64_t Mw = round_up((M + n - 1) / n, (int64_t)TILE * c);
                // Every shard must own at least one real row, or it would
                // dispatch a block of pure padding.
                if ((int64_t)(n - 1) * Mw >= M) continue;
                if (!kernel_shape_supported(Mw, Kp, (int64_t)TILE * nt, c, nt)) continue;
                if (!dispatch_fits(ctx, Mw, Kp, c, nt)) continue;
                Plan cand{ n, c, nt, Mw, Kp, 0.0 };
                cand.rate = predicted_rate(ctx, M, K, N, cand);
                if (cand.rate > best.rate) best = cand;
            }
        }
    }
    return best;
}

// Synthesises the kernel for a shape and registers it as a compute unit on
// every context, if it is not registered already. Called from mul_mat, so a
// model pays this once per distinct GEMM shape.
const Kernel* ensure_kernel(xdna1_context* ctx, int64_t M, int64_t K, int cores, int nt) {
    if (const Kernel* k = find_kernel(ctx, M, K, cores, nt)) return k;
    const int64_t Nk = (int64_t)TILE * nt;
    if (!kernel_shape_supported(M, K, Nk, cores, nt) ||
        !dispatch_fits(ctx, M, K, cores, nt)) return nullptr;
    if (ctx->kernels.size() >= MAX_CUS) {
        XDNA1_LOG("cannot add %lldx%lld: already at the %zu compute-unit limit",
                  (long long)M, (long long)K, MAX_CUS);
        return nullptr;
    }

    KernelBlob blob;
    if (!synthesise_kernel(M, K, Nk, blob, cores, nt)) return nullptr;

    Kernel k;
    k.M = (int)M; k.K = (int)K; k.N = (int)Nk; k.cores = cores; k.nt = nt;
    k.pdi = std::move(blob.pdi);
    k.insts = std::move(blob.insts);
    // Four cores replay one K column from the shim descriptor, so the host
    // uploads a single column whatever M is; one core needs it per M-tile.
    k.b_elems = cores > 1 ? (size_t)K * TILE * nt : (size_t)M * K;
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

static bool xdna1_gemm(xdna1_context* ctx, const struct GemmJob& job,
                       const void* next_wdata = nullptr);

// One GEMM, described so that MUL_MAT and the per-expert GEMMs of MUL_MAT_ID
// share the entire dispatch pipeline. The two differ only in where a column of
// B comes from and where its results go, so those are the only parts that are
// indirected; everything else -- planning, packing, double buffering, the
// shard fan-out -- is common. Plain function pointers rather than std::function
// because col() and out() are called once per column per block.
struct GemmJob {
    const ggml_tensor* wsrc = nullptr;   // weight tensor, for type and row stride
    const void*        wdata = nullptr;  // first weight row (expert slice for _ID)
    const ggml_tensor* bsrc = nullptr;   // activation tensor, for type and strides
    ggml_tensor*       dst = nullptr;
    int64_t M = 0, K = 0, N = 0;
    int64_t plan_N = 0;                  // batch size the plan is chosen for
    const int32_t* rows = nullptr;       // MUL_MAT_ID: (slot, token) pairs, 2 per column
    // Cache-budget accounting. MUL_MAT_ID charges the whole expert set against
    // src0 once, rather than each expert slice separately -- supports_op()
    // admits it as a set, and charging again per expert would double-count.
    const void* admit_key = nullptr;
    size_t admit_bytes = 0;
    const void* (*col)(const GemmJob&, int64_t) = nullptr;
    float*      (*out)(const GemmJob&, int64_t) = nullptr;
};

static const void* job_col_dense(const GemmJob& j, int64_t n) {
    return static_cast<const char*>(j.bsrc->data) + n * j.bsrc->nb[1];
}
static float* job_out_dense(const GemmJob& j, int64_t n) {
    return static_cast<float*>(j.dst->data) + n * j.M;
}
// MUL_MAT_ID: column n of this expert's batch is slot rows[2n] of token
// rows[2n+1]. b has one row per slot only when it is not broadcast, hence the
// modulo; the CPU path does the same.
static const void* job_col_id(const GemmJob& j, int64_t n) {
    const int64_t slot = j.rows[2 * n], tok = j.rows[2 * n + 1];
    return static_cast<const char*>(j.bsrc->data)
         + (slot % j.bsrc->ne[1]) * j.bsrc->nb[1] + tok * j.bsrc->nb[2];
}
static float* job_out_id(const GemmJob& j, int64_t n) {
    const int64_t slot = j.rows[2 * n], tok = j.rows[2 * n + 1];
    return reinterpret_cast<float*>(static_cast<char*>(j.dst->data)
         + slot * j.dst->nb[1] + tok * j.dst->nb[2]);
}

static bool xdna1_gemm(xdna1_context* ctx, const GemmJob& job,
                       const void* next_wdata) {
    const ggml_tensor* src0 = job.wsrc;
    const ggml_tensor* src1 = job.bsrc;
    const int64_t K = job.K, M = job.M, N = job.N;
    if (N <= 0) return true;

    // A weight is packed for exactly one plan, so the plan has to be a property
    // of the weight and not of this call. Recomputing it per call would break
    // as soon as the same weight is used at two batch sizes -- `llama-bench -p
    // 128,512`, or MUL_MAT_ID where the routing gives every expert a different
    // column count -- because the second call would find a packing it could not
    // use. So: the first call decides, and every later call adopts what is
    // cached, even if a different plan would now look marginally better.
    const WeightId wid = weight_id(job.wdata, (size_t)M * src0->nb[1],
                                   (int)src0->type, K, M);
    auto it = ctx->wcache.find(job.wdata);
    if (it != ctx->wcache.end() && !(it->second.id == wid)) {
        ctx->wcache.erase(it);            // address reused by a different tensor
        it = ctx->wcache.end();
    }
    Plan pl;
    if (it != ctx->wcache.end()) {
        const PackedWeight& c = it->second;
        pl = Plan{ c.shards, c.cores, c.nt, c.Mw, c.Kp, 0.0 };
        pl.rate = predicted_rate(ctx, M, K, N, pl);   // for the profile line only
    } else {
        pl = choose_plan(ctx, M, K, job.plan_N);
        if (!pl.valid()) return false;
    }
    if (ctx->last_w && ctx->last_w != job.wdata) ctx->succ[ctx->last_w] = job.wdata;
    ctx->last_w = job.wdata;
    if (!next_wdata) {
        auto sit = ctx->succ.find(job.wdata);
        if (sit != ctx->succ.end()) next_wdata = sit->second;
    }

    const int nsh = pl.shards;
    const int64_t Mw = pl.Mw, Kp = pl.Kp;
    const Kernel* kern = ensure_kernel(ctx, Mw, Kp, pl.cores, pl.nt);
    if (!kern) return false;
    if (xdna1_profile()) {
        static std::unordered_map<uint64_t,int> seen;
        const uint64_t key = ((uint64_t)M << 32) | (uint32_t)K;
        if (!seen[key]++)
            XDNA1_LOG("plan %6lldx%-6lld N=%-5lld -> %d shards x %d cores (%2d tiles), "
                      "Mw=%lld Kp=%lld nt=%d, %.0f GMAC/s predicted",
                      (long long)M, (long long)K, (long long)N, pl.shards, pl.cores,
                      pl.shards * pl.cores, (long long)Mw, (long long)Kp, pl.nt,
                      pl.rate / 1e9);
    }

    const int64_t BW = pl.bw();                      // columns one dispatch covers
    GemmShape part{ (int)Mw, (int)Kp, (int)BW };     // what one dispatch covers
    if (!part.valid()) return false;
    const int n_kt = part.kt(), n_nt = part.nt();
    // A carries no nt factor: each A tile is acquired once and reused across
    // all nt output tiles.
    const size_t a_slice = a_stream_elems(part, pl.cores);

    // --- weights: dequantise, per-row INT8 quantise, pack. Cached by pointer.
    if (it == ctx->wcache.end()) {
        if (!admit_weight(ctx, job.admit_key ? job.admit_key : job.wdata,
                      job.admit_bytes ? job.admit_bytes : (size_t)nsh * Mw * Kp))
            return false;
        Stopwatch sw(&g_t_wq);
        PackedWeight w;
        static uint64_t next_gen = 1;
        w.Mw = Mw; w.Kp = Kp; w.shards = nsh; w.cores = pl.cores; w.nt = pl.nt; w.id = wid;
        w.gen = next_gen++;
        w.scale.assign((size_t)nsh * Mw, 0.0f);
        w.a.assign((size_t)nsh * a_slice, 0);

        // One pass per 64-row tile: dequantise, quantise and pack the block
        // while it is still in cache, instead of materialising an M*K f32 copy
        // and an M*K int8 copy of the whole weight first. For Qwen3.8's
        // 17408x5120 that staging was 356 MB and 85 MB; it is now 64*Kp of
        // each, per thread, and the tiles fan out across the shard pool.
        const int64_t n_mt = (int64_t)nsh * Mw / TILE;
        const int nthreads = (int)ctx->shards.size();
        const auto* tr = ggml_get_type_traits(src0->type);
        const char* wbase = static_cast<const char*>(job.wdata);
        const bool w_f32 = src0->type == GGML_TYPE_F32;
        std::vector<std::vector<float>>  fbuf(nthreads);
        std::vector<std::vector<int8_t>> qbuf(nthreads);
        ctx->pool.run(nthreads, [&](int t) {
            auto& f = fbuf[t]; auto& q = qbuf[t];
            f.resize((size_t)TILE * Kp); q.resize((size_t)TILE * Kp);
            for (int64_t g = t; g < n_mt; g += nthreads) {
                const int sh  = (int)(g / (Mw / TILE));
                const int mt  = (int)(g % (Mw / TILE));
                for (int m = 0; m < TILE; ++m) {
                    const int64_t gm = g * TILE + m;   // logical weight row
                    float* fr = f.data() + (size_t)m * Kp;
                    int8_t* qr = q.data() + (size_t)m * Kp;
                    if (gm >= M) {                     // pad row: contributes nothing
                        std::memset(qr, 0, Kp);
                        w.scale[gm] = 0.0f;
                        continue;
                    }
                    const char* row = wbase + gm * src0->nb[1];
                    if (w_f32)                    std::memcpy(fr, row, K * sizeof(float));
                    else if (tr && tr->to_float)  tr->to_float(row, fr, K);
                    else                          std::memset(fr, 0, K * sizeof(float));
                    const float mx = row_absmax(fr, K);
                    const float sc = mx / 127.0f;
                    w.scale[gm] = sc;
                    quantize_row(fr, qr, K, sc > 0.0f ? 1.0f / sc : 0.0f);
                    if (Kp > K) std::memset(qr + K, 0, Kp - K);   // pad columns
                }
                int8_t* dst_sh = w.a.data() + (size_t)sh * a_slice;
                for (int kt = 0; kt < n_kt; ++kt) {
                    int8_t* tile = dst_sh + a_tile_offset(mt, kt, n_kt, pl.cores);
                    for (int m = 0; m < TILE; ++m) {
                        const int8_t* src = q.data() + (size_t)m * Kp + (size_t)kt * TILE;
                        for (int k = 0; k < TILE; ++k) tile[tile_off_a(m, k)] = src[k];
                    }
                }
            }
        });
        it = ctx->wcache.emplace(job.wdata, std::move(w)).first;
    }
    const PackedWeight& w = it->second;
    GGML_ASSERT(w.shards == nsh && w.cores == pl.cores && w.nt == pl.nt
                && w.Mw == Mw && w.Kp == Kp);

    // --- activations: per-column INT8 quantise (a column of B is a row of src1)
    const int64_t n_blocks = (N + BW - 1) / BW;
    if (src1->type != GGML_TYPE_F32) ctx->f32.resize((size_t)N * K);
    ctx->q8.resize((size_t)N * Kp);
    ctx->bscale.assign(N, 0.0f);
    {
        Stopwatch sw(&g_t_aq);
        const auto* tr = ggml_get_type_traits(src1->type);
        const bool is_f32 = src1->type == GGML_TYPE_F32;
        // Columns are independent, and this runs before the block loop where
        // there is no device work to hide it -- so it is pure added latency on
        // every matmul, which is exactly what hurts short prompts.
        const int nq = (int)ctx->shards.size();
        ctx->pool.run(nq, [&](int t) {
        for (int64_t n = t; n < N; n += nq) {
            const char* row = static_cast<const char*>(job.col(job, n));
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
            int8_t* q = ctx->q8.data() + n * Kp;
            quantize_row(in, q, K, s > 0.0f ? 1.0f / s : 0.0f);
            if (Kp > K) std::memset(q + K, 0, Kp - K);   // pad columns
        }
        });
    }


    bool ok = true;

    // Pack one B block for the given N-block into ctx->bblock[slot].
    // Packing is a gather over K-tiles writing disjoint destinations, so it
    // splits across the shard pool rather than running alone on the calling
    // thread while the other threads wait.
    auto pack_block = [&](int64_t blk, int slot) {
        Stopwatch sw(&g_t_bpk);
        const size_t kspan = (size_t)n_kt * n_nt * TILE * TILE;
        const int n_valid = (int)std::min<int64_t>(BW, N - blk * BW);
        auto& bb = ctx->bblock[slot];
        bb.assign(kspan, 0);
        // The destination layout groups elements into 8x8 (k, n) sub-blocks, so
        // writing it column by column scatters every byte: the offset jumps 512
        // bytes every eight k. Walking sub-blocks instead makes each one eight
        // 8-byte loads and one contiguous 64-byte store -- the same transpose,
        // but sequential on both ends. This was the slowest host phase at
        // 0.6 GB/s for a pure permutation.
        const int8_t* q8 = ctx->q8.data();
        ctx->pool.run(nsh, [&](int t) {
            for (int kt = t; kt < n_kt; kt += nsh)
              for (int j = 0; j < n_nt; ++j) {
                // The core acquires A once per K step and then walks its nt
                // output tiles, so B has to arrive (kt, nt).
                int8_t* tile = bb.data() + ((size_t)kt * n_nt + j) * TILE * TILE;
                const int64_t kbase = kt * TILE;
                const int64_t nbase = blk * BW + (int64_t)j * TILE;
                const int jvalid = (int)std::min<int64_t>(TILE, std::max<int64_t>(0, n_valid - (int64_t)j * TILE));
                for (int nb = 0; nb < TILE / MMUL_T; ++nb) {
                    uint64_t row[MMUL_T];
                    for (int nn = 0; nn < MMUL_T; ++nn) {
                        const int n = nb * MMUL_T + nn;
                        row[nn] = 0;
                        if (n < jvalid)
                            std::memcpy(&row[nn],
                                        q8 + (size_t)(nbase + n) * Kp + kbase,
                                        sizeof(uint64_t));
                    }
                    for (int kb = 0; kb < TILE / MMUL_S; ++kb) {
                        int8_t* o = tile + ((size_t)kb * (TILE / MMUL_T) + nb) * (MMUL_S * MMUL_T);
                        for (int kk = 0; kk < MMUL_S; ++kk) {
                            uint64_t w = 0;
                            for (int nn = 0; nn < MMUL_T; ++nn)
                                w |= ((row[nn] >> (8 * kk)) & 0xFFull) << (8 * nn);
                            std::memcpy(o + kk * MMUL_T, &w, sizeof(w));
                        }
                        // Advance the eight source rows by one 8-byte group.
                        if (kb + 1 < TILE / MMUL_S)
                            for (int nn = 0; nn < MMUL_T; ++nn) {
                                const int n = nb * MMUL_T + nn;
                                row[nn] = 0;
                                if (n < jvalid)
                                    std::memcpy(&row[nn],
                                                q8 + (size_t)(nbase + n) * Kp
                                                   + kbase + (kb + 1) * MMUL_S,
                                                sizeof(uint64_t));
                            }
                    }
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
            const size_t kspan = (size_t)n_kt * n_nt * TILE * TILE;
            {
                Stopwatch* tb = (sh == 0) ? new Stopwatch(&g_t_bup) : nullptr;
                int8_t* bdst = static_cast<int8_t*>(S.bo_b[slot]->host_ptr);
                const size_t reps = kern->b_elems / kspan;
                for (size_t r = 0; r < reps; ++r)
                    std::memcpy(bdst + r * kspan, ctx->bblock[slot].data(), kspan);
                S.bo_b[slot]->sync_to_device(kern->b_elems);
                delete tb;
            }
            const size_t a_chunk = a_slice;
            const size_t a_off = (size_t)sh * a_chunk;
            int use = -1;
            for (int k = 0; k < 2; ++k)
                if (S.a_gen[k] == w.gen && S.a_off[k] == a_off) use = k;
            if (use < 0) {          // prefetch missed, or this is the first use
                use = S.a_slot ^ 1;
                Stopwatch* ta = (sh == 0) ? new Stopwatch(&g_t_aup) : nullptr;
                std::memcpy(S.bo_a[use]->host_ptr, w.a.data() + a_off, a_chunk);
                S.bo_a[use]->sync_to_device(a_chunk);
                S.a_gen[use] = w.gen;
                S.a_off[use] = a_off;
                delete ta;
            }
            S.a_slot = use;
        });
    };

    auto submit = [&](int slot) {
        ctx->pool.run(nsh, [&](int sh) {
            Shard& S = *ctx->shards[sh];
            if (!S.drv.setup_gemm_pipeline(slot, kern->insts.data(), kern->insts.size(),
                                           *S.bo_a[S.a_slot], *S.bo_b[slot], *S.bo_c, kern->cu)) { ok = false; return; }
            if (!S.drv.submit_gemm_async(slot, *S.bo_a[S.a_slot], *S.bo_b[slot], *S.bo_c, &seq[sh])) ok = false;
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
        const int n_valid = (int)std::min<int64_t>(BW, N - blk * BW);
        ctx->pool.run(nsh, [&](int sh) {
            const int32_t* c = ctx->shards[sh]->cstage.data();
            const int64_t m_base = (int64_t)sh * Mw;
            // The last shard's tail is padding, and dst has no room for it.
            const int64_t rows = std::min<int64_t>(Mw, M - m_base);
            if (rows <= 0) return;
            for (int n = 0; n < n_valid; ++n) {
                const int j = n / TILE, nn = n % TILE;   // which N-tile, and where in it
                const int64_t gn = blk * BW + n;
                const float sb = ctx->bscale[gn];
                float* out = job.out(job, gn) + m_base;
                for (int64_t mt = 0; mt * TILE < rows; ++mt) {
                    const int32_t* tile = c + c_tile_index((int)mt, j, n_nt, pl.cores)
                                              * (size_t)TILE * TILE;
                    const float* sa = w.scale.data() + m_base + mt * TILE;
                    float* o = out + mt * TILE;
                    const int lim = (int)std::min<int64_t>(TILE, rows - mt * TILE);
                    for (int m = 0; m < lim; ++m)
                        o[m] = (float)tile[tile_off_c(m, nn)] * sa[m] * sb;
                }
            }
        });
    };

    // Fill the other A buffer with the next matmul's weights while this one is
    // on the device. Best effort: it needs the weight already packed, which is
    // true from the second prefill onwards, and the same shard count, so the
    // slice offsets line up. A miss just means the normal upload happens.
    auto prefetch_next = [&]() {
        if (!next_wdata) return;
        auto nit = ctx->wcache.find(next_wdata);
        if (nit == ctx->wcache.end()) return;
        const PackedWeight& nw = nit->second;
        // Fan the prefetch out over the *next* matmul's shard count, not this
        // one's. Gemma-2 alternates a 4-shard shape with a 3-shard one, and
        // requiring them to match rejected every other transition -- the
        // prefetch was covering 30 ms of a 174 ms upload.
        if (nw.a.empty()) return;
        const int nsh2 = nw.shards;
        if (nsh2 <= 0 || nsh2 > (int)ctx->shards.size()) return;
        const size_t nslice = nw.a.size() / (size_t)nsh2;
        if (nslice > ctx->cap_a) return;
        Stopwatch sw(&g_t_apf);
        ctx->pool.run(nsh2, [&](int sh) {
            Shard& S = *ctx->shards[sh];
            const int dst = S.a_slot ^ 1;
            const size_t off = (size_t)sh * nslice;
            if (S.a_gen[dst] == nw.gen && S.a_off[dst] == off) return;
            std::memcpy(S.bo_a[dst]->host_ptr, nw.a.data() + off, nslice);
            S.bo_a[dst]->sync_to_device(nslice);
            S.a_gen[dst] = nw.gen;
            S.a_off[dst] = off;
        });
    };

    // Software pipeline: stage block i+1 while block i is on the NPU.
    pack_block(0, 0);
    upload(0);
    submit(0);
    if (!ok) return false;
    prefetch_next();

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

static bool xdna1_mul_mat(xdna1_context* ctx, const ggml_tensor* src0,
                          const ggml_tensor* src1, ggml_tensor* dst,
                          const void* next_wdata) {
    GemmJob j;
    j.wsrc = src0; j.wdata = src0->data; j.bsrc = src1; j.dst = dst;
    j.K = src0->ne[0]; j.M = src0->ne[1]; j.N = src1->ne[1]; j.plan_N = j.N;
    j.col = job_col_dense; j.out = job_out_dense;
    return xdna1_gemm(ctx, j, next_wdata);
}

// MUL_MAT_ID: src0 is one weight matrix per expert, src2 routes each token to
// n_expert_used of them. Grouping the routed columns by expert turns it into
// one ordinary GEMM per expert -- the same shape every time, so each expert's
// weight is packed once and cached like any other.
static bool xdna1_mul_mat_id(xdna1_context* ctx, ggml_tensor* dst) {
    const ggml_tensor* src0 = dst->src[0];
    const ggml_tensor* src1 = dst->src[1];
    const ggml_tensor* ids  = dst->src[2];

    const int64_t n_expert = src0->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // Bucket (slot, token) by expert. Two int32s per entry, so the buckets can
    // be handed to job_col_id/job_out_id as a flat array.
    std::vector<std::vector<int32_t>> bucket((size_t)n_expert);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const char* row = static_cast<const char*>(ids->data) + t * ids->nb[1];
        for (int64_t s = 0; s < n_used; ++s) {
            int32_t e;
            std::memcpy(&e, row + s * ids->nb[0], sizeof(e));
            if (e < 0 || e >= n_expert) return false;
            bucket[e].push_back((int32_t)s);
            bucket[e].push_back((int32_t)t);
        }
    }

    // Plan every expert for the same batch size -- the mean assignment count --
    // so all of them share one packed layout and one compute unit.
    const int64_t plan_N = std::max<int64_t>(1, n_used * n_tokens / n_expert);

    for (int64_t e = 0; e < n_expert; ++e) {
        if (bucket[e].empty()) continue;
        GemmJob j;
        j.wsrc = src0;
        j.wdata = static_cast<const char*>(src0->data) + e * src0->nb[2];
        j.bsrc = src1; j.dst = dst;
        j.K = src0->ne[0]; j.M = src0->ne[1];
        j.N = (int64_t)bucket[e].size() / 2;
        j.plan_N = plan_N;
        j.rows = bucket[e].data();
        j.admit_key = src0->data;
        j.admit_bytes = (size_t)n_expert * src0->ne[0] * src0->ne[1];
        j.col = job_col_id; j.out = job_out_id;
        // The next expert with work is the natural prefetch target.
        const void* nxt = nullptr;
        for (int64_t e2 = e + 1; e2 < n_expert; ++e2)
            if (!bucket[e2].empty()) {
                nxt = static_cast<const char*>(src0->data) + e2 * src0->nb[2];
                break;
            }
        if (!xdna1_gemm(ctx, j, nxt)) return false;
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
                  "dispatch %.0f [B-up %.0f  A-up %.0f  A-pre %.0f  hw %.0f  C-get %.0f]  output %.0f",
                  g_t_wq, g_t_aq, g_t_bpk, g_t_npu, g_t_bup, g_t_aup, g_t_apf, g_t_hw, g_t_cget, g_t_out);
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
        switch (node->op) {
            case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW:
            case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
                continue;      // no work; the data is already where it belongs
            default: break;
        }
        if (node->op == GGML_OP_MUL_MAT_ID) {
            if (!xdna1_mul_mat_id(ctx, node)) {
                XDNA1_LOG("mul_mat_id failed for %lldx%lld x %lld experts",
                          (long long)node->src[0]->ne[1], (long long)node->src[0]->ne[0],
                          (long long)node->src[0]->ne[2]);
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT) {
            // supports_op() only ever accepts MUL_MAT, so reaching here means
            // the scheduler and this switch disagree. Fail loudly rather than
            // leave the destination holding stale data.
            XDNA1_LOG("unsupported op %s reached graph_compute", ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }
        // The next plain matmul's weight, so its A upload can be overlapped
        // with this one's dispatches instead of stalling the device.
        const void* next_wdata = nullptr;
        for (int j = i + 1; j < cgraph->n_nodes; ++j)
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT) {
                next_wdata = cgraph->nodes[j]->src[0]->data;
                break;
            }
        if (!xdna1_mul_mat(ctx, node->src[0], node->src[1], node, next_wdata)) {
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
    if (!op) return false;
    // Leaves and pure view ops carry no work. Every upstream backend answers
    // true for these, and test-backend-ops asks about every tensor in the
    // context rather than just the op under test -- answering false made it
    // report each case as unsupported and run nothing at all.
    switch (op->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW:
        case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            break;
        default:
            return false;
    }
    const ggml_tensor* a = op->src[0];
    const ggml_tensor* b = op->src[1];
    if (!a || !b) return false;
    if (op->type != GGML_TYPE_F32) return false;

    auto* ctx = static_cast<xdna1_context*>(dev->context);
    if (!ctx || !ctx->ok) return false;

    int64_t M = a->ne[1], K = a->ne[0], N;
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor* ids = op->src[2];
        if (!ids || ids->type != GGML_TYPE_I32) return false;
        if (a->ne[3] != 1 || b->ne[3] != 1) return false;
        if (!ggml_is_contiguous(b)) return false;
        // Every expert is planned for the mean number of routed columns, and
        // that is the batch size the gate has to judge -- not the token count.
        N = std::max<int64_t>(1, ids->ne[0] * ids->ne[1] / a->ne[2]);
        // min_batch is deliberately *not* applied per expert here. Routing
        // divides the batch by n_expert/n_expert_used, so gpt-oss-20b at 256
        // tokens leaves each expert ~32 columns and every MoE layer would be
        // excluded before the rate gate ever saw it. The gate is the principled
        // check -- it already knows a 32-column GEMM is poor value -- so the
        // floor applies to the routed columns in total.
        if (ids->ne[0] * ids->ne[1] < ctx->min_batch) return false;
    } else {
        if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) return false;
        if (!ggml_is_contiguous(b)) return false;
        N = b->ne[1];
    }
    if (op->op != GGML_OP_MUL_MAT_ID && N < ctx->min_batch) return false;  // decode stays on the CPU

    {   // Judge every call at the largest batch this shape has been seen with.
        std::lock_guard<std::mutex> lk(ctx->admit_mtx);
        int64_t& seen = ctx->gate_n[((uint64_t)M << 32) | (uint32_t)K];
        if (N > seen) seen = N;
        N = seen;
    }

    // M and K no longer have to be multiples of 64: choose_plan() pads both.
    const Plan pl = choose_plan(ctx, M, K, N);
    if (!pl.valid()) return false;

    // Offloading a shape the device runs slower than the CPU is a regression,
    // not a fallback, and nothing downstream will catch it -- llama-bench
    // reports throughput, never which backend won. SmolLM2-135M was 0.83x for
    // exactly this reason: one small shape was eligible and cost more in round
    // trips than it saved. Compare predicted rates and decline the losers.
    if (!ctx->force && pl.rate < ctx->cpu_mac_rate) {
        if (xdna1_profile()) {
            static std::unordered_map<uint64_t,int> seen;
            const uint64_t key = ((uint64_t)M << 32) | (uint32_t)K;
            if (!seen[key]++)
                XDNA1_LOG("declining %6lldx%-6lld N=%-5lld: %.0f GMAC/s predicted, "
                          "below the %.0f GMAC/s CPU reference",
                          (long long)M, (long long)K, (long long)N,
                          pl.rate / 1e9, ctx->cpu_mac_rate / 1e9);
        }
        return false;
    }
    const size_t per_expert = (size_t)pl.shards * pl.Mw * pl.Kp;
    if (op->op == GGML_OP_MUL_MAT_ID) {
        // The cache will end up holding every expert, so admit or decline them
        // as a set -- taking half of a MoE layer is the worst of both.
        return admit_weight(ctx, a->data, per_expert * (size_t)a->ne[2]);
    }
    return admit_weight(ctx, a->data, per_expert);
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
    if (const char* cb = getenv("XDNA1_CACHE_MB")) ctx->cache_budget = (size_t)atoll(cb) << 20;
    if (const char* d  = getenv("XDNA1_DERATE"))    ctx->derate = atof(d);
    if (const char* cg = getenv("XDNA1_CPU_GMACS")) ctx->cpu_mac_rate = atof(cg) * 1e9;
    if (getenv("XDNA1_FORCE"))                      ctx->force = true;
    if (const char* cr = getenv("XDNA1_CACHE_RESERVE_MB")) ctx->cache_reserve = (size_t)atoll(cr) << 20;

    // NPU1 has four columns. Commands serialise within a hardware context but
    // run in parallel across contexts, so take one context per column.
    int want = 4;
    if (const char* e = getenv("XDNA1_CONTEXTS")) want = std::max(1, atoi(e));

    // Sized for the largest dispatch the heap allows, since shapes are not
    // known until the model runs.
    // Two B buffers plus A and C must fit one 64 MB device heap.
    // Two A buffers plus two B plus C, and the total has to stay where it was
    // before A was doubled: 2*22 + 2*3 + 4 = 54 MiB of the 64 MB heap. The
    // remainder is not slack -- registering a compute unit allocates its
    // instruction and command buffers from the same heap, and at 62 MiB
    // CONFIG_HWCTX started failing with "failed to register 10 compute units",
    // which surfaces as matmuls falling back rather than as an allocation
    // error. B needs only one K column now, so 3 MiB covers K up to 49152.
    const size_t cap_a = 22ull << 20, cap_b = 3ull << 20, cap_c = 4ull << 20;
    ctx->cap_a = cap_a; ctx->cap_b = cap_b; ctx->cap_c = cap_c;

    for (int i = 0; i < want; ++i) {
        auto sh = std::make_unique<Shard>();
        if (!sh->drv.init("/dev/accel/accel0", 1)) break;
        sh->bo_a[0] = sh->drv.alloc_bo(cap_a, BoType::Dev);
        sh->bo_a[1] = sh->drv.alloc_bo(cap_a, BoType::Dev);
        sh->bo_b[0] = sh->drv.alloc_bo(cap_b, BoType::Dev);
        sh->bo_b[1] = sh->drv.alloc_bo(cap_b, BoType::Dev);
        sh->bo_c    = sh->drv.alloc_bo(cap_c, BoType::Dev);
        if (!sh->bo_a[0] || !sh->bo_a[1] || !sh->bo_b[0] || !sh->bo_b[1] || !sh->bo_c) break;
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
              "min_batch=%d, per-context a/b/c = 2x%zu/2x%zu/%zu MiB",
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
