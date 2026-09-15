// Correctness + throughput harness for the AIE2 INT8 GEMM kernel.
//
//   test-gemm <kernel-dir> <M> <K> <N> [iters]
//
// Computes C = A*B on the NPU and on the CPU and compares every element.
// A kernel that has not passed this at K > 64 must not be trusted: the
// predecessor kernels declared K=576 but had no K-accumulation loop in the
// core, so they silently reduced over only the first 64 elements.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <random>
#include <vector>

#include "xdna1-driver.h"
#include "xdna1-tiling.h"
#include "xdna1-kernel.h"

using namespace ggml_xdna1;

static std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    size_t n = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <kernel-dir|-> <M> <K> <N> [iters] [cols] [cores]\n"
                        "  '-' synthesises the kernel from the built-in template\n"
                        "  cores: 1 (default) or 4 core tiles per column\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    GemmShape s{ atoi(argv[2]), atoi(argv[3]), atoi(argv[4]) };
    const int iters = argc > 5 ? atoi(argv[5]) : 100;
    const int cols  = argc > 6 ? atoi(argv[6]) : 1;
    const int cores = argc > 7 ? atoi(argv[7]) : 1;
    if (!s.valid()) { fprintf(stderr, "M, K and N must be positive multiples of %d\n", XDNA1_TILE); return 2; }

    std::vector<int8_t>  A((size_t)s.M * s.K), B((size_t)s.K * s.N);
    std::vector<int32_t> ref((size_t)s.M * s.N), got((size_t)s.M * s.N);
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> d(-8, 8);
    for (auto& x : A) x = (int8_t)d(rng);
    for (auto& x : B) x = (int8_t)d(rng);

    for (int m = 0; m < s.M; ++m)
        for (int n = 0; n < s.N; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < s.K; ++k) acc += (int32_t)A[(size_t)m * s.K + k] * (int32_t)B[(size_t)k * s.N + n];
            ref[(size_t)m * s.N + n] = acc;
        }

    Xdna1Driver drv;
    if (!drv.init("/dev/accel/accel0", cols)) return 1;
    std::vector<uint8_t> pdi, ins;
    if (dir == "-") {
        KernelBlob blob;
        // nt follows from N: the wide-accumulator kernel covers 64*nt columns
        // per dispatch.
        if (!synthesise_kernel(s.M, s.K, s.N, blob, cores, s.nt())) {
            fprintf(stderr, "shape not supported by the template "
                            "(K must be a multiple of 256)\n");
            return 2;
        }
        pdi = std::move(blob.pdi);
        ins = std::move(blob.insts);
    } else {
        pdi = slurp(dir + "/main.pdi");
        ins = slurp(dir + "/insts.bin");
    }
    if (!drv.load_pdi(pdi.data(), pdi.size())) return 1;

    auto bo_a = drv.alloc_bo(a_stream_elems(s, cores), BoType::Dev);
    // b_elems.txt records the B stream length: kernels that stage B in the
    // MemTile need only one copy of the K column, not one per M-tile.
    size_t b_len = b_stream_elems(s, cores);
    if (dir != "-") { std::ifstream f(dir + "/b_elems.txt"); if (f) { size_t v; if (f >> v) b_len = v; } }
    auto bo_b = drv.alloc_bo(b_len, BoType::Dev);
    auto bo_c = drv.alloc_bo(s.c_elems() * sizeof(int32_t), BoType::Dev);
    if (!bo_a || !bo_b || !bo_c) { fprintf(stderr, "BO allocation failed\n"); return 1; }

    pack_a(A.data(), (int8_t*)bo_a->host_ptr, s, cores);
    {
        std::vector<int8_t> full(s.b_elems());
        pack_b(B.data(), full.data(), s, cores);
        std::memcpy(bo_b->host_ptr, full.data(), b_len);
    }
    memset(bo_c->host_ptr, 0, s.c_elems() * sizeof(int32_t));
    bo_a->sync_to_device(); bo_b->sync_to_device(); bo_c->sync_to_device();

    if (!drv.setup_gemm_pipeline(0, ins.data(), ins.size(), *bo_a, *bo_b, *bo_c)) return 1;
    uint64_t seq = 0;
    if (!drv.submit_gemm_async(0, *bo_a, *bo_b, *bo_c, &seq)) return 1;
    if (!drv.wait_gemm_seq(seq, 60000)) return 1;
    if (!drv.command_completed(0)) { fprintf(stderr, "NPU command aborted -- results are not valid\n"); return 1; }
    bo_c->sync_from_device();
    unpack_c((const int32_t*)bo_c->host_ptr, got.data(), s, cores);

    long bad = 0;
    for (size_t i = 0; i < ref.size(); ++i)
        if (ref[i] != got[i]) {
            if (bad < 4) printf("  mismatch at [%zu,%zu]: npu=%d cpu=%d\n",
                                i / s.N, i % s.N, got[i], ref[i]);
            ++bad;
        }
    printf("%s  M=%d K=%d N=%d  cols=%d  %ld/%zu mismatches\n",
           bad ? "FAIL" : "PASS", s.M, s.K, s.N, cols, bad, ref.size());
    // XDNA1_TIME_ANYWAY lets a kernel be timed before its host-side layout
    // exists -- useful for deciding whether a dataflow change is worth the
    // packing work it would need. The buffers are sized from the shape and the
    // kernel transfers no more than that, so the dispatch is safe; only the
    // contents are meaningless.
    if (bad && !getenv("XDNA1_TIME_ANYWAY")) return 1;

    // XDNA1_CHECK_TAIL: C read the way the backend reads it -- fence, SYNC_BO,
    // read -- must not miss words still in flight. C is sentinel-filled before
    // each dispatch and inspected at the read point, then again once complete.
    if (getenv("XDNA1_CHECK_TAIL")) {
        constexpr uint32_t sentinel = 0x7f7f7f7fu;
        const size_t words = s.c_elems();
        auto missing = [&] {
            size_t n = 0;
            for (size_t w = 0; w < words; ++w) n += ((const uint32_t*)bo_c->host_ptr)[w] == sentinel;
            return n;
        };
        long late = 0, bad_after = 0;
        size_t worst = 0;
        double worst_us = 0;
        for (int i = 0; i < iters; ++i) {
            std::fill_n((uint32_t*)bo_c->host_ptr, words, sentinel);
            bo_c->sync_to_device();
            if (!drv.submit_gemm_async(0, *bo_a, *bo_b, *bo_c, &seq) || !drv.wait_gemm_seq(seq, 60000)) return 1;
            bo_c->sync_from_device();
            const auto t_read = std::chrono::steady_clock::now();
            size_t n = missing();
            if (n) {
                ++late;
                worst = std::max(worst, n);
                double us = 0;
                while (n && us < 500e3) {
                    n = missing();
                    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_read).count();
                }
                worst_us = std::max(worst_us, us);
            }
            unpack_c((const int32_t*)bo_c->host_ptr, got.data(), s, cores);
            for (size_t k = 0; k < ref.size(); ++k) bad_after += ref[k] != got[k];
        }
        printf("      tail check: %ld/%d dispatches had C words missing at the read point "
               "(worst %zu words, complete within %.0f us); %ld mismatches once complete\n",
               late, iters, worst, worst_us, bad_after);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!drv.submit_gemm_async(0, *bo_a, *bo_b, *bo_c, &seq)) return 1;
        if (!drv.wait_gemm_seq(seq, 60000)) return 1;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const double us   = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    const double macs = (double)s.M * s.K * s.N;
    const double bytes = (double)(a_stream_elems(s, cores) + b_len + s.c_elems() * 4);
    printf("      %.1f us/dispatch | %.2f MMAC | %.1f GMAC/s | %.2f GB/s DMA\n",
           us, macs / 1e6, macs / us / 1e3, bytes / us / 1e3);
    return 0;
}
