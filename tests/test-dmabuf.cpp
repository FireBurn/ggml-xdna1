// Zero-copy probe: can the NPU compute straight out of, and into, 780M memory?
//
//   test-dmabuf [--vram] [--invalidate] [--variant N] [render-node] [M K N] [iters]
//
// Allocates the GEMM A and C operands as BOs on the iGPU, exports them as
// dma-bufs and imports them into amdxdna. A is written through amdgpu's own
// CPU mapping and C is read back through it, so a PASS means the NPU read and
// wrote the GPU's pages -- not a copy. The same dispatch on heap BOs is timed
// alongside for comparison.
//
// --vram prefers the 780M's VRAM carve-out instead of GTT, to see whether the
// import migrates the BO (amdgpu pins non-P2P attachments into GTT).
//
// --invalidate ends the full run by invalidating the imported A mapping -- an
// mprotect round trip, then munmap and mmap -- and dispatching after each.
//
// A dispatch that stalls leaves the streaming kernel out of step, and later
// dispatches on that hardware context then "complete" without writing C. So
// --variant runs exactly one buffer combination as the context's first
// dispatch; run each in its own process to attribute a failure:
//   0 heap A, heap C   1 shmem A, shmem C   2 iGPU A, heap C
//   3 heap A, iGPU C   4 iGPU A, iGPU C

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <immintrin.h>
#include <fcntl.h>
#include <libgen.h>
#include <limits.h>
#include <sys/mman.h>
#include <unistd.h>

#include <amdgpu.h>
#include <amdgpu_drm.h>

#include "xdna1-driver.h"
#include "xdna1-tiling.h"
#include "xdna1-kernel.h"

using namespace ggml_xdna1;

static constexpr int CORES = 4;
static constexpr uint32_t SENTINEL = 0x7f7f7f7f;

struct GpuBo {
    amdgpu_bo_handle bo = nullptr;
    void* cpu = nullptr;
    int dmabuf = -1;
    size_t size = 0;
};

static size_t page_align(size_t n) { return (n + 4095) & ~size_t(4095); }

// Pages the CPU wrote must be flushed before the NPU runs. Without it roughly
// half of all dispatches stall part-way through C while the fence and ERT state
// still report success (sentinel-filled C, no flush: 8/15 failed; SYNC_BO or a
// userspace clflush: 0/15 each). SYNC_BO is only a clflush for heap BOs, and an
// imported BO refuses it, so this flushes through the mapping directly.
// PROBE_NO_FLUSH skips it, to reproduce the stall.
static void cpu_flush(void* view, size_t len) {
    static const bool skip = getenv("PROBE_NO_FLUSH") != nullptr;
    if (skip || !len) return;
    const char* p = (const char*)view;
    _mm_mfence();
    for (size_t off = 0; off < len; off += 64) _mm_clflush(p + off);
    _mm_clflush(p + len - 1);
    _mm_mfence();
}

static bool gpu_alloc(amdgpu_device_handle dev, size_t size, bool vram, GpuBo& out) {
    amdgpu_bo_alloc_request req = {};
    req.alloc_size = page_align(size);
    req.phys_alignment = 4096;
    req.preferred_heap = vram ? AMDGPU_GEM_DOMAIN_VRAM : AMDGPU_GEM_DOMAIN_GTT;
    req.flags = vram ? AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED : 0;
    if (amdgpu_bo_alloc(dev, &req, &out.bo)) { fprintf(stderr, "amdgpu_bo_alloc failed\n"); return false; }
    out.size = req.alloc_size;
    if (amdgpu_bo_cpu_map(out.bo, &out.cpu)) { fprintf(stderr, "amdgpu_bo_cpu_map failed\n"); return false; }
    uint32_t fd = 0;
    if (amdgpu_bo_export(out.bo, amdgpu_bo_handle_type_dma_buf_fd, &fd)) {
        fprintf(stderr, "amdgpu_bo_export failed\n");
        return false;
    }
    out.dmabuf = (int)fd;
    return true;
}

static void gpu_free(GpuBo& b) {
    if (b.dmabuf >= 0) ::close(b.dmabuf);
    if (b.cpu) amdgpu_bo_cpu_unmap(b.bo);
    if (b.bo) amdgpu_bo_free(b.bo);
    b = GpuBo{};
}

// mem_info_{vram,gtt}_used for the card behind a render node, in bytes.
static long long mem_used(const std::string& node, const char* what) {
    char real[PATH_MAX];
    if (!realpath(node.c_str(), real)) return -1;
    std::string p = std::string("/sys/class/drm/") + basename(real) + "/device/mem_info_" + what + "_used";
    std::ifstream f(p);
    long long v = -1;
    f >> v;
    return v;
}

static void reference(const std::vector<int8_t>& A, const std::vector<int8_t>& B, const GemmShape& s,
                      std::vector<int32_t>& ref) {
    for (int m = 0; m < s.M; ++m)
        for (int n = 0; n < s.N; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < s.K; ++k) acc += (int32_t)A[(size_t)m * s.K + k] * (int32_t)B[(size_t)k * s.N + n];
            ref[(size_t)m * s.N + n] = acc;
        }
}

static size_t count_sentinel(const void* view, size_t words) {
    size_t n = 0;
    for (size_t i = 0; i < words; ++i) n += ((const uint32_t*)view)[i] == SENTINEL;
    return n;
}

// Worst observed delay between the fence and the last C word landing.
static double g_worst_late_us = 0;
static int g_late_dispatches = 0, g_dispatches = 0;

// Fills C with the sentinel, runs one dispatch and reads C back through c_view.
// Returns the number of C words still holding the sentinel.
//
// The fence and the ERT state can be signalled before the tail of C has landed:
// intermittently, hundreds of words are still in flight and arrive within
// milliseconds. SYNC_BO does not account for it (it takes ~10 us on a 1 MB heap
// BO), and an imported BO refuses SYNC_BO anyway, so completeness is checked
// here against the sentinel rather than trusted from the fence.
static size_t dispatch_checked(Xdna1Driver& drv, const KernelBlob& blob, int slot, const BufferObject& a,
                               const BufferObject& b, const BufferObject& c, void* c_view, size_t c_len,
                               bool& ok) {
    std::fill_n((uint32_t*)c_view, c_len / 4, SENTINEL);
    cpu_flush(c_view, c_len);
    uint64_t seq = 0;
    ok = drv.setup_gemm_pipeline(slot, blob.insts.data(), blob.insts.size(), a, b, c) &&
         drv.submit_gemm_async(slot, a, b, c, &seq) && drv.wait_gemm_seq(seq, 60000) &&
         drv.command_completed(slot);
    const auto fence = std::chrono::steady_clock::now();
    size_t untouched = count_sentinel(c_view, c_len / 4);
    ++g_dispatches;
    if (untouched) {
        // Poll until the tail lands, or give up after 500 ms and call it a stall.
        const size_t at_fence = untouched;
        double late_us = 0;
        while (untouched) {
            late_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - fence).count();
            if (late_us > 500e3) break;
            untouched = count_sentinel(c_view, c_len / 4);
        }
        printf("      %zu C words in flight at the fence; %s %.0f us after it\n", at_fence,
               untouched ? "still missing" : "all landed", late_us);
        if (!untouched) {
            g_worst_late_us = std::max(g_worst_late_us, late_us);
            ++g_late_dispatches;
        }
    }
    return untouched;
}

int main(int argc, char** argv) {
    bool vram = false, invalidate = false;
    int only = -1;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--vram")) vram = true;
        else if (!strcmp(argv[i], "--invalidate")) invalidate = true;
        else if (!strcmp(argv[i], "--variant") && i + 1 < argc) only = atoi(argv[++i]);
        else pos.push_back(argv[i]);
    }
    const std::string node = pos.size() > 0 ? pos[0] : "/dev/dri/by-path/pci-0000:c8:00.0-render";
    GemmShape s{ 4096, 1536, 64 };
    if (pos.size() >= 4) s = GemmShape{ atoi(pos[1].c_str()), atoi(pos[2].c_str()), atoi(pos[3].c_str()) };
    const int iters = pos.size() >= 5 ? atoi(pos[4].c_str()) : 50;
    if (!kernel_shape_supported(s.M, s.K, s.N, CORES, s.nt())) {
        fprintf(stderr, "shape not supported (K a multiple of 256, M of %d)\n", 64 * CORES);
        return 2;
    }

    const size_t a_len = a_stream_elems(s, CORES);
    const size_t b_len = b_stream_elems(s, CORES);
    const size_t c_len = s.c_elems() * sizeof(int32_t);

    // CPU reference.
    std::vector<int8_t>  A((size_t)s.M * s.K), B((size_t)s.K * s.N);
    std::vector<int32_t> ref((size_t)s.M * s.N), got((size_t)s.M * s.N);
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> d(-8, 8);
    for (auto& x : A) x = (int8_t)d(rng);
    for (auto& x : B) x = (int8_t)d(rng);
    reference(A, B, s, ref);
    const std::vector<int32_t> ref0 = ref;
    std::vector<int8_t> b_full(s.b_elems());
    pack_b(B.data(), b_full.data(), s, CORES);

    // --- NPU and heap BOs --------------------------------------------------------
    Xdna1Driver drv;
    if (!drv.init("/dev/accel/accel0", 1)) return 1;
    KernelBlob blob;
    if (!synthesise_kernel(s.M, s.K, s.N, blob, CORES, s.nt())) { fprintf(stderr, "synthesise failed\n"); return 1; }
    if (!drv.load_pdi(blob.pdi.data(), blob.pdi.size())) return 1;

    auto bo_b = drv.alloc_bo(b_len, BoType::Dev);
    auto heap_a = drv.alloc_bo(a_len, BoType::Dev);
    auto heap_c = drv.alloc_bo(c_len, BoType::Dev);
    if (!bo_b || !heap_a || !heap_c) return 1;
    std::memcpy(bo_b->host_ptr, b_full.data(), b_len);
    bo_b->sync_to_device();
    pack_a(A.data(), (int8_t*)heap_a->host_ptr, s, CORES);
    heap_a->sync_to_device();

    long bad = 0;
    if (only < 0) {
        bool ok = false;
        const size_t untouched = dispatch_checked(drv, blob, 0, *heap_a, *bo_b, *heap_c, heap_c->host_ptr, c_len, ok);
        unpack_c((const int32_t*)heap_c->host_ptr, got.data(), s, CORES);
        bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) bad += ref[i] != got[i];
        printf("%s  heap BOs      M=%d K=%d N=%d  A %.2f MB  C %.2f MB  %ld mismatches\n",
               ok && !bad && !untouched ? "PASS" : "FAIL", s.M, s.K, s.N, a_len / 1e6, c_len / 1e6, bad);
        if (!ok || bad || untouched) return 1;

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) heap_c->sync_from_device();
        printf("      SYNC_BO on heap C (%.2f MB): %.0f us\n", c_len / 1e6,
               std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10);
    }

    // --- iGPU BOs, imported ------------------------------------------------------
    int gfd = open(node.c_str(), O_RDWR | O_CLOEXEC);
    if (gfd < 0) { perror(node.c_str()); return 1; }
    uint32_t maj = 0, min = 0;
    amdgpu_device_handle dev = nullptr;
    if (amdgpu_device_initialize(gfd, &maj, &min, &dev)) { fprintf(stderr, "amdgpu_device_initialize failed\n"); return 1; }

    const long long vram0 = mem_used(node, "vram"), gtt0 = mem_used(node, "gtt");
    GpuBo ga, gc;
    if (!gpu_alloc(dev, a_len, vram, ga) || !gpu_alloc(dev, c_len, vram, gc)) return 1;
    // Written through amdgpu's mapping: the producer's view, standing in for a
    // GPU write until a Vulkan pass does it.
    pack_a(A.data(), (int8_t*)ga.cpu, s, CORES);
    cpu_flush(ga.cpu, a_len);
    const long long vram1 = mem_used(node, "vram"), gtt1 = mem_used(node, "gtt");

    auto imp_a = drv.import_dmabuf(ga.dmabuf, ga.size);
    auto imp_c = drv.import_dmabuf(gc.dmabuf, gc.size);
    if (!imp_a || !imp_c) return 1;
    const long long vram2 = mem_used(node, "vram"), gtt2 = mem_used(node, "gtt");

    printf("      import: A xdna_addr 0x%llx, mapped at %p (%s); amdgpu map %p\n",
           (unsigned long long)imp_a->xdna_addr, imp_a->host_ptr,
           imp_a->xdna_addr == (uint64_t)(uintptr_t)imp_a->host_ptr ? "equal: PASID addressing" : "differ",
           ga.cpu);
    printf("      %s BOs: vram_used %+.1f MB, gtt_used %+.1f MB on alloc; %+.1f MB, %+.1f MB on import\n",
           vram ? "VRAM-preferred" : "GTT", (vram1 - vram0) / 1e6, (gtt1 - gtt0) / 1e6,
           (vram2 - vram1) / 1e6, (gtt2 - gtt1) / 1e6);
    if (memcmp(imp_a->host_ptr, ga.cpu, a_len) != 0) { fprintf(stderr, "FAIL  mappings disagree on A\n"); return 1; }

    // Plain SHARE BOs separate "any BO outside the heap" from "a foreign BO".
    auto shm_a = drv.alloc_bo(page_align(a_len), BoType::Share);
    auto shm_c = drv.alloc_bo(page_align(c_len), BoType::Share);
    if (!shm_a || !shm_c) return 1;
    pack_a(A.data(), (int8_t*)shm_a->host_ptr, s, CORES);
    cpu_flush(shm_a->host_ptr, a_len);

    struct Variant { const char* name; const BufferObject* a; const BufferObject* c; void* c_view; };
    const Variant variants[] = {
        { "heap A,  heap C ", heap_a.get(), heap_c.get(), heap_c->host_ptr },
        { "shmem A, shmem C", shm_a.get(), shm_c.get(), shm_c->host_ptr },
        { "iGPU A,  heap C ", imp_a.get(), heap_c.get(), heap_c->host_ptr },
        { "heap A,  iGPU C ", heap_a.get(), imp_c.get(), gc.cpu },
        { "iGPU A,  iGPU C ", imp_a.get(), imp_c.get(), gc.cpu },
    };
    // On a fresh context use pipeline slot 0, as test-gemm does; otherwise the
    // heap baseline holds slot 0 and the variants run on slot 1.
    const int slot = only >= 0 ? 0 : 1;
    for (int vi = 0; vi < (int)(sizeof(variants) / sizeof(variants[0])); ++vi) {
        if (only >= 0 && vi != only) continue;
        const Variant& v = variants[vi];
        bool ok = false;
        const size_t untouched = dispatch_checked(drv, blob, slot, *v.a, *bo_b, *v.c, v.c_view, c_len, ok);
        unpack_c((const int32_t*)v.c_view, got.data(), s, CORES);
        bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) bad += ref[i] != got[i];
        printf("%s  %s  %s, %ld mismatches, %zu C words untouched\n",
               ok && !bad && !untouched ? "PASS" : "FAIL", v.name, ok ? "completed" : "command failed",
               bad, untouched);
        // The timeline fence and ERT state both report success when the stream
        // stalls, so an untouched C is the only reliable signal.
        if (!ok || bad || untouched) return 1;
    }
    if (only >= 0) return 0;

    // --- rewrite A, dispatch again ----------------------------------------------
    // A second dispatch on new data must produce the new result. Mismatched
    // words are split into untouched (a stall) and equal to the previous result
    // (the NPU read stale A), and the heap path runs the same check so an
    // import-specific failure can be told from a general one.
    struct Rewrite { const char* name; const BufferObject* a; void* a_view; const BufferObject* c; void* c_view; int slot; };
    const Rewrite rewrites[] = {
        { "heap BOs", heap_a.get(), heap_a->host_ptr, heap_c.get(), heap_c->host_ptr, 0 },
        { "iGPU BOs", imp_a.get(), ga.cpu, imp_c.get(), gc.cpu, 1 },
    };
    long rewrite_failures = 0;
    for (const auto& r : rewrites) {
        for (auto& x : A) x = (int8_t)d(rng);
        reference(A, B, s, ref);
        pack_a(A.data(), (int8_t*)r.a_view, s, CORES);
        if (r.a->type == BoType::Dev) const_cast<BufferObject*>(r.a)->sync_to_device();
        else cpu_flush(r.a_view, a_len);

        bool ok = false;
        const size_t untouched = dispatch_checked(drv, blob, r.slot, *r.a, *bo_b, *r.c, r.c_view, c_len, ok);
        unpack_c((const int32_t*)r.c_view, got.data(), s, CORES);
        long stale = 0;
        bad = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            if (ref[i] != got[i]) { ++bad; stale += got[i] == ref0[i]; }
        printf("%s  %s      A rewritten, new result: %ld mismatches (%ld equal the old result), "
               "%zu C words untouched\n",
               ok && !bad && !untouched ? "PASS" : "FAIL", r.name, bad, stale, untouched);
        rewrite_failures += !ok || bad || untouched;
    }
    if (rewrite_failures) return 1;

    // --- timing ------------------------------------------------------------------
    // Interleaved so drift hits both equally.
    auto time_dispatch = [&](int idx, const BufferObject& a, const BufferObject& c) {
        uint64_t seq = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            if (!drv.submit_gemm_async(idx, a, *bo_b, c, &seq) || !drv.wait_gemm_seq(seq, 60000)) return -1.0;
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    double heap_us = 0, imp_us = 0;
    for (int r = 0; r < 3; ++r) {
        heap_us += time_dispatch(0, *heap_a, *heap_c) / 3;
        imp_us  += time_dispatch(1, *imp_a, *imp_c) / 3;
    }
    printf("      dispatch: heap %.1f us, imported %.1f us (%+.1f%%), %d x 3 each\n",
           heap_us, imp_us, (imp_us / heap_us - 1) * 100, iters);
    printf("      C tail after the fence: %d of %d checked dispatches late, worst %.0f us\n",
           g_late_dispatches, g_dispatches, g_worst_late_us);

    // --- point 7: invalidating the imported mapping ------------------------------
    // amdxdna registers an mmu interval notifier on every mapping of a SHARE BO.
    // An invalidation marks it invalid, and the next submit repopulates it with
    // hmm_range_fault(), which refuses VM_PFNMAP|VM_IO -- what amdgpu's mmap is.
    // An munmap instead marks the mapping unmapped, which the repopulation skips.
    long invalidate_failures = 0;
    if (invalidate) {
        auto dispatch_fresh = [&](const char* what, const BufferObject& a, void* a_view, int slot) {
            for (auto& x : A) x = (int8_t)d(rng);
            reference(A, B, s, ref);
            pack_a(A.data(), (int8_t*)a_view, s, CORES);
            if (a.type == BoType::Dev) const_cast<BufferObject&>(a).sync_to_device();
            else cpu_flush(a_view, a_len);
            const BufferObject& c = slot == 0 ? *heap_c : *imp_c;
            void* c_view = slot == 0 ? heap_c->host_ptr : gc.cpu;
            bool ok = false;
            const size_t untouched = dispatch_checked(drv, blob, slot, a, *bo_b, c, c_view, c_len, ok);
            unpack_c((const int32_t*)c_view, got.data(), s, CORES);
            long mism = 0;
            for (size_t i = 0; i < ref.size(); ++i) mism += ref[i] != got[i];
            const bool pass = ok && !mism && !untouched;
            printf("%s  %s: %s, %ld mismatches, %zu C words untouched\n", pass ? "PASS" : "FAIL", what,
                   ok ? "completed" : "submit failed", mism, untouched);
            return pass;
        };
        errno = 0;
        const int r1 = mprotect(imp_a->host_ptr, imp_a->size, PROT_READ);
        const int r2 = mprotect(imp_a->host_ptr, imp_a->size, PROT_READ | PROT_WRITE);
        printf("      mprotect RW -> R -> RW on the imported A mapping: %d, %d (%s)\n", r1, r2,
               r1 || r2 ? strerror(errno) : "ok");
        invalidate_failures += !dispatch_fresh("iGPU A after mprotect      ", *imp_a, ga.cpu, 1);
        invalidate_failures += !dispatch_fresh("heap A on the same context  ", *heap_a, heap_a->host_ptr, 0);
        if (!drv.remap(*imp_a)) return 1;
        printf("      imported A remapped at %p (xdna_addr 0x%llx)\n", imp_a->host_ptr,
               (unsigned long long)imp_a->xdna_addr);
        invalidate_failures += !dispatch_fresh("iGPU A after munmap + mmap  ", *imp_a, ga.cpu, 1);
    }

    imp_a.reset(); imp_c.reset();
    gpu_free(ga); gpu_free(gc);
    amdgpu_device_deinitialize(dev);
    ::close(gfd);
    return invalidate_failures ? 1 : 0;
}
