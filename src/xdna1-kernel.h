#pragma once
// Synthesising GEMM kernels without mlir-aie.
//
// gen_gemm.py bakes the two loop bounds into the core as compile-time
// constants, which is the only reason a kernel is per-shape. Both land in the
// compiled artifacts as plain immediates at fixed offsets, so a kernel for any
// shape is one template blob with three integers patched:
//
//   PDI  uint8  @1480  = K/64 - 1              (accumulation depth)
//   PDI  uint16 @1592  = 32 * (M/64 - 1)       (output tile count)
//   inst uint16 @33    = M*K / 1024            (A transfer, KiB)
//   inst uint16 @153   = M*K / 1024            (B transfer -- replicated, same)
//   inst uint16 @273   = M*N*4 / 1024          (C transfer, KiB)
//
// Verified against a CPU reference for M/64 in [1, 128] (including odd values)
// and K/64 in [4, 256]. K/64 must be a multiple of 4 -- i.e. K a multiple of
// 256 -- because the template's accumulation loop is software-pipelined four
// deep; kt of 5, 6, 7, 9, 10 and 11 all produce wrong results while 4, 8, 24,
// 32, 64, 144, 192 and 256 are correct.

#include <cstdint>
#include <cstddef>
#include <vector>

namespace ggml_xdna1 {

struct KernelBlob {
    std::vector<uint8_t> pdi;
    std::vector<uint8_t> insts;
    int cores = 1;        // core tiles in the column this kernel drives
};

// Core tiles per column a kernel may use. Four cores fed through the MemTile
// measured 352 GMAC/s against 156 for one (1536x1536x64), and fetch each B
// tile once for all four rather than once each.
static const int XDNA1_CORES_MAX = 4;

// Shapes the template can be patched to. K must be a positive multiple of 256;
// M any multiple of 64.
bool kernel_shape_supported(int64_t M, int64_t K, int64_t N, int cores = 1);

// Returns false if the shape is unsupported. `cores` must be 1 or
// XDNA1_CORES_MAX; the four-core form additionally needs M a multiple of
// 64*cores, since the M-tiles are dealt round-robin across the cores.
bool synthesise_kernel(int64_t M, int64_t K, int64_t N, KernelBlob& out, int cores = 1);

} // namespace ggml_xdna1
