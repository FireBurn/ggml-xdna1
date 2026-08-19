#include "xdna1-kernel.h"
#include "xdna1-template.h"

#include <cstring>

namespace ggml_xdna1 {

namespace {
constexpr int TILE = 64;

// Offsets established by diffing compiled kernels across shapes: PDIs for
// different shapes are byte-identical apart from these two immediates, and
// instruction streams apart from the three transfer lengths.
constexpr size_t PDI_KT_OFF = 1480;
constexpr size_t PDI_MT_OFF = 1592;
constexpr size_t INS_A_OFF  = 33;
constexpr size_t INS_B_OFF  = 153;
constexpr size_t INS_C_OFF  = 273;

// The template's accumulation loop is pipelined four deep, so the iteration
// count must be a multiple of 4. Anything else silently computes the wrong
// answer, and an oversized transfer hangs the device, so this is enforced
// rather than trusted.
constexpr int64_t KT_MULTIPLE = 4;
constexpr int64_t MAX_MT = 2048;   // 32*(mt-1) must fit a uint16
} // namespace

bool kernel_shape_supported(int64_t M, int64_t K, int64_t N) {
    if (M <= 0 || K <= 0 || N != TILE) return false;
    if (M % TILE || K % TILE) return false;
    const int64_t mt = M / TILE, kt = K / TILE;
    if (kt < KT_MULTIPLE || kt % KT_MULTIPLE || mt > MAX_MT) return false;
    // Transfer lengths are uint16 counts of KiB.
    const uint64_t a_kib = (uint64_t)M * K >> 10;
    const uint64_t c_kib = (uint64_t)M * N * sizeof(int32_t) >> 10;
    return a_kib && a_kib <= 0xFFFF && c_kib && c_kib <= 0xFFFF;
}

bool synthesise_kernel(int64_t M, int64_t K, int64_t N, KernelBlob& out) {
    if (!kernel_shape_supported(M, K, N)) return false;

    out.pdi.assign(XDNA1_TEMPLATE_PDI, XDNA1_TEMPLATE_PDI + XDNA1_TEMPLATE_PDI_LEN);
    out.insts.assign(XDNA1_TEMPLATE_INSTS, XDNA1_TEMPLATE_INSTS + XDNA1_TEMPLATE_INSTS_LEN);

    out.pdi[PDI_KT_OFF] = (uint8_t)(K / TILE - 1);
    const uint16_t mt_imm = (uint16_t)(32 * (M / TILE - 1));
    std::memcpy(&out.pdi[PDI_MT_OFF], &mt_imm, sizeof(mt_imm));

    const uint16_t a_kib = (uint16_t)((uint64_t)M * K >> 10);
    const uint16_t c_kib = (uint16_t)((uint64_t)M * N * sizeof(int32_t) >> 10);
    std::memcpy(&out.insts[INS_A_OFF], &a_kib, sizeof(a_kib));
    std::memcpy(&out.insts[INS_B_OFF], &a_kib, sizeof(a_kib));
    std::memcpy(&out.insts[INS_C_OFF], &c_kib, sizeof(c_kib));
    return true;
}

} // namespace ggml_xdna1
