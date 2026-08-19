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

// The four-core PDI is the one-core design replicated per core, so its two
// immediates repeat at this stride.
constexpr size_t PDI4_CORE_STRIDE = 2672;
} // namespace

bool kernel_shape_supported(int64_t M, int64_t K, int64_t N, int cores) {
    if (M <= 0 || K <= 0 || N != TILE) return false;
    if (cores != 1 && cores != XDNA1_CORES_MAX) return false;
    if (M % (TILE * cores) || K % TILE) return false;
    const int64_t mt = M / TILE / cores, kt = K / TILE;
    if (kt < KT_MULTIPLE || kt % KT_MULTIPLE || mt > MAX_MT) return false;
    // Transfer lengths are uint16 counts of KiB.
    const uint64_t a_kib = (uint64_t)M * K >> 10;
    const uint64_t c_kib = (uint64_t)M * N * sizeof(int32_t) >> 10;
    return a_kib && a_kib <= 0xFFFF && c_kib && c_kib <= 0xFFFF;
}

bool synthesise_kernel(int64_t M, int64_t K, int64_t N, KernelBlob& out, int cores) {
    if (!kernel_shape_supported(M, K, N, cores)) return false;
    out.cores = cores;

    const bool multi = cores > 1;
    const unsigned char* tpdi = multi ? XDNA1_TEMPLATE4_PDI   : XDNA1_TEMPLATE_PDI;
    const size_t         tpl  = multi ? XDNA1_TEMPLATE4_PDI_LEN : XDNA1_TEMPLATE_PDI_LEN;
    const unsigned char* tins = multi ? XDNA1_TEMPLATE4_INSTS : XDNA1_TEMPLATE_INSTS;
    const size_t         til  = multi ? XDNA1_TEMPLATE4_INSTS_LEN : XDNA1_TEMPLATE_INSTS_LEN;

    out.pdi.assign(tpdi, tpdi + tpl);
    out.insts.assign(tins, tins + til);

    // Each core runs M/(64*cores) output tiles and accumulates over K/64.
    const uint8_t  kt_imm = (uint8_t)(K / TILE - 1);
    const uint16_t mt_imm = (uint16_t)(32 * (M / TILE / cores - 1));
    for (int i = 0; i < cores; ++i) {
        const size_t base = (size_t)i * PDI4_CORE_STRIDE;
        out.pdi[PDI_KT_OFF + base] = kt_imm;
        std::memcpy(&out.pdi[PDI_MT_OFF + base], &mt_imm, sizeof(mt_imm));
    }

    // A carries every M-tile; B is fetched once per core group rather than
    // once per M-tile, so it is `cores` times smaller than A.
    const uint16_t a_kib = (uint16_t)((uint64_t)M * K >> 10);
    const uint16_t b_kib = (uint16_t)((uint64_t)M * K / cores >> 10);
    const uint16_t c_kib = (uint16_t)((uint64_t)M * N * sizeof(int32_t) >> 10);
    std::memcpy(&out.insts[INS_A_OFF], &a_kib, sizeof(a_kib));
    std::memcpy(&out.insts[INS_B_OFF], multi ? &b_kib : &a_kib, sizeof(a_kib));
    std::memcpy(&out.insts[INS_C_OFF], &c_kib, sizeof(c_kib));
    return true;
}

} // namespace ggml_xdna1
