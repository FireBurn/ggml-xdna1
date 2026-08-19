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
// Four-core only: the B descriptor's outer dimension repeats one K column once
// per group with a zero stride, so the shim re-reads it instead of the host
// sending it groups times. Byte, not uint16 -- groups is bounded by MAX_MT.
constexpr size_t INS_B_REPEAT_OFF = 250;

// The template's accumulation loop is pipelined four deep, so the iteration
// count must be a multiple of 4. Anything else silently computes the wrong
// answer, and an oversized transfer hangs the device, so this is enforced
// rather than trusted.
constexpr int64_t KT_MULTIPLE = 4;
constexpr int64_t MAX_MT = 2048;   // 32*(mt-1) must fit a uint16

// The four-core PDI is the one-core design replicated per core, so its two
// immediates repeat at this stride.
constexpr size_t PDI4_CORE_STRIDE = 2672;

// The wide-accumulator (nt=2) PDI is a different program: both immediates are
// uint16, they sit elsewhere, and the K bound is encoded as 32*(kt-3) rather
// than kt-1. Established the same way, by diffing builds across shapes.
constexpr size_t PDI4N2_KT_OFF      = 1652;
constexpr size_t PDI4N2_MT_OFF      = 1744;
constexpr size_t PDI4N2_CORE_STRIDE = 2832;
constexpr int64_t KT_MULTIPLE_N2    = 12;
} // namespace

bool kernel_shape_supported(int64_t M, int64_t K, int64_t N, int cores, int nt) {
    if (M <= 0 || K <= 0 || nt < 1 || nt > XDNA1_NT_MAX) return false;
    if (N != (int64_t)TILE * nt) return false;
    if (cores != 1 && cores != XDNA1_CORES_MAX) return false;
    if (nt > 1 && cores == 1) return false;          // no single-core nt=2 template
    if (M % (TILE * cores) || K % TILE) return false;
    const int64_t mt = M / TILE / cores, kt = K / TILE;
    const int64_t kmul = (nt > 1) ? KT_MULTIPLE_N2 : KT_MULTIPLE;
    if (kt < kmul || kt % kmul || mt > MAX_MT) return false;
    // Transfer lengths are uint16 counts of KiB.
    const uint64_t a_kib = (uint64_t)M * K >> 10;
    const uint64_t c_kib = (uint64_t)M * N * sizeof(int32_t) >> 10;
    if (!a_kib || a_kib > 0xFFFF || !c_kib || c_kib > 0xFFFF) return false;
    // The B replay count is one byte wide.
    if (cores > 1 && mt - 1 > 0xFF) return false;
    return true;
}

bool synthesise_kernel(int64_t M, int64_t K, int64_t N, KernelBlob& out, int cores, int nt) {
    if (!kernel_shape_supported(M, K, N, cores, nt)) return false;
    out.cores = cores;
    out.nt = nt;

    const bool multi = cores > 1;
    const bool wide  = nt > 1;
    const unsigned char* tpdi = wide ? XDNA1_TEMPLATE4N2_PDI
                                     : (multi ? XDNA1_TEMPLATE4_PDI : XDNA1_TEMPLATE_PDI);
    const size_t tpl = wide ? XDNA1_TEMPLATE4N2_PDI_LEN
                            : (multi ? XDNA1_TEMPLATE4_PDI_LEN : XDNA1_TEMPLATE_PDI_LEN);
    const unsigned char* tins = wide ? XDNA1_TEMPLATE4N2_INSTS
                                     : (multi ? XDNA1_TEMPLATE4_INSTS : XDNA1_TEMPLATE_INSTS);
    const size_t til = wide ? XDNA1_TEMPLATE4N2_INSTS_LEN
                            : (multi ? XDNA1_TEMPLATE4_INSTS_LEN : XDNA1_TEMPLATE_INSTS_LEN);

    out.pdi.assign(tpdi, tpdi + tpl);
    out.insts.assign(tins, tins + til);

    // Each core runs M/(64*cores) groups and accumulates over K/64.
    const int64_t groups = M / TILE / cores, kt = K / TILE;
    if (wide) {
        const uint16_t kt_imm = (uint16_t)(32 * (kt - 3));
        const uint16_t mt_imm = (uint16_t)(32 * (groups - 1));
        for (int i = 0; i < cores; ++i) {
            const size_t base = (size_t)i * PDI4N2_CORE_STRIDE;
            std::memcpy(&out.pdi[PDI4N2_KT_OFF + base], &kt_imm, sizeof(kt_imm));
            std::memcpy(&out.pdi[PDI4N2_MT_OFF + base], &mt_imm, sizeof(mt_imm));
        }
    } else {
        const uint8_t  kt_imm = (uint8_t)(kt - 1);
        const uint16_t mt_imm = (uint16_t)(32 * (groups - 1));
        for (int i = 0; i < cores; ++i) {
            const size_t base = (size_t)i * PDI4_CORE_STRIDE;
            out.pdi[PDI_KT_OFF + base] = kt_imm;
            std::memcpy(&out.pdi[PDI_MT_OFF + base], &mt_imm, sizeof(mt_imm));
        }
    }

    // A carries every M-tile. The four-core stream sends B once -- a single K
    // column -- and a zero-stride outer dimension in its descriptor replays it
    // for each of the M/(64*cores) groups, so the host does not copy it. The
    // one-core stream has no such descriptor and still needs B replicated to
    // the same length as A.
    const uint16_t a_kib = (uint16_t)((uint64_t)M * K >> 10);
    const uint16_t b_kib = multi ? (uint16_t)((uint64_t)K * TILE * nt >> 10) : a_kib;
    const uint16_t c_kib = (uint16_t)((uint64_t)M * N * sizeof(int32_t) >> 10);
    std::memcpy(&out.insts[INS_A_OFF], &a_kib, sizeof(a_kib));
    std::memcpy(&out.insts[INS_B_OFF], &b_kib, sizeof(b_kib));
    std::memcpy(&out.insts[INS_C_OFF], &c_kib, sizeof(c_kib));
    if (multi) out.insts[INS_B_REPEAT_OFF] = (uint8_t)(M / TILE / cores - 1);
    return true;
}

} // namespace ggml_xdna1
