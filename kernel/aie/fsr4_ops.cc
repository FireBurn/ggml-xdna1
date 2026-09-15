//===- fsr4_ops.cc ------------------------------------------------------===//
//
// AIE2 kernels for the INT8 passes of an FSR4-style network
// (ConvNeXt / FasterNet blocks, 2x2 stride-2 convolutions, 2x2 transposed
// convolutions), written for ggml-xdna1. They carry no model data: every
// weight and requantisation constant arrives in a layer blob at run time.
//
// Rows. A row of C channels (a multiple of 8) and W pixels is stored as
// [C/8 blocks][W pixels][8 channels]. Four pixels of one block are then 32
// contiguous bytes -- exactly one aie::mmul<4, 8, 8> row block -- and a
// neighbouring pixel is 8 bytes away, so 1x1 and 3x3 convolutions read their
// inputs in place. Rows fed to a 3x3 convolution carry one halo pixel on each
// side; pixels 1..W-2 are computed (W-2 a multiple of 4) and the halo pixels
// of the output are left zero.
//
// Layer blob (int32 aligned):
//   hdr[12] = { S, BS, lo, hi, taps, groups, cin, nout, has_x, 0, 0, 0 }
//   M[n], Mx[n], Bq[n]      n = groups * nout
//   32 bytes of slack
//   weights, int8: [groups][taps][cin/8][nout/8][8 in][8 out]
// On first use the weights are moved back into the slack so that they start
// on a 32-byte boundary and every weight block loads aligned; hdr[9] records
// where they went.
// and every output value is
//   sat_lo_hi((acc * M + x * Mx + (Bq << BS) + 2^(S-1)) >> S)
// with acc the int8 x int8 sum and x the residual input (when has_x).
//
// The loops follow mlir-aie's aie_kernels/aie2/mm.cc: pointers stepped through
// the operands, nothing recomputed or reloaded inside them. Measured on one
// core (tests/test-aie-opcost.cpp) that style is ~10x faster than indexing.
// Rows are read and written at arbitrary byte offsets, so row loads and
// stores are the unaligned form: aie::load_v and aie::store_v assume vector
// alignment and silently truncate the address to it (32 bytes for these
// vectors), which reads and writes the wrong pixels.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <cstring>

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

namespace {

constexpr int MAX_ROW = 4096;   // bytes in the widest row (C * W)
constexpr int MAX_BLOCKS = 16;  // input or output blocks of the widest layer (128 channels)
#ifndef FSR4_REP_BLOCKS
#define FSR4_REP_BLOCKS MAX_BLOCKS  // output blocks of this design's widest layer (kernel/gen_fsr4.py)
#endif
constexpr int REP_BLOCKS = FSR4_REP_BLOCKS;

using MMUL = aie::mmul<4, 8, 8, int8, int8>;
using V8 = aie::vector<int8, 32>;
using V32 = aie::vector<int32, 32>;

int8 g_zero_row[MAX_ROW];

// Per-channel constants replicated over four pixels, one 32-wide vector per
// output block for M, Mx and Bq; filled once for the tile's layer.
alignas(32) int32 g_rep[3 * REP_BLOCKS * 32];
const int32 *g_rep_for = nullptr;

struct Layer {
    int S, BS, lo, hi, taps, groups, cin, nout, has_x;
    const int32 *M, *Mx, *Bq;
    const int8 *W;

    explicit Layer(int32 *p)
        : S(p[0]), BS(p[1]), lo(p[2]), hi(p[3]), taps(p[4]), groups(p[5]), cin(p[6]), nout(p[7]), has_x(p[8]) {
        const int n = groups * nout;
        M = p + 12;
        Mx = M + n;
        Bq = Mx + n;
        int8 *slack = (int8 *)(p + 12 + 3 * n);
        if (p[9] == 0) {  // first use: align the weights
            const int to = (int)((32 - ((uintptr_t)slack & 31)) & 31);
            std::memmove(slack + to, slack + 32, (size_t)groups * taps * (cin / 8) * (nout / 8) * 64);
            p[9] = to + 1;
        }
        W = slack + (p[9] - 1);
        if (g_rep_for != p) {
            for (int j = 0; j < n / 8; ++j)
                for (int e = 0; e < 32; ++e) {
                    g_rep[j * 32 + e] = M[j * 8 + e % 8];
                    g_rep[(REP_BLOCKS + j) * 32 + e] = Mx[j * 8 + e % 8];
                    g_rep[(2 * REP_BLOCKS + j) * 32 + e] = Bq[j * 8 + e % 8];
                }
            g_rep_for = p;
        }
    }
};

// memcpy on the core is a byte loop (~7 ns a byte); rows are copied 64 bytes
// at a time instead.
void copy_bytes(int8 *dst, const int8 *src, size_t n) {
    size_t i = 0;
    for (; i + 64 <= n; i += 64)
        aie::store_unaligned_v(dst + i, aie::load_unaligned_v<64>(src + i));
    for (; i < n; ++i) dst[i] = src[i];
}

void set_modes() {
    aie::set_rounding(aie::rounding_mode::positive_inf);
    aie::set_saturation(aie::saturation_mode::saturate);
}

// 4 pixels x 8 channels of accumulated products for output block j -> int8
inline V8 requant(const V32 &acc, int j, int S, int BS, bool relu) {
    auto a = aie::mul(acc, aie::load_v<32>(g_rep + j * 32));
    decltype(a) b;
    b.from_vector(aie::load_v<32>(g_rep + (2 * REP_BLOCKS + j) * 32), BS);
    const V8 o = aie::add(a, b).template to_vector<int8>(S);
    return relu ? aie::max(o, aie::zeros<int8, 32>()) : o;
}

inline V8 requant_x(const V32 &acc, const int8 *x, int j, int S, int BS) {
    auto a = aie::mul(acc, aie::load_v<32>(g_rep + j * 32));
    a = aie::add(a, aie::mul(aie::load_unaligned_v<32>(x).unpack().unpack(),
                             aie::load_v<32>(g_rep + (REP_BLOCKS + j) * 32)));
    decltype(a) b;
    b.from_vector(aie::load_v<32>(g_rep + (2 * REP_BLOCKS + j) * 32), BS);
    return aie::add(a, b).template to_vector<int8>(S);
}

void zero_halo(int8 *out, int blocks, int width) {
    for (int b = 0; b < blocks; ++b) {
        std::memset(out + (size_t)b * width * 8, 0, 8);
        std::memset(out + ((size_t)b * width + width - 1) * 8, 0, 8);
    }
}

} // namespace

extern "C" {

// 3x3 convolution, zero padded, over the first groups * cin channels of the
// rows. out = [conv result (groups * nout channels)][copy of mid (c_mid channels)].
// edge: bit 0 = first row (top is not read), bit 1 = last row (bot is not read).
void fsr4_3x3(int8 *top, int8 *mid, int8 *bot, int32 *layer, int8 *out, int32 width, int32 c_mid, int32 edge) {
    event0();
    set_modes();
    const Layer L(layer);
    const int cb = L.cin / 8, nb = L.nout / 8, nk = 9 * cb, groups = L.groups, npx = width - 2;
    const int S = L.S, BS = L.BS;
    const bool relu = L.lo == 0;
    const size_t wrow = (size_t)width * 8, bstep = (size_t)nb * 64, per_group = (size_t)nk * bstep;
    const int8 *const rows[3] = { (edge & 1) ? g_zero_row : top, mid, (edge & 2) ? g_zero_row : bot };
#ifdef FSR4_STUB_3X3  // profiling only: no convolution
    copy_bytes(out + (size_t)groups * L.nout * width, mid, (size_t)c_mid * width);
    return;
#endif
    const int8 *base[9 * 2];
    V8 A[9 * 2];
    for (int g = 0; g < groups; ++g) {
        // kernel block k = tap * cb + input block: its first pixel for output pixel 1
        for (int t = 0; t < 9; ++t)
            for (int b = 0; b < cb; ++b)
                base[t * cb + b] = rows[t / 3] + (size_t)(g * cb + b) * wrow + (size_t)(t % 3) * 8;
        const int8 *const wg = L.W + g * per_group;
        int8 *pout[MAX_BLOCKS];
        for (int j = 0; j < nb; ++j) pout[j] = out + (size_t)(g * nb + j) * wrow + 8;
        for (int z = 0; z < npx / 4; ++z) {
            for (int k = 0; k < nk; ++k) {
                A[k] = aie::load_unaligned_v<32>(base[k]);
                base[k] += 32;
            }
            for (int j = 0; j < nb; ++j) {
                MMUL m(aie::zeros<int32, 32>());
                const int8 *pb = wg + (size_t)j * 64;
                for (int k = 0; k < nk; ++k, pb += bstep) m.mac(A[k], aie::load_v<64>(pb));
                aie::store_unaligned_v(pout[j], requant(m.template to_vector<int32>(), g * nb + j, S, BS, relu));
                pout[j] += 32;
            }
        }
    }
    zero_halo(out, groups * nb, width);
    copy_bytes(out + (size_t)groups * L.nout * width, mid, (size_t)c_mid * width);
}

// 1x1 expansion with ReLU. The input is [cr (n_cr channels)][x (c_x channels)]:
// the layer reads cr followed by channels n_cr..cin of x.
// out = [expanded (nout channels)][copy of x].
void fsr4_expand(int8 *in, int32 *layer, int8 *out, int32 width, int32 n_cr, int32 c_x) {
    event0();
    set_modes();
    const Layer L(layer);
    const int cb = L.cin / 8, nb = L.nout / 8, npx = width - 2;
    const int S = L.S, BS = L.BS;
    const bool relu = L.lo == 0;
    const size_t wrow = (size_t)width * 8, bstep = (size_t)nb * 64;
    const int8 *const x = in + (size_t)n_cr * width;
#ifdef FSR4_STUB_EXPAND  // profiling only: no convolution
    copy_bytes(out + (size_t)L.nout * width, x, (size_t)c_x * width);
    return;
#endif
    const int8 *base[MAX_BLOCKS];
    int8 *pout[MAX_BLOCKS];
    for (int b = 0; b < cb; ++b) base[b] = (b < n_cr / 8 ? in : x) + (size_t)b * wrow + 8;
    for (int j = 0; j < nb; ++j) pout[j] = out + (size_t)j * wrow + 8;
    V8 A[MAX_BLOCKS];
    for (int z = 0; z < npx / 4; ++z) {
        for (int b = 0; b < cb; ++b) {
            A[b] = aie::load_unaligned_v<32>(base[b]);
            base[b] += 32;
        }
        for (int j = 0; j < nb; ++j) {
            MMUL m(aie::zeros<int32, 32>());
            const int8 *pb = L.W + (size_t)j * 64;
            for (int b = 0; b < cb; ++b, pb += bstep) m.mac(A[b], aie::load_v<64>(pb));
            aie::store_unaligned_v(pout[j], requant(m.template to_vector<int32>(), j, S, BS, relu));
            pout[j] += 32;
        }
    }
    zero_halo(out, nb, width);
    copy_bytes(out + (size_t)L.nout * width, x, (size_t)c_x * width);
}

// 1x1 contraction plus residual. The input is [expanded (cin channels)][x (nout channels)].
void fsr4_contract(int8 *in, int32 *layer, int8 *out, int32 width) {
    event0();
    set_modes();
    const Layer L(layer);
    const int cb = L.cin / 8, nb = L.nout / 8, npx = width - 2;
    const int S = L.S, BS = L.BS;
    const size_t wrow = (size_t)width * 8, bstep = (size_t)nb * 64;
    const int8 *const x = in + (size_t)L.cin * width;
#ifdef FSR4_STUB_CONTRACT  // profiling only: no convolution
    return;
#endif
    const int8 *base[MAX_BLOCKS], *px[MAX_BLOCKS];
    int8 *pout[MAX_BLOCKS];
    for (int b = 0; b < cb; ++b) base[b] = in + (size_t)b * wrow + 8;
    for (int j = 0; j < nb; ++j) {
        pout[j] = out + (size_t)j * wrow + 8;
        px[j] = x + (size_t)j * wrow + 8;
    }
    V8 A[MAX_BLOCKS];
    for (int z = 0; z < npx / 4; ++z) {
        for (int b = 0; b < cb; ++b) {
            A[b] = aie::load_unaligned_v<32>(base[b]);
            base[b] += 32;
        }
        for (int j = 0; j < nb; ++j) {
            MMUL m(aie::zeros<int32, 32>());
            const int8 *pb = L.W + (size_t)j * 64;
            for (int b = 0; b < cb; ++b, pb += bstep) m.mac(A[b], aie::load_v<64>(pb));
            const V32 acc = m.template to_vector<int32>();
            aie::store_unaligned_v(pout[j], L.has_x ? requant_x(acc, px[j], j, S, BS) : requant(acc, j, S, BS, false));
            pout[j] += 32;
            px[j] += 32;
        }
    }
    zero_halo(out, nb, width);
}

// 2x2 stride-2 convolution: rows of width w_in (no halo, a multiple of 8)
// -> one row of w_in / 2.
void fsr4_k2s2(int8 *r0, int8 *r1, int32 *layer, int8 *out, int32 w_in) {
    event0();
    set_modes();
    const Layer L(layer);
    const int cb = L.cin / 8, nb = L.nout / 8, nk = 4 * cb, wo = w_in / 2;
    const int S = L.S, BS = L.BS;
    const bool relu = L.lo == 0;
    const size_t bstep = (size_t)nb * 64;
    const int8 *base[2 * 4];
    int8 *pout[MAX_BLOCKS];
    for (int ky = 0; ky < 2; ++ky)
        for (int b = 0; b < cb; ++b) base[ky * cb + b] = (ky ? r1 : r0) + (size_t)b * w_in * 8;
    for (int j = 0; j < nb; ++j) pout[j] = out + (size_t)j * wo * 8;
    V8 A[4 * 4];
    for (int z = 0; z < wo / 4; ++z) {
        for (int ky = 0; ky < 2; ++ky)
            for (int b = 0; b < cb; ++b) {
                // input pixels 8z..8z+7 of block b; even ones are kx = 0, odd kx = 1
                const auto v = aie::load_unaligned_v<64>(base[ky * cb + b]);
                base[ky * cb + b] += 64;
                const auto [even, odd] = aie::interleave_unzip(v.template extract<32>(0), v.template extract<32>(1), 8);
                A[(ky * 2) * cb + b] = even;
                A[(ky * 2 + 1) * cb + b] = odd;
            }
        for (int j = 0; j < nb; ++j) {
            MMUL m(aie::zeros<int32, 32>());
            const int8 *pb = L.W + (size_t)j * 64;
            for (int k = 0; k < nk; ++k, pb += bstep) m.mac(A[k], aie::load_v<64>(pb));
            aie::store_unaligned_v(pout[j], requant(m.template to_vector<int32>(), j, S, BS, relu));
            pout[j] += 32;
        }
    }
}

// 2x2 stride-2 transposed convolution plus a skip input. q is a halo row of
// width w (pixels 1..w-2 are used); skip0/skip1 and the two output rows are
// 2 * (w - 2) wide with no halo. out = [row 0][row 1].
void fsr4_ct_add(int8 *q, int32 *layer, int8 *skip0, int8 *skip1, int8 *out, int32 width) {
    event0();
    set_modes();
    const Layer L(layer);  // taps 4: t = ky * 2 + kx, each a cin -> nout 1x1
    const int cb = L.cin / 8, nb = L.nout / 8, npx = width - 2, wo = 2 * npx;
    const int S = L.S, BS = L.BS;
    const size_t orow = (size_t)wo * 8, bstep = (size_t)nb * 64, tstep = (size_t)cb * bstep;
    const int8 *base[MAX_BLOCKS];
    for (int b = 0; b < cb; ++b) base[b] = q + (size_t)b * width * 8 + 8;
    V8 A[MAX_BLOCKS];
    for (int z = 0; z < npx / 4; ++z) {
        for (int b = 0; b < cb; ++b) {
            A[b] = aie::load_unaligned_v<32>(base[b]);
            base[b] += 32;
        }
        for (int j = 0; j < nb; ++j) {
            for (int ky = 0; ky < 2; ++ky) {
                V32 y[2];
                for (int kx = 0; kx < 2; ++kx) {
                    MMUL m(aie::zeros<int32, 32>());
                    const int8 *pb = L.W + (size_t)(ky * 2 + kx) * tstep + (size_t)j * 64;
                    for (int b = 0; b < cb; ++b, pb += bstep) m.mac(A[b], aie::load_v<64>(pb));
                    y[kx] = m.template to_vector<int32>();
                }
                // 8 output pixels, in two halves of 4
                const auto [half0, half1] = aie::interleave_zip(y[0], y[1], 8);
                const size_t at = (size_t)j * orow + (size_t)z * 64;
                const int8 *sk = ky ? skip1 : skip0;
                int8 *o = out + ky * (size_t)L.nout * wo;
                aie::store_unaligned_v(o + at, requant_x(half0, sk + at, j, S, BS));
                aie::store_unaligned_v(o + at + 32, requant_x(half1, sk + at + 32, j, S, BS));
            }
        }
    }
}

} // extern "C"
