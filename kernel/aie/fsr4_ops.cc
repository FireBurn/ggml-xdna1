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
// The loop structure of the block matrix multiply follows mlir-aie's
// aie_kernels/aie2/mm.cc. Rows are read and written at arbitrary byte offsets,
// so every load and store is the unaligned form: aie::load_v and aie::store_v
// assume vector alignment and silently truncate the address to it (32 bytes
// for these vectors), which reads and writes the wrong pixels.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <cstring>


#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

namespace {

constexpr int MAX_ROW = 4096;   // bytes in the widest row (C * W)
constexpr int MAX_BLOCKS = 16;  // input blocks of the widest 1x1 (128 channels)

using MMUL = aie::mmul<4, 8, 8, int8, int8>;
using V8 = aie::vector<int8, 32>;
using V32 = aie::vector<int32, 32>;

int8 g_zero_row[MAX_ROW];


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
    }
    // the 8x8 weight block for group g, kernel block k (tap * cin/8 + input block), output block j
    const int8 *wblock(int g, int k, int j) const {
        const int per_group = taps * (cin / 8) * (nout / 8) * 64;
        return W + g * per_group + (k * (nout / 8) + j) * 64;
    }
};

inline V32 rep4(const int32 *p) {
    const auto v = aie::load_unaligned_v<8>(p);
    return aie::concat(v, v, v, v);
}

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
inline V8 requant(const V32 &acc, const Layer &L, int j, const int8 *x) {
    auto a = aie::mul(acc, rep4(L.M + j * 8));
    if (x) {
        const V32 xv = aie::load_unaligned_v<32>(x).unpack().unpack();
        a = aie::add(a, aie::mul(xv, rep4(L.Mx + j * 8)));
    }
    decltype(a) b;
    b.from_vector(rep4(L.Bq + j * 8), L.BS);
    a = aie::add(a, b);
    V8 o = a.template to_vector<int8>(L.S);
    if (L.lo == 0) o = aie::max(o, aie::zeros<int8, 32>());
    return o;
}

inline V32 mac_blocks(const V8 *A, int nk, const Layer &L, int g, int j) {
    MMUL m(aie::zeros<int32, 32>());
    for (int k = 0; k < nk; ++k)
        m.mac(A[k], aie::load_v<64>(L.wblock(g, k, j)));
    return m.template to_vector<int32>();
}

void zero_halo(int8 *out, int blocks, int width) {
    for (int b = 0; b < blocks; ++b) {
        std::memset(out + (size_t)b * width * 8, 0, 8);
        std::memset(out + ((size_t)b * width + width - 1) * 8, 0, 8);
    }
}

} // namespace

extern "C" {

// 3x3 output blocks [j_from, j_to) of group g, for pixels 1..width-2.
static void conv3x3_blocks(const int8 *const rows[3], const Layer &L, int8 *out, int width, int g, int j_from, int j_to) {
    const int cb = L.cin / 8, nb = L.nout / 8, npx = width - 2;
    V8 A[9 * 2];
    for (int z = 0; z < npx / 4; ++z) {
        const int ps = 1 + 4 * z;
        for (int t = 0; t < 9; ++t)
            for (int b = 0; b < cb; ++b)
                A[t * cb + b] = aie::load_unaligned_v<32>(rows[t / 3] + (((g * cb + b) * width) + ps + t % 3 - 1) * 8);
        for (int j = j_from; j < j_to; ++j)
            aie::store_unaligned_v(out + (((g * nb + j) * width) + ps) * 8,
                                   requant(mac_blocks(A, 9 * cb, L, g, j), L, g * nb + j, nullptr));
    }
}

// 3x3 convolution, zero padded, over the first groups * cin channels of the
// rows. out = [conv result (groups * nout channels)][copy of mid (c_mid channels)].
// edge: bit 0 = first row (top is not read), bit 1 = last row (bot is not read).
void fsr4_3x3(int8 *top, int8 *mid, int8 *bot, int32 *layer, int8 *out, int32 width, int32 c_mid, int32 edge) {
    event0();
    set_modes();
    const Layer L(layer);
    const int8 *const rows[3] = { (edge & 1) ? g_zero_row : top, mid, (edge & 2) ? g_zero_row : bot };
    for (int g = 0; g < L.groups; ++g)
        conv3x3_blocks(rows, L, out, width, g, 0, L.nout / 8);
    zero_halo(out, L.groups * (L.nout / 8), width);
    copy_bytes(out + (size_t)L.groups * L.nout * width, mid, (size_t)c_mid * width);
}

// 1x1 expansion with ReLU. The input is [cr (n_cr channels)][x (c_x channels)]:
// the layer reads cr followed by channels n_cr..cin of x.
// out = [expanded (nout channels)][copy of x].
void fsr4_expand(int8 *in, int32 *layer, int8 *out, int32 width, int32 n_cr, int32 c_x) {
    event0();
    set_modes();
    const Layer L(layer);
    const int cb = L.cin / 8, nb = L.nout / 8, npx = width - 2;
    const int8 *x = in + (size_t)n_cr * width;
    const int8 *blk[MAX_BLOCKS];
    for (int b = 0; b < cb; ++b)
        blk[b] = b < n_cr / 8 ? in + (size_t)b * width * 8 : x + (size_t)b * width * 8;
    V8 A[MAX_BLOCKS];
    for (int z = 0; z < npx / 4; ++z) {
        const int ps = 1 + 4 * z;
        for (int b = 0; b < cb; ++b) A[b] = aie::load_unaligned_v<32>(blk[b] + ps * 8);
        for (int j = 0; j < nb; ++j)
            aie::store_unaligned_v(out + ((j * width) + ps) * 8, requant(mac_blocks(A, cb, L, 0, j), L, j, nullptr));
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
    const int8 *x = in + (size_t)L.cin * width;
    V8 A[MAX_BLOCKS];
    for (int z = 0; z < npx / 4; ++z) {
        const int ps = 1 + 4 * z;
        for (int b = 0; b < cb; ++b) A[b] = aie::load_unaligned_v<32>(in + ((b * width) + ps) * 8);
        for (int j = 0; j < nb; ++j) {
            const size_t at = ((size_t)j * width + ps) * 8;
            aie::store_unaligned_v(out + at, requant(mac_blocks(A, cb, L, 0, j), L, j, L.has_x ? x + at : nullptr));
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
    const int cb = L.cin / 8, nb = L.nout / 8, wo = w_in / 2;
    const int8 *rows[2] = { r0, r1 };
    V8 A[4 * 4];
    for (int z = 0; z < wo / 4; ++z) {
        for (int ky = 0; ky < 2; ++ky)
            for (int b = 0; b < cb; ++b) {
                // input pixels 8z..8z+7 of block b; even ones are kx = 0, odd kx = 1
                const auto v = aie::load_unaligned_v<64>(rows[ky] + ((b * w_in) + 8 * z) * 8);
                const auto [even, odd] = aie::interleave_unzip(v.template extract<32>(0), v.template extract<32>(1), 8);
                A[(ky * 2) * cb + b] = even;
                A[(ky * 2 + 1) * cb + b] = odd;
            }
        for (int j = 0; j < nb; ++j) {
            aie::store_unaligned_v(out + ((j * wo) + 4 * z) * 8, requant(mac_blocks(A, 4 * cb, L, 0, j), L, j, nullptr));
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
    const int8 *skip[2] = { skip0, skip1 };
    V8 A[MAX_BLOCKS];
    for (int z = 0; z < npx / 4; ++z) {
        const int ps = 1 + 4 * z;
        for (int b = 0; b < cb; ++b) A[b] = aie::load_unaligned_v<32>(q + ((b * width) + ps) * 8);
        for (int j = 0; j < nb; ++j) {
            for (int ky = 0; ky < 2; ++ky) {
                V32 y[2];
                for (int kx = 0; kx < 2; ++kx) {
                    MMUL m(aie::zeros<int32, 32>());
                    for (int b = 0; b < cb; ++b)
                        m.mac(A[b], aie::load_v<64>(L.wblock(0, (ky * 2 + kx) * cb + b, j)));
                    y[kx] = m.template to_vector<int32>();
                }
                // 8 output pixels, in two halves of 4
                const auto [half0, half1] = aie::interleave_zip(y[0], y[1], 8);
                const V32 *halves[2] = { &half0, &half1 };
                for (int h = 0; h < 2; ++h) {
                    const size_t at = ((size_t)j * wo + 8 * z + 4 * h) * 8;
                    aie::store_unaligned_v(out + ky * (size_t)L.nout * wo + at,
                                 requant(*halves[h], L, j, skip[ky] + at));
                }
            }
        }
    }
}

} // extern "C"
