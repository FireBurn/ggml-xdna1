//===- opcost.cc --------------------------------------------------------===//
// Microbenchmark of AIE2 vector operations on one core, for ggml-xdna1.
// fsr4_opcost(in, out): in = { variant, iterations }; runs the variant's
// operation `iterations` times on data in core memory. The host times the
// dispatch (tests/test-aie-opcost.cpp).
//===----------------------------------------------------------------------===//
#define NOCPP
#include <cstring>
#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

namespace {
using MMUL = aie::mmul<4, 8, 8, int8, int8>;
using V8 = aie::vector<int8, 32>;
using V32 = aie::vector<int32, 32>;

alignas(64) int8 g_data[8192];
alignas(64) int8 g_sink[8192];
alignas(64) int32 g_i32[256];

void fill() {
    for (int i = 0; i < 8192; ++i) g_data[i] = (int8)(i * 37 + 11);
    for (int i = 0; i < 256; ++i) g_i32[i] = i * 123457 + 99;
}
} // namespace

extern "C" {
void fsr4_opcost(int32 *in, int32 *out) {
    event0();
    aie::set_rounding(aie::rounding_mode::positive_inf);
    aie::set_saturation(aie::saturation_mode::saturate);
    static int init = 0;
    if (!init) { fill(); init = 1; }
    const int variant = in[0];
    const int n = in[1];
    int32 check = 0;
    // Operands are cycled through 16 distinct vectors loaded once, and every
    // result is folded into a checksum, so no variant can be computed in closed
    // form or dropped; the host also checks that time scales with n.
    V8 A[16];
    aie::vector<int8, 64> B[16];
    for (int i = 0; i < 16; ++i) {
        A[i] = aie::load_v<32>(g_data + 64 * i);
        B[i] = aie::load_v<64>(g_data + 2048 + 64 * i);
    }
    // All variants step pointers through core memory; nothing reads back per
    // iteration, results land in g_sink / g_i32 and one checksum at the end.
    const int8 *__restrict pd = g_data;
    int8 *__restrict ps = g_sink;
    const int32 *__restrict pi = g_i32;
    // Loop-carried state: each iteration's input is the previous input plus
    // the previous result, so nothing can be hoisted out of the loop.
    V32 x = aie::load_v<32>(pi);
    const V32 M32 = aie::load_v<32>(pi + 32), B32 = aie::load_v<32>(pi + 64);
    const aie::vector<int16, 32> M16 = aie::load_v<32>((const int16 *)(pi + 32));
    const aie::vector<int16, 32> B16 = aie::load_v<32>((const int16 *)(pi + 96));
    switch (variant) {
    case 0:
        break;
    case 1: {  // baseline: only the feedback (int8 result unpacked and added)
        V8 o = aie::zeros<int8, 32>();
        for (int it = 0; it < n; ++it) {
            x = aie::add(x, o.unpack().unpack());
            o = aie::load_v<32>(pd + ((x[0] & 7) << 6));
        }
        aie::store_v(g_i32, x);
        break;
    }
    case 2: {  // requant today: int32 x int32 -> acc64, + bias << BS, >> S to int8, max 0
        V8 o = aie::zeros<int8, 32>();
        for (int it = 0; it < n; ++it) {
            x = aie::add(x, o.unpack().unpack());
            auto a = aie::mul(x, M32);
            decltype(a) bb;
            bb.from_vector(B32, 7);
            o = aie::max(aie::add(a, bb).template to_vector<int8>(40), aie::zeros<int8, 32>());
        }
        aie::store_v(g_sink, o);
        break;
    }
    case 3: {  // int32 x int16 -> acc48, + bias, >> S to int8, max 0
        V8 o = aie::zeros<int8, 32>();
        for (int it = 0; it < n; ++it) {
            x = aie::add(x, o.unpack().unpack());
            auto a = aie::mul(x, M16);
            decltype(a) bb;
            bb.from_vector(B32, 7);
            o = aie::max(aie::add(a, bb).template to_vector<int8>(24), aie::zeros<int8, 32>());
        }
        aie::store_v(g_sink, o);
        break;
    }
    case 4: {  // int16 x int16 -> acc32 (x pre-shifted to int16), + bias, >> S to int8, max 0
        V8 o = aie::zeros<int8, 32>();
        for (int it = 0; it < n; ++it) {
            x = aie::add(x, o.unpack().unpack());
            aie::accum<acc32, 32> t;
            t.from_vector(x, 0);
            auto a = aie::mul(t.template to_vector<int16>(8), M16);
            decltype(a) bb;
            bb.from_vector(B16, 4);
            o = aie::max(aie::add(a, bb).template to_vector<int8>(14), aie::zeros<int8, 32>());
        }
        aie::store_v(g_sink, o);
        break;
    }
    case 5: {  // shift only: int32 -> int8 saturating, max 0
        V8 o = aie::zeros<int8, 32>();
        for (int it = 0; it < n; ++it) {
            x = aie::add(x, o.unpack().unpack());
            aie::accum<acc32, 32> t;
            t.from_vector(x, 0);
            o = aie::max(t.template to_vector<int8>(8), aie::zeros<int8, 32>());
        }
        aie::store_v(g_sink, o);
        break;
    }
    case 7: {  // one fsr4_3x3 pixel block exactly: 18 unaligned row loads, 2 x 18 macs,
               // 2 requants from aligned constants, 2 unaligned stores; n blocks along rows
        const int width = 242;
        const int8 *base[18];
        int8 *pout[2];
        alignas(32) static int32 rep[3 * 2 * 32];
        for (int e = 0; e < 96; ++e) rep[e] = g_i32[e];
        int done = 0;
        while (done < n) {
            for (int k = 0; k < 18; ++k) base[k] = g_data + 8 + (size_t)(k % 2) * width * 8 + (size_t)(k / 2 % 3) * 8;
            pout[0] = g_sink + 8;
            pout[1] = g_sink + 8 + width * 8;
            const int8 *const wg = g_data + 4096;
            V8 A[18];
            for (int z = 0; z < 60 && done < n; ++z, ++done) {
                for (int k = 0; k < 18; ++k) {
                    A[k] = aie::load_unaligned_v<32>(base[k]);
                    base[k] += 32;
                }
                for (int j = 0; j < 2; ++j) {
                    MMUL m(aie::zeros<int32, 32>());
                    const int8 *pb = wg + (size_t)j * 64;
                    for (int k = 0; k < 18; ++k, pb += 128) m.mac(A[k], aie::load_v<64>(pb));
                    auto a = aie::mul(m.template to_vector<int32>(), aie::load_v<32>(rep + j * 32));
                    decltype(a) b;
                    b.from_vector(aie::load_v<32>(rep + (4 + j) * 32), 7);
                    aie::store_unaligned_v(pout[j], aie::add(a, b).template to_vector<int8>(40));
                    pout[j] += 32;
                }
            }
        }
        check = g_sink[9];
        break;
    }
    case 6: {  // unaligned load32 + unaligned store32, address depends on the data
        int off = 0;
        for (int it = 0; it < n; ++it) {
            const V8 v = aie::load_unaligned_v<32>(pd + 8 + off);
            aie::store_unaligned_v(ps + 8 + off, v);
            off = (v[0] & 63) * 8;
        }
        break;
    }
    }
    out[0] = check;
    out[1] = n;
}
}
