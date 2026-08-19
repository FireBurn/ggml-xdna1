#include "xdna1-tiling.h"

namespace ggml_xdna1 {

static void pack_a_tile(const int8_t* A, int8_t* dst, const GemmShape& s, int mt, int kt) {
    const int T = XDNA1_TILE;
    for (int m = 0; m < T; ++m)
        for (int k = 0; k < T; ++k)
            dst[tile_off_a(m, k)] = A[(size_t)(mt * T + m) * s.K + kt * T + k];
}

void pack_a(const int8_t* A, int8_t* dst, const GemmShape& s, int cores) {
    const int T = XDNA1_TILE;
    size_t off = 0;
    if (cores == 1) {
        for (int mt = 0; mt < s.mt(); ++mt)
            for (int nt = 0; nt < s.nt(); ++nt)
                for (int kt = 0; kt < s.kt(); ++kt) {
                    pack_a_tile(A, dst + off, s, mt, kt);
                    off += (size_t)T * T;
                }
        return;
    }
    // (group, kt, core): the MemTile hands tile g*cores+i to core i.
    const int groups = s.mt() / cores;
    for (int g = 0; g < groups; ++g)
        for (int kt = 0; kt < s.kt(); ++kt)
            for (int i = 0; i < cores; ++i) {
                pack_a_tile(A, dst + off, s, g * cores + i, kt);
                off += (size_t)T * T;
            }
}

void pack_b(const int8_t* B, int8_t* dst, const GemmShape& s, int cores) {
    const int T = XDNA1_TILE;
    const int reps = (cores == 1) ? s.mt() : s.mt() / cores;   // B per M-tile, or per group
    size_t off = 0;
    for (int r = 0; r < reps; ++r)
        for (int nt = 0; nt < s.nt(); ++nt)
            for (int kt = 0; kt < s.kt(); ++kt) {
                for (int k = 0; k < T; ++k)
                    for (int n = 0; n < T; ++n)
                        dst[off + tile_off_b(k, n)] = B[(size_t)(kt * T + k) * s.N + nt * T + n];
                off += (size_t)T * T;
            }
}

void unpack_c(const int32_t* src, int32_t* C, const GemmShape& s, int cores) {
    const int T = XDNA1_TILE;
    for (int mt = 0; mt < s.mt(); ++mt)
        for (int nt = 0; nt < s.nt(); ++nt) {
            // With several cores the join emits (group, core), which for one
            // N-tile is the same linear order as mt.
            const int32_t* tile = src + (size_t)(mt * s.nt() + nt) * T * T;
            for (int m = 0; m < T; ++m)
                for (int n = 0; n < T; ++n)
                    C[(size_t)(mt * T + m) * s.N + nt * T + n] = tile[tile_off_c(m, n)];
        }
}

} // namespace ggml_xdna1
