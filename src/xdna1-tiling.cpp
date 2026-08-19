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

static void pack_b_tile(const int8_t* B, int8_t* dst, const GemmShape& s, int kt, int nt) {
    const int T = XDNA1_TILE;
    for (int k = 0; k < T; ++k)
        for (int n = 0; n < T; ++n)
            dst[tile_off_b(k, n)] = B[(size_t)(kt * T + k) * s.N + nt * T + n];
}

void pack_b(const int8_t* B, int8_t* dst, const GemmShape& s, int cores) {
    const int T = XDNA1_TILE;
    size_t off = 0;
    if (cores == 1) {
        // One core walks (mt, nt, kt) and needs B replayed for every M-tile.
        for (int r = 0; r < s.mt(); ++r)
            for (int nt = 0; nt < s.nt(); ++nt)
                for (int kt = 0; kt < s.kt(); ++kt) {
                    pack_b_tile(B, dst + off, s, kt, nt);
                    off += (size_t)T * T;
                }
        return;
    }
    // Several cores: one K column, replayed per group by the shim descriptor.
    // The core acquires A once per K step and then walks its nt output tiles,
    // so B arrives (kt, nt), not (nt, kt).
    for (int kt = 0; kt < s.kt(); ++kt)
        for (int nt = 0; nt < s.nt(); ++nt) {
            pack_b_tile(B, dst + off, s, kt, nt);
            off += (size_t)T * T;
        }
}

static void unpack_c_tile(const int32_t* tile, int32_t* C, const GemmShape& s,
                          int mt, int nt) {
    const int T = XDNA1_TILE;
    for (int m = 0; m < T; ++m)
        for (int n = 0; n < T; ++n)
            C[(size_t)(mt * T + m) * s.N + nt * T + n] = tile[tile_off_c(m, n)];
}

void unpack_c(const int32_t* src, int32_t* C, const GemmShape& s, int cores) {
    const int T = XDNA1_TILE;
    if (cores == 1) {
        for (int mt = 0; mt < s.mt(); ++mt)
            for (int nt = 0; nt < s.nt(); ++nt)
                unpack_c_tile(src + (size_t)(mt * s.nt() + nt) * T * T, C, s, mt, nt);
        return;
    }
    // The join assembles one output object per N-tile from all `cores` cores,
    // so the stream is (group, nt, core). With nt == 1 that collapses to plain
    // M-tile order, which is what it was before nt existed.
    const int groups = s.mt() / cores;
    size_t idx = 0;
    for (int g = 0; g < groups; ++g)
        for (int nt = 0; nt < s.nt(); ++nt)
            for (int i = 0; i < cores; ++i, ++idx)
                unpack_c_tile(src + idx * (size_t)T * T, C, s, g * cores + i, nt);
}

} // namespace ggml_xdna1
