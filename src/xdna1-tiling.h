#pragma once
// Host-side data layout contract for the AIE2 GEMM kernel.
//
// The vector core consumes 64x64 tiles that are themselves micro-tiled to the
// AIE2 INT8 MMUL geometry (r,s,t) = (4,8,8). Rather than express that as a
// multi-dimensional shim DMA access pattern -- which needs more descriptor
// dimensions than the hardware has, and is what made the earlier build_128 /
// build_576 / build_k128 kernels fail in resource allocation -- the host packs
// buffers into exactly this order so every DMA is a flat contiguous stream.
//
// Verified against a CPU reference by tests/test-gemm (see README).

#include <cstdint>
#include <cstddef>

namespace ggml_xdna1 {

static constexpr int XDNA1_TILE = 64;  // core tile edge, all of M/K/N
static constexpr int MMUL_R = 4;
static constexpr int MMUL_S = 8;
static constexpr int MMUL_T = 8;

// Offsets of element (i,j) inside one packed 64x64 tile.
static inline int tile_off_a(int m, int k) {
    return ((m / MMUL_R) * (XDNA1_TILE / MMUL_S) + (k / MMUL_S)) * (MMUL_R * MMUL_S)
           + (m % MMUL_R) * MMUL_S + (k % MMUL_S);
}
static inline int tile_off_b(int k, int n) {
    return ((k / MMUL_S) * (XDNA1_TILE / MMUL_T) + (n / MMUL_T)) * (MMUL_S * MMUL_T)
           + (k % MMUL_S) * MMUL_T + (n % MMUL_T);
}
static inline int tile_off_c(int m, int n) {
    return ((m / MMUL_R) * (XDNA1_TILE / MMUL_T) + (n / MMUL_T)) * (MMUL_R * MMUL_T)
           + (m % MMUL_R) * MMUL_T + (n % MMUL_T);
}

// The core walks output tiles in (mt, nt) order and accumulates over kt, so the
// A and B streams must arrive in (mt, nt, kt) order. A is therefore repeated
// N/64 times and B is repeated M/64 times; for the N=64 case that costs nothing
// on A, which is the large operand.
struct GemmShape {
    int M = 0, K = 0, N = 0;
    int mt() const { return M / XDNA1_TILE; }
    int kt() const { return K / XDNA1_TILE; }
    int nt() const { return N / XDNA1_TILE; }
    size_t a_elems() const { return (size_t)mt() * nt() * kt() * XDNA1_TILE * XDNA1_TILE; }
    size_t b_elems() const { return a_elems(); }
    size_t c_elems() const { return (size_t)mt() * nt() * XDNA1_TILE * XDNA1_TILE; }
    bool valid() const {
        return M > 0 && K > 0 && N > 0 &&
               M % XDNA1_TILE == 0 && K % XDNA1_TILE == 0 && N % XDNA1_TILE == 0;
    }
};

// A is row-major [M][K], B is row-major [K][N].
//
// `cores` is the number of core tiles the kernel drives. With one core the
// stream is (mt, nt, kt). With several, the MemTile deals M-tiles round-robin
// across the cores, so the order becomes (group, kt, core) for A and
// (group, core) for C, and B is sent once per group rather than per M-tile.
void pack_a(const int8_t* A, int8_t* dst, const GemmShape& s, int cores = 1);
void pack_b(const int8_t* B, int8_t* dst, const GemmShape& s, int cores = 1);
// C is written row-major [M][N].
void unpack_c(const int32_t* src, int32_t* C, const GemmShape& s, int cores = 1);

// Elements the B stream needs for a given core count. The four-core kernel's
// shim descriptor replays one K column per group, so the host sends exactly one
// column however large M is -- nt tiles per K step. The one-core kernel has no
// such descriptor and needs B replicated per M-tile.
static inline size_t b_stream_elems(const GemmShape& s, int cores) {
    return cores > 1 ? (size_t)s.kt() * s.nt() * XDNA1_TILE * XDNA1_TILE
                     : s.b_elems();
}

// Elements the A stream needs. With several cores each A tile is acquired once
// and reused across all nt output tiles, so A does not carry the nt factor that
// a_elems() includes for the single-core (mt, nt, kt) walk.
static inline size_t a_stream_elems(const GemmShape& s, int cores) {
    return cores > 1 ? (size_t)s.mt() * s.kt() * XDNA1_TILE * XDNA1_TILE
                     : s.a_elems();
}

} // namespace ggml_xdna1
