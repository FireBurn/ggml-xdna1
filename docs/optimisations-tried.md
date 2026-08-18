# Optimisations tried, with measurements

Three attempts to close the gap to the CPU backend. All three were implemented,
verified numerically correct, and measured **slower**. They are recorded here so
they are not retried, and because together they say something useful about
where the real limit is.

## 1. Stage B in the MemTile (`repeat_count`)

B is streamed as `M*K` bytes when only `K*64` are distinct, because the core
wants a B tile on every `(mt, nt, kt)` step. IRON can replay a descriptor from
the MemTile without re-reading DDR via `ObjectFifo(..., repeat_count=n)`,
reached through `handle.forward()` (`repeat_count` is rejected on shim tiles).

| 384x2048x64 | time | B bytes |
| :-- | --: | --: |
| non-staged | 379 us | 768 KiB |
| MemTile-staged | 474 us | 128 KiB |

**25% slower moving 6x less data.** End to end: 104.6 t/s against 113.2 t/s.
Kept behind `XDNA1_STAGE_B=1` in the generator, default off.

## 2. Chunk M so staging is legal

Staging costs BD IDs in proportion to the kernel's M -- `repeat_count = M/64`
exhausts the 24 BD IDs per channel at `M/64 = 12` -- so large-M kernels cannot
stage. Splitting M into several dispatches fixes that but costs a fixed ~85 us
submit plus a weight upload each time. Net loss, so `pick_kernel()` minimises
chunk count first and only lets staging break ties.

## 3. Reuse each A tile across N-tiles

The shipped kernel re-reads the whole A operand once per N-tile, so a 128-token
prefill streams the weights twice. `kernel/gen_gemm_areuse_prototype.py` widens
the accumulator to `64 x (64*NT)` so one A tile serves NT N-tiles and A is read
once.

| 384x2048x128 | time | A bytes |
| :-- | --: | --: |
| shipped, 2 x N=64 dispatches | 755 us | 1.57 MB |
| prototype, 1 x N=128 dispatch | 913 us | 0.79 MB |

**21% slower reading half the weights.** A `64 x 128` int32 accumulator is
32 KiB, so it only fits core memory single-buffered, and losing that
double-buffering costs more than the DMA saves. (`NT=2` with two separate
64x64 accumulators does not fit at all: `'aie.tile' op allocated buffers
exceeded available memory`.)

## What this means

The kernel is bound by **pipeline depth, not DMA volume**. All three attempts
traded double-buffering for fewer bytes and all three lost. A fourth data point
agrees: deleting the host-side B replication entirely -- moving strictly less
data, changing nothing else -- is worth only 10% (115.6 -> 126.7 t/s).

So the productive direction is more overlap, not less traffic: deeper
buffering, more concurrent work in flight, or overlapping host preparation with
NPU execution. Reducing bytes has now been measured three times and has not
paid once.
