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

## 4. Deeper ObjectFifo buffering

If the kernel were pipeline-bound, more buffers should help. On 384x2048x64:

| A/B fifo depth | time |
| --: | --: |
| 2 (shipped) | 379.8 us |
| 3 | 378.6 us |
| 4 | 386.6 us |
| 6 | 375.1 us |

All within noise. Depth 6 does not fit alongside a double-buffered C
accumulator (24K + 24K + 32K against 64K of core memory), so this is the whole
usable range.

## 5. Spin instead of blocking in the shard pool

`pool.run()` is called once per (matmul, N-block) -- 630 times for a 128-token
prefill -- and a condition-variable handoff costs sleep/wake latency each time.
Replacing it with an atomic epoch that workers spin on made things **worse**:
111.9 t/s against 119.0. Three threads spinning burn cores that llama.cpp's own
eight threads need for the rest of the graph, and the NPU work is not what they
were waiting on.

## 6. Found: switching compute unit between dispatches costs ~97 us

Not an optimisation but a measurement, and the first thing to explain any of
the unaccounted time. Registering the *same* kernel several times and rotating
which CU the command selects, with identical work each dispatch:

| CUs registered | same CU | rotating |
| --: | --: | --: |
| 2 | 378.0 us | 474.9 us |
| 4 | 379.4 us | 461.4 us |
| 12 | 398.2 us | 467.7 us |

A switch costs ~97 us, about a quarter of a dispatch. Merely *having* 12 CUs
registered also slows the non-switching case (378 -> 398 us).

The backend uses a different kernel per GEMM shape, so it switches once per
matmul: 315 switches per context per 128-token prefill, ~31 ms, plus ~13 ms for
the larger CU table. Real, worth knowing, and still only a fifth of the ~211 ms
that is unaccounted for.

Avoiding it would mean one kernel for every shape, which needs host-side
K-accumulation and padding (K values here are 256 through 12288). At ~85 us of
fixed overhead per extra dispatch that trade looks unlikely to pay, but it has
not been measured.

## 7. Balancing kernel M against dispatch count

B is uploaded once per (shard, N-block) and reused across M-chunks, so its cost
scales with the kernel's M while the dispatch count scales inversely. A cost
model suggested splitting M would win. It does shrink the B upload -- 395 ms to
133 ms -- but the weight upload and submit count are *per dispatch*, and both
grew more:

| assumed submit overhead | pp128 |
| --: | --: |
| 85 us (aggressive splitting) | 124.4 t/s |
| 300 us | 127.9 t/s |
| 1000 us | 128.5 t/s |
| effectively never split | 128.8 t/s |

The optimum is one dispatch per shard, i.e. no splitting at all.

## 8. Skipping the manual cache flush (a real, opt-in win)

`sync_to_device()` does a `clflush` over the whole buffer *and* a `SYNC_BO`
ioctl, which is the driver's own cache-maintenance call. Skipping the manual
flush is worth **15%** -- 117.5 to 135.3 t/s -- and every kernel test passes and
three independent generations stay token-for-token identical to the CPU.

It is nevertheless **opt-in** via `XDNA1_NO_CLFLUSH=1`, not the default. Three
clean runs are not enough to conclude a coherency operation is redundant, and
the failure mode is silent wrong answers rather than a crash.

## 9. Software-pipelining the block loop (a real win)

Until now a shard did everything in strict order: pack B, upload B, upload the
weight slice, submit, block in `wait`, read C back, scale the output. The NPU
sat idle through every upload and the host sat idle through every wait.

With two B buffers per shard and two driver pipeline slots, block *i+1* is
packed and uploaded while block *i* is still on the NPU, and the output scaling
of block *i* is moved after the submit of *i+1* so it overlaps too.

| | pp128 |
| :-- | --: |
| serial | 117.5 t/s |
| pipelined | 135.0 t/s |
| pipelined + `XDNA1_NO_CLFLUSH=1` | 147.1 t/s |

The benefit grows with the number of blocks, since a two-block prefill only has
one overlap to exploit:

| | CPU | NPU | ratio |
| :-- | --: | --: | --: |
| pp128 | 240.8 t/s | 147.1 t/s | 0.61x |
| pp256 | 248.0 t/s | 175.1 t/s | 0.71x |

## What this means

The kernel is bound by **pipeline depth, not DMA volume**. All three attempts
traded double-buffering for fewer bytes and all three lost. A fourth data point
agrees: deleting the host-side B replication entirely -- moving strictly less
data, changing nothing else -- is worth only 10% (115.6 -> 126.7 t/s).

Reducing bytes has been measured three times and has not paid once. But
"more overlap" does not pay either: deeper buffering is flat, and spinning to
cut handoff latency is a regression.

There is a further 2.8x that none of this explains. The cost model fitted from
kernel microbenchmarks -- 85.3 us overhead, 19.1 GB/s, 242 GMAC/s per tile --
predicts 274 ms of NPU time for a 128-token Gemma-4 prefill across four
contexts. Measured is ~764 ms. Instrumenting the dispatch loop accounts for
submit+wait (~485 ms), weight upload (~107 ms), C readback (~16 ms) and
pipeline setup (~2 ms), leaving ~200 ms unattributed, and the submit+wait
itself is already 1.8x what the model predicts for the same work.

So the next thing to understand is not a dataflow change: it is why a dispatch
issued from the full backend is materially slower than the same dispatch issued
from `test-gemm`. Until that is explained, further dataflow work is guesswork
-- as the five attempts above demonstrate.
