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

## The 2.8x turned out to be useful anyway

The unexplained gap above is still unexplained, but it is *stable*, which makes
it usable as a calibration constant rather than only an embarrassment. The
backend now predicts a rate for every matmul from the same fitted model, derated
by 2.8, and declines shapes it would run slower than the CPU.

That gate exists because partial offload is not automatically a win. Measured
end to end at pp512 on this part:

| model | outcome | predicted rates of its shapes, GMAC/s |
| :-- | --: | :-- |
| SmolLM2-135M | 0.83x | 22, 64, 147, 150 |
| Gemma-4-E2B | 1.15x | 69, 78, 370, 419, 673, 794 |
| Gemma-2-2B | 1.37x | 356, 445, 525, 679, 832 |

The populations separate cleanly -- everything in the model that lost predicts
at most 150, everything carrying real work in the two that won predicts at least
356 -- so the default threshold is 300 GMAC/s. It is read off measured outcomes,
not derived, and it does not travel to another part or another thread count.

`kernel/model_coverage.py` reimplements the planner so a model can be checked
against the gate without running a prefill.

## Zero padding beats a smarter kernel

K had to be a multiple of 256 because the template's accumulation loop is
pipelined four deep and kt values of 5, 6, 7, 9, 10 and 11 all silently produce
wrong results. That excluded SmolLM2 (K=576) and gpt-oss (K=2880) almost
entirely, and the obvious fix -- generate a second template with a shallower
pipeline -- means going back to mlir-aie for every awkward shape.

Padding K up to the next multiple of 256 with zeros is exact, because a zero
contributes nothing to an integer MAC, and it costs only the wasted work. The
same trick on M removes the multiple-of-64 constraint entirely. Eligible weights
went from 77% to 100% on Gemma-2, 23% to 91% on Qwen3.8-27B, 16% to 94% on
gpt-oss-20B and 20% to 100% on SmolLM2, for no kernel work at all.

The waste is not free, so the planner prices it: a plan's predicted rate is
computed over *useful* MACs (M*K*N), not the padded shape, which is what stops
it choosing a four-core layout that pads M by 4x to get more tiles.

## Two bugs that only a conformance harness finds

`test-backend-ops` was previously written off here as unable to test this
backend. That was wrong -- it needs `supports_op` to answer true for
`GGML_OP_NONE` and the view ops, because it asks about every tensor in the
context rather than just the op under test. Answering false makes it skip every
case and report OK, which is exactly what it did.

With that fixed it found two bugs immediately, both invisible during inference
because model weights outlive the process:

* The packed weight cache is keyed by `src0->data`. ggml frees a tensor and
  hands the same address to the next one, so the cache served the previous
  tensor's weights. 42 of 365 cases passed in a batch; every one of them passed
  when run alone.
* The shard's "this weight is already uploaded" check compared `w.a.data()` --
  also a recycled heap pointer. A repacked weight compared equal, the upload was
  skipped, and the device kept computing against the previous weight's bytes.
  This one survived the first fix and took the pass rate only to 79/365.

Entries now carry a sampled fingerprint of their source bytes, and packings
carry a generation number. 365/365 `MUL_MAT` and 872/872 `MUL_MAT_ID` pass.

The lesson is not about pointers. It is that "the benchmark ran and the number
looked plausible" had been the correctness signal for these paths, and it cannot
distinguish a correct result from a stale one.

## Attention is not the next target after all

The attention matmuls looked like the obvious remaining work: 3-D, one batch per
head, rejected by `supports_op`, and growing with the square of context (2.6% of
Gemma-2-2B's prefill MACs at 512 tokens, 9.7% at 2048, 17.7% at 4096). Mapping
them onto the existing pipeline is straightforward -- one GEMM per head, exactly
as MUL_MAT_ID does per expert.

Measured, on the same machine in the same minute, they are hopeless. A head of
Gemma-2-2B attention is 8.39 MMAC, and that is far too little work to amortise
one dispatch:

| shape | what it is | 4 cores |
| :-- | :-- | --: |
| 2304 x 2304 x 64 | a real weight matmul | **307 GMAC/s** |
| 768 x 2304 x 64 | a real weight matmul | 223 GMAC/s |
| 256 x 512 x 64 | attention, one head | 24 GMAC/s |
| 512 x 256 x 64 | attention, one head | 6 GMAC/s |

13x to 50x worse than the weight shapes it would be competing with, and a
prefill needs 26 layers x 8 heads x 8 blocks x 2 = 3328 of them. Even at the
better of the two rates that is ~0.3 s of device time against ~0.06 s for the
CPU to do all of attention. It is 5x slower for 2.6% of the work.

Note also that 512x256x64 is *slower* on four cores (1346 us) than on one
(750 us): with M=512 each core gets two M-tiles and K=256 is only four
accumulation steps, so the MemTile staging costs more than the extra cores
return. Small shapes do not merely fail to benefit from the wider kernel.

So attention is blocked by the same thing everything else is: per-dispatch
overhead. It is not a separate piece of work.

## The 2.8x is not contention between hardware contexts

First hypothesis eliminated. `test-gemm` uses one hardware context and the
backend uses four, so if the firmware serialised submissions across contexts
each would see several times the latency. It does not:

```
2304x2304x64, 4 cores, one context alone     1354 us/dispatch
the same, four processes concurrently        1396 / 1310 / 1775 / 1463
```

No meaningful inflation, which also independently confirms the 4.05x column
scaling is real rather than an artefact of how it was measured. Whatever makes a
backend dispatch slower than the identical `test-gemm` dispatch is inside the
backend's own dispatch loop, not in the driver or the firmware's handling of
concurrent contexts.

## The 2.8x is closed, and test-gemm is no longer the yardstick

Re-measured on the current backend rather than the one that raised the
question. Gemma-2-2B, pp512, gate 600, so two shapes are offloaded and each
dispatch has an exact `test-gemm` equivalent:

```
                        per dispatch   waits/prefill
9216x2304 -> 2304x2304    1041 us          416
2304x9216 ->  768x9216    1110 us          208

predicted from test-gemm   664 ms/prefill
measured (hw counter)      492 ms/prefill      0.74x
```

The backend is now **faster** than issuing the same dispatches from
`test-gemm`, not 2.8x slower. That is not a mystery: the backend double buffers
B and overlaps the next block's pack, upload and submit with the current block's
execution, and `test-gemm` serialises them. So `test-gemm`'s us/dispatch is an
upper bound on a well-pipelined loop, not a target, and the old comparison was
measuring the pipeline's absence.

Whatever the original 2.8x was, four core tiles per column and the software
pipelined block loop account for it. The question should not be carried forward.

## Where a prefill goes now, and the next target

Same run, per prefill (profile counters halved -- llama-bench runs one warmup):

```
device (hw)                     492 ms   37%
our host-side work              350 ms   26%   B-up 128, A-up 82, B-pack 66,
                                                act-quant 33, output 41
llama.cpp, everything declined  493 ms   37%
                              -------
prefill wall                   1335 ms
```

The largest single item we control is **B-up, and almost all of it is
replication**. The core wants a B tile on every (mt, nt, kt) step, so the host
memcpys each block's B once per M-tile group:

```
9216x2304  B repeated 9x   2.21 GB/prefill
2304x9216  B repeated 3x   1.10 GB/prefill
                           3.31 GB/prefill of memcpy, 128 ms
```

Deleting it was measured before at 10% and the measurement still stands, but it
needs the kernel to re-read one B tile out of the MemTile rather than have the
host send it nine times -- an ObjectFifo `repeat_count` on the B stream, which
means going back to mlir-aie and regenerating the templates.

A-up (82 ms) is second and is harder: it is re-uploading packed weights because
four shards cycle two shapes through one device buffer, and weights cannot be
made device-resident (`CREATE_BO` above 64 MB fails with `ENOSPC` against ~900 MB
of packed weights).

## MemTile B replay: rejected, and now measured on the four-core kernel

Removing the host-side B replication was the top item after the 2.8x closed:
3.31 GB of memcpy per Gemma-2 prefill, 128 ms, spent handing the core the same
K column once per M-tile group. `gen_gemm_col4.py --stage-b` implements it --
stage the column in the MemTile, replay it with `repeat_count`, and the host
sends it once. The host packing needs no change at all, because the first
group's worth of the existing stream *is* the single copy.

It is correct and it is slower. M=1792 K=1536, four cores, seven groups:

```
              B stream      us/dispatch
plain          688128 B        581.2
staged          98304 B        694.9      -19.6%
```

Seven times less B, one fifth of the speed lost. The trade is ~114 us of extra
device latency per dispatch against ~23 us of host memcpy saved -- five to one
against, and that is before noting the host copy is largely overlapped with the
device already while the added latency is not. The earlier one-core measurement
(25% slower) was not an artefact of one core.

It also barely applies. `repeat_count` runs out of MemTile BD IDs above seven
groups, and one K column has to fit the MemTile's 448 KB, so K <= 7168:

```
groups  5 OK   6 OK   7 OK   8 FAIL
```

Gemma-2's two offloaded shapes are 2304x2304 (nine groups) and 768x9216
(K=9216). **Neither qualifies.** So the optimisation is a regression on the
shapes it can express and cannot express the shapes that would want it.

The flag is kept because the trade is a latency-versus-bytes one and could move
with a deeper MemTile buffer, but nothing should be built on it as it stands.

## supports_op must be a stable function of the op

The offload gate is batch-size dependent by construction -- a shape worth
running at 512 columns is not worth running at 128. That turned out to be
unsafe in a way that cost more than the gate ever saved.

llama.cpp reserves its scheduler at `n_ubatch` and allocates against the split
that produces. A shape accepted at reservation (N=512) and declined when the
real graph runs (N=128) makes the scheduler disagree with its own allocation:

```
Gemma-4-E2B pp128, context reserved for 512
  gate 550, answer varies with N      196.5 t/s
  gate 550 + min_batch 600            299.0 t/s     (CPU 301.8)
```

Identical gate, identical shapes, and **nothing offloaded in either case** --
every profile counter read zero. The only difference is whether `supports_op`
gave the same answer at reserve time and at run time. It is worth 34%.

This was present from the moment the gate was added and invisible in every
measurement taken at pp512, where reserve and run agree. It only appears when
the prompt is shorter than `n_ubatch`, which is the common case in real use and
was exactly the configuration that looked unfixable.

The fix is to latch the largest batch each shape has been asked about and judge
every later call at that. The reservation pass comes first and carries the
maximum, so the answer is pinned from the first query. The general lesson:
`supports_op` is consulted during planning as well as execution, and the
scheduler assumes it is pure. Any state it depends on has to be stable for the
lifetime of the shape, not merely deterministic.

## Two cheaper fixes found alongside it

**The cost model was missing a block.** It charged `n_blocks * per_block`, but
the block loop is software pipelined: the first block's pack and upload hide
behind nothing, and the last block's output scaling has no successor to overlap
with. That is one block of un-overlapped work per matmul however long the
prompt, and it is precisely what a short prompt cannot amortise. Without the
term the model's N=128 and N=512 predictions for the same shape were too close
for any threshold to separate them (643 against 794); with it they are 468
against 712, and one threshold serves both.

**Activation quantisation was serial.** It ran as a plain loop on the calling
thread while the shard pool sat idle -- 33 ms per prefill, and all of it before
the block loop where there is no device work to hide it. Across the pool it is
about 1 ms.

Together with the stable-answer fix, pp128 went from 0.72x to 0.93x.

## Replaying B from the shim descriptor: the same idea, and it works

The MemTile replay above was rejected at 19.6% slower. A stride-0 access
pattern on the **shim** descriptor is the same idea by a different route, and it
is the one that works. The core still consumes `groups * n_kt` B tiles; the
outer dimension of the shim BD has stride 0, so the DMA re-reads one K column
per group straight from DDR:

```python
tap=TensorAccessPattern(tensor_dims=[b_len], offset=0,
                        sizes=[groups, n_kt, 1, 64*64],
                        strides=[0, 64*64, 0, 1])
```

M=2304 K=2304, four cores, nine groups:

```
              B uploaded      us/dispatch
plain          1327104 B         894.5
tap-b           147456 B         861.6      3.7% faster
```

Nine times less host upload *and* slightly quicker, against the MemTile version
which was nine times less and a fifth slower. The difference is the L2 hop: the
MemTile version stages the column into L2 and replays from there, adding
latency; the shim version moves exactly the bytes it always did, from a smaller
buffer. Reducing DDR traffic was never the point -- the DMA still reads the
column `groups` times either way. The point is that the *host* stops copying it.

It also has none of the MemTile version's limits: no 448 KB column ceiling, and
no BD-ID ceiling at seven groups. 2304x2304 (nine groups) and 768x9216
(K=9216) both build, and those are exactly the two shapes Gemma-2 offloads.

The instruction stream stays 420 bytes and the PDI is **byte-identical**, so
the synthesiser needed one more patch point rather than a new template:

```
inst uint16 @153 = K*64/1024          (B, one column, was M*K/cores/1024)
inst uint8  @250 = M/(64*cores) - 1   (replay count; new)
```

Measured end to end on Gemma-2-2B pp512: B upload 257 ms -> 50 ms, and
1.30x -> 1.34x against the CPU backend. A-up is now the largest host item at
171 ms, and it is the one that cannot be removed the same way -- it is
different bytes every matmul, not the same bytes repeated.

## The host is no longer the bottleneck, and the profile now says so

Packing B was the slowest host phase: 102 ms per Gemma-2 prefill to permute
61 MB, which is 0.6 GB/s for what is only a shuffle. The destination groups
elements into 8x8 (k, n) sub-blocks, so writing it column by column jumps 512
bytes every eight k. Walking sub-blocks instead makes each one eight 8-byte
loads and one contiguous 64-byte store:

```
B-pack   204 ms -> 63 ms   (per two prefills)   3.2x
```

And it bought almost nothing. Throughput went 396.6 -> 397.5 t/s, because `hw`
-- the time spent blocked waiting for the device -- rose 1051 -> 1173 ms by
almost exactly the amount saved. 141 ms of host work removed, 122 ms of extra
waiting, 19 ms of wall clock.

That is the structural result, and it changes what is worth doing next. Per
Gemma-2 prefill after all of today's work:

```
device, waited on          587 ms
our host work              157 ms   A-up 85, B-pack 32, output 52, B-up 24, act-quant 19
llama.cpp, not offloaded   ~545 ms
```

The host work overlaps the device by construction -- the block loop stages
block i+1 while block i runs -- so `hw` is only the residual the host could not
cover. It is large, which means the device is saturated and **host-side
optimisation now converts to wall clock at roughly 15%**. The earlier host wins
(activation quantisation, the shim B replay) were worth taking when that figure
was 40%; they are not any more.

The B-pack rewrite is kept regardless: it returns a CPU core to llama.cpp for
the 42% of the graph that is still its work, which is why the ratio moved at
all (1.34x -> 1.35x).

What is left is device time, and it is mostly DMA. Per 2304x2304 four-core
dispatch, measured 861 us against a model that accounts for it roughly as:

```
fixed overhead     85 us
A stream          278 us      <-- the whole of A, re-read every N-block
B + C              39 us
compute           351 us
```

A is re-read from DDR once per 64-column block, eight times for a 512-token
prefill, because the core walks (mt, nt, kt) with nt = 1 and has nowhere to keep
a second C tile. Cutting it means a wide accumulator holding several C tiles in
core memory -- which is already recorded above as measured and 21% slower. That
measurement predates the four-core kernel and the shim B replay, so it is the
one rejected idea worth re-testing before concluding the device side is done.

## The wide accumulator, re-tested on the four-core kernel: still no
### CORRECTION: this conclusion was wrong -- see "the wide accumulator actually wins" below

A is 278 us of an 861 us dispatch because the core walks (mt, nt, kt) with
nt = 1, so the whole of A is re-read from DDR once per 64-column block -- eight
times for a 512-token prefill. Holding nt C tiles live and reusing each A tile
across them halves that for nt = 2. This is recorded above as measured and 21%
slower, but that predates the four-core kernel and the shim B replay, and one
rejected idea (B replay) had already turned out right once the mechanism
changed. So it was worth re-testing.

It is still slower, by less: **5.9%**.

```
M=2304 K=2304, four cores, same total work
  nt = 1, N=64    853.6 us x2 = 1707.2 us
  nt = 2, N=128              = 1808.4 us
```

The reason is core memory, and it is a hard wall. A C tile is 16 KB against
64 KB of core data memory, so two live C tiles are 32 KB before A or B get
anything. At A depth 2 + B depth 2 + C depth 2 the compiler cannot place the
buffers at all ("allocated buffers exceeded available memory"), and the only
configuration that builds is A single-buffered. That is what costs the 5.9%:
the A DMA stops overlapping compute, and half as many A bytes that do not
overlap is worse than twice as many that do.

`--nt` is kept in the generator, and `XDNA1_TIME_ANYWAY=1` in test-gemm lets a
kernel be timed before its host packing exists, which is how this was decided
without writing the nt-aware pack/unpack first.

## The rule these five measurements are all instances of

Five dataflow changes have now been measured, and they separate cleanly:

| change | what it traded | result |
| :-- | :-- | --: |
| deeper ObjectFifo buffering | nothing | flat |
| A tile reuse across N-tiles (1 core) | overlap for bytes | -21% |
| A tile reuse across N-tiles (4 cores) | overlap for bytes | -5.9% |
| MemTile B replay | overlap for bytes | -19.6% |
| **shim B replay** | **nothing -- host copies only** | **+3.7%** |

Every attempt that bought fewer bytes with less overlap lost. The one that won
did not touch the device's overlap at all: it moved the same bytes on the same
schedule and simply stopped the host copying them first.

The device is DMA-bound but *latency*-bound within that, not
bandwidth-bound. Anything that idles a DMA queue to save traffic will lose,
and the remaining device time is not reachable by rearranging the dataflow the
64 KB core allows.


## Prefetching weights: the ceiling was real and most of it was collectable

Every host optimisation before this one converted to wall clock at about 15%,
because the device was saturated and saved host time simply became more waiting.
The A upload is different: it sits in each matmul's *prologue*, before any block
has been submitted, so the device is idle for the whole of it. Skipping it
outright -- wrong results, timing only -- put a number on that:

```
Gemma-2-2B pp512   normal 391 t/s   A upload skipped 423 t/s     +8.2%
```

Collecting it needed two things that were not true earlier in the day. The shim
B replay had cut the B buffers from 12 MiB to a single K column, which freed
enough of the 64 MB heap for a second 22 MiB A buffer. And the prefetch needs to
know which weight comes next.

Graph lookahead is not enough for that. `ggml_backend_sched` splits the graph
wherever a CPU op intervenes, and an FFN's matmuls are separated by elementwise
work, so a split frequently contains a single matmul with no next node to point
at. With lookahead alone the prefetch covered 30 ms of a 174 ms upload. The
sequence of weights is identical on every prefill, so the backend now records
which weight followed which and uses that from the second prefill onwards --
after which the prefetch covers nearly all of it.

```
Gemma-2-2B   pp512   396.6 -> 410.7   1.35x -> 1.41x
Gemma-4-E2B  pp1024  340.1 -> 352.8   1.19x -> 1.25x
Gemma-4-E2B  pp128   276.3 -> 303.0   0.95x -> 1.04x
```

pp128 is a win for the first time; it was 0.72x that morning.

One trap worth recording. Sizing the two A buffers at 23 MiB took the heap to
62 of 64 MB, and `CONFIG_HWCTX` then failed with "failed to register 10 compute
units" -- registering a compute unit allocates its instruction and command
buffers from the same heap. The symptom is not an allocation error but matmuls
silently falling back, and in `test-backend-ops` it showed up as 349/1245 with
every case passing when run on its own. The split is now 2*22 + 2*3 + 4 = 54
MiB, deliberately no larger than before A was doubled.

The gate was re-swept afterwards, since it had been calibrated when the
prologue was still unhidden. 550 GMAC/s remains the best balance: 400 buys
pp512 1.27x against 1.26x but drops pp128 from 1.03x to 0.95x.

## DMA and compute do not overlap inside the kernel, and that is worth 1.57x

Solving two measurements of the same shape at one and four cores -- same bytes,
four times the compute rate -- separates the two terms:

```
2304x2304x64   1 core   2301.3 us     4 cores   878.9 us
  => compute at four cores  474 us  (717 GMAC/s, 179 per core)
  => everything else        405 us  (85 us overhead + 6.05 MB at 18.9 GB/s)
```

Two points cannot distinguish an additive model from an overlapped one, so a
third and fourth were taken at deliberately different DMA-to-compute ratios:

| shape | additive predicts | overlapped predicts | measured |
| :-- | --: | --: | --: |
| 1024 x 8192 | 1314 us | 834 us | **1313.5 us** |
| 2304 x 2304 | 876 us | 559 us | **862.5 us** |
| 8192 x 256 | 493 us | 306 us | 400.3 us |

The additive model is exact for the two large shapes. **The shim DMA and the
vector cores are running one after the other, not at the same time**, even
though every ObjectFifo is double buffered and the core's acquire/release
pattern permits the DMA to run a tile ahead.

If they overlapped, a 2304x2304 dispatch would take max(320, 474) + 85 = 559 us
instead of 862 -- **1.57x** on device time, which is ~45% of a prefill, so
roughly 20% end to end. That is far larger than anything else left, and larger
than everything achieved today put together.

It is also the one thing that would unblock the rejected list: the wide
accumulator lost because single-buffering A stopped its DMA overlapping compute
-- which only matters if that overlap exists in the first place.

Note the recorded "deeper ObjectFifo buffering (depth 2/3/4/6) -- flat" result
predates the four-core kernel and is evidence *against* a simple depth problem,
so the first step is not to raise depths again but to find out where the
serialisation is: the MemTile hop that splits A four ways, bank conflicts
between the DMA's writes and the core's reads, or the `zero()` at the head of
each output group.


## Correction: the wide accumulator actually wins, by 24-35%

The rejection above is wrong, and the way it went wrong is worth recording.

It rested on a single measurement: 1808.4 us for an nt=2 dispatch against
2 x 853.6 = 1707.2 for the equivalent pair of nt=1 dispatches, i.e. 5.9%
slower. That agreed with the pre-existing note ("A tile reuse across N-tiles --
21% slower"), so it was accepted and written up without re-running. It was an
outlier. Repeated on an idle machine, the identical build measures:

```
2304x2304, same total work        768x9216, same total work
  nt=1 x2   1723.4 1729.0 1720.2    nt=1 x2   2251.4 2243.2
  nt=2      1340.4 1331.6 1297.6    nt=2      1655.2 1689.5
  -> 1.31x faster                   -> 1.35x faster
```

Three runs each, tightly clustered, and the nt=1 baseline in the same runs
matches what it measured during the rejection -- so the machine state was not
the difference. The 1808.4 us reading simply was not reproducible, and one
measurement that confirms a prior is exactly the one that needs repeating.

Why it wins is now clear, and it follows from the additive finding above rather
than contradicting it. Because DMA and compute do *not* overlap, bytes are a
first-class additive cost: halving the A stream removes its transfer time
outright. The earlier reasoning -- "half as many A bytes that do not overlap is
worse than twice as many that do" -- assumed an overlap that was later measured
not to exist.

The core-memory constraint is real: at nt=2 the only configurations that build
are A single-buffered (a=1, b=2) or B single-buffered (a=2, b=1). Measured,
a=1/b=2 is the better of the two (1311 us against 1455), so single-buffering A
costs nothing much when the DMA was never overlapping anyway.

Device time is roughly 45% of a prefill, so a 1.31-1.35x device speedup is
worth about 11% end to end -- the largest single item found since the four-core
kernel.

## What the AIE-ML architecture manual (AM020) settles

Everything above was derived by measurement and bisection. The manual confirms
some of it, eliminates one hypothesis outright, and puts a hard number on the
ceiling we are working against.

**Core data memory.** 64 KB in eight 8 KB banks, pairwise interleaved into four
16 KB banks from the programmer's view. Each bank is *single-ported*. Arbitration
is round-robin, one request per bank per cycle, and losers "are stalled for one
cycle and the hardware retries". So the tile DMA and the vector core genuinely do
contend -- but only when they touch the same bank.

**That hypothesis is dead.** Reading the assigned addresses out of
`input_with_addresses.mlir`, the allocator has already done the right thing. Per
core:

```
bank 0   a_cons_buff_1 (5120), in_b_cons_buff_1 (1024)
bank 1   c_buff_0     (16384)
bank 2   c_buff_1     (32768)
bank 3   a_cons_buff_0 (53248), in_b_cons_buff_0 (49152)
```

The ping-pong halves are in different banks, so while the core reads buff_0 from
bank 3 the DMA fills buff_1 in bank 0, and C alternates between banks 1 and 2.
There is nothing to win here.

**The core has two load units and one store unit** (AGUA, AGUB, AGUS), and the
vector unit does **256 int8 MACs per cycle**. At ~1.7 GHz that is 435 GMAC/s per
core against the 245 GMAC/s we measure -- 56% of peak, so there is real headroom
in the kernel itself.

**The shim is the wall, and we are already against it.** The array interface DMA
has "four independent channels, two MM2S (read from external memory) and two
S2MM... each channel can sustain 4 bytes per cycle". Two read channels at 4 B/cycle
is 8 B/cycle, or 13.6 GB/s at 1.7 GHz. Re-deriving the bandwidth from the
one-core/four-core pair -- correctly this time, accounting for the one-core
kernel replicating B, which the earlier arithmetic did not -- gives:

```
measured shim read bandwidth   13.5 GB/s
AM020 ceiling                  13.6 GB/s
```

A 1% match. **Both MM2S channels are saturated whenever the DMA runs.** No
scheduling change can make the bytes arrive faster; the only lever on DMA time is
moving fewer bytes, which is exactly what the wide accumulator does and why it
paid.

It also revises the earlier split of a 2304x2304 dispatch. The correct
decomposition is 445 us of DMA, 347 us of compute and 85 us of overhead, summing
to 877 against 862-879 measured -- and the same constants predict 1024x8192 to
within 0.2%.

**The open question is sharpened, not answered.** The DMA runs at the hardware
ceiling *while it runs*, and compute runs at 56% of peak, but they run one after
the other: 445 + 347 rather than max(445, 347). Overlapping them is still worth
about 1.6x on device time. Bank conflicts are eliminated, and buffer depth is
eliminated (2 -> 3 measured flat), which leaves the MemTile hop -- A is staged
there as 16 KB four-tile objects and split to the cores, and that is the one
structural element not yet ruled out.

Also confirmed: the shim has **16 shared buffer descriptors**, which is the
budget the `repeat_count` experiment ran out of at seven groups.

## The MemTile is eliminated too, and a better candidate appears

The one-core kernel feeds A straight from the shim to the core with no MemTile
hop at all. Decomposed with the corrected constants it is just as additive as
the four-core one, and the per-core compute rate is identical:

```
1 core   DMA  830 us + compute 1386 us + 85 = 2301.3   246 GMAC/s per core
4 cores  DMA  448 us + compute  346 us + 85 =  878.9   245 GMAC/s per core
```

So the serialisation does not need a MemTile. Banks, buffer depth and the
MemTile hop are all eliminated as causes.

The additive model was also confirmed independently by the wide accumulator:
halving A per unit work should save 5.31 MB at 13.5 GB/s = 393 us per
equivalent dispatch pair, and the measured saving is 413 us. Bytes really do
come off the clock one for one.

**A better candidate for the 56% compute rate.** The core has two load units,
and the MMUL reads A and B every cycle. The allocator puts them in the *same*
bank:

```
bank 3   in_a_cons_buff_0 (53248)   in_b_cons_buff_0 (49152)
bank 0   in_a_cons_buff_1 (5120)    in_b_cons_buff_1 (1024)
```

It has optimised for DMA-versus-core separation -- the ping-pong halves are in
different banks, which is right -- but AGUA and AGUB then contend on every
cycle, and AM020 is explicit that the loser is "stalled for one cycle". Two load
units serialised into one gives half the load bandwidth, and 245 of 435 GMAC/s
is 56%.

The layout is identical in the one-core kernel, which measures the same rate.
That is consistent rather than conclusive; the test is to place A and B in
different banks and see whether the compute term moves. With C occupying two
full banks (16 KB each) only two banks remain for the four 4 KB operand
buffers, so the placement to try is a0/b0 split across the two, with a1/b1
crossed over.

Worth up to 1.7x on the compute term, which is 40% of a dispatch.

### First attempt at separating A and B: inconclusive

`Worker(allocation_scheme=...)` is the only placement lever IRON exposes, with
two settings. Neither separates A from B:

```
bank-aware (default)        basic-sequential
  bank 3  a_buff_0            bank 2  a_buff_0
          b_buff_0                    a_buff_1
  bank 0  a_buff_1                    b_buff_0
          b_buff_1                    b_buff_1
  bank 1  c_buff_0            bank 0  c_buff_0
  bank 2  c_buff_1            bank 1  c_buff_1
```

`bank-aware` separates the ping-pong halves but keeps A and B together;
`basic-sequential` puts all four operand buffers in one bank, which is worse on
paper. They time the same: 855.9 us against 862-879.

That the sequential layout is not *worse* is itself mildly against the
hypothesis -- it adds DMA-versus-core contention on top and costs nothing --
but neither layout tests the actual question, because in both of them AGUA and
AGUB still contend. Answering it needs explicit addresses: the buffers carry
`address` and `mem_bank` attributes in `input_with_addresses.mlir`, so the test
is to rewrite those and compile from the edited MLIR rather than from IRON.

(Note: the stale `b_plain` kernel directory now fails test-gemm. That is not a
regression -- it predates the shim B replay and expects a replicated B stream,
which the host no longer produces. Synthesised kernels pass at nt=1 and nt=2.)

### How to force a placement, when someone picks this up

The pass that assigns addresses is `aie-assign-buffer-addresses{alloc-scheme=}`,
and `input_with_addresses.mlir` is its output -- 32 `aie.buffer` ops carrying
`address` and `mem_bank`. `aie.mlir`, the input, has none: the buffers do not
exist until `aie-objectFifo-stateful-transform` runs, which is why IRON has no
way to express placement and why the only lever is the alloc-scheme string.

So the experiment is to rewrite `input_with_addresses.mlir` -- putting
`a_cons_buff_0` and `in_b_cons_buff_0` in different 16 KB banks -- and resume
the pipeline after that pass. `aiecc` writes a repeater script on failure that
prints the full pass pipeline, which is where the remaining stages can be read
off. The buffers to move are 4 KB each and two banks are free of C, so a layout
with a0/b1 in one bank and a1/b0 in the other is expressible; that separates the
two load units on every cycle while leaving one DMA-versus-core collision per
bank, which is the trade worth measuring.

### Gate re-swept after the wide accumulator: 550 still right

```
             pp128            pp512
CPU          297.8            292.6
gate 400     258.0  0.87x     389.2  1.33x
gate 550     287.4  0.97x     394.8  1.35x
gate 700     310.3  1.04x     341.7  1.17x
gate 850     293.0  0.98x     289.2  0.99x
```

550 remains the best balance and stays the default. Worth noting that pp128
slipped from 1.04x to 0.97x when the wide accumulator landed, and the reason is
structural: a dispatch now covers 128 columns, so a 128-token prompt is a
*single* block and the software pipeline has nothing to overlap at all. The
cost model charges `n_blocks + 1` and therefore does price it -- nt=2 is charged
2 blocks against nt=1's 3 half-sized ones -- but evidently not heavily enough
to make it prefer nt=1 there.

The obvious refinement is to let the model know that the un-overlapped block is
a *whole* block when n_blocks is 1, rather than the marginal one it assumes.
Anyone tuning short-prompt behaviour should start there rather than with the
threshold, which is now well characterised at both ends.
