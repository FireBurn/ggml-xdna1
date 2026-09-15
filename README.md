# ggml-xdna1

A GGML backend for the AMD Ryzen AI **XDNA1 / AIE2** NPU, talking directly to
the upstream Linux `amdxdna` DRM driver via `/dev/accel/accel0`. No XRT.

Hardware: Ryzen 7040 (Phoenix) / 8040 (Hawk Point). Developed on a Ryzen 9 8945HS.

Every number below is reproducible with the command printed next to it, on the
machine it was measured on. Nothing here is estimated.

## Status

| | |
| :-- | :-- |
| Direct DRM UAPI driver (BO alloc, hwctx, PDI load, exec, fences) | working |
| AIE2 INT8 GEMM kernel with real K-accumulation | working, verified vs CPU |
| Multi-kernel registration, one CU per GEMM shape | working |
| Work split across all four NPU columns | working, 4.05x |
| Four core tiles per column, via the MemTile | working, 2.3x |
| B replayed by the shim, weights prefetched | working |
| GGML backend plugin (`libggml-xdna1.so`) | working, correct |
| `MUL_MAT` conformance vs the CPU reference | 365/365 |
| `MUL_MAT_ID` (MoE) conformance | 872/872 |
| Arbitrary M and K, by zero padding | working |
| Prefill speed vs llama.cpp's CPU backend | 1.04x (pp128) to 1.41x (pp512) |
| FSR4 v07 INT8 model passes 1-12 on four columns | bit-exact vs integer model, 122 ms a 1080p frame |
| GPU (780M) -> NPU hand-off mid-model, in place on the GPU's buffer | working |

**Gemma-4-E2B and Gemma-2-2B run end to end on the NPU and are faster than the
CPU backend at every prompt length measured** -- 1.25x on Gemma-4 and 1.41x on
Gemma-2 at pp512, and 1.04x even at pp128, which was 0.72x before the weight
prefetch. Generation is unchanged by design; see "Running a model".

Beyond LLMs, `TODO.md` records a 2x upscaler and the INT8 core of AMD's FSR4
running on the NPU, with GPU-in-the-loop hand-offs; no model data from FSR4
is in this repository.

## Running a model

Two things are needed beyond the shared object itself, and both are easy to miss
because failing to do them looks like the backend simply not existing.

**Raise `RLIMIT_MEMLOCK`.** The driver pins the 64 MB device heap, so with the
usual 8 MB limit every allocation fails with `mmap DEV_HEAP: Resource
temporarily unavailable` -- which survives a driver rebind and logs nothing, so
it reads as broken hardware. Check with `ulimit -l`; see Known issues.

**Pass `--device XDNA1 -ngl 0`** to anything except `llama-bench`. Out-of-tree
backends are only loaded by `ggml_backend_load_all()`, and `llama-bench` is the
only tool that calls it unconditionally -- for `llama-cli` and `llama-server`
the call is reached through device-list parsing, so without `--device` the
plugin is never opened and everything silently runs on the CPU at full CPU
speed. `-ngl 0` keeps the weights in system memory: this is an accelerator that
supplements the CPU, not an offload target, and it advertises only its 64 MB
device heap, so asking llama.cpp to place layers on it makes model loading fail.

```bash
export GGML_BACKEND_PATH=/path/to/libggml-xdna1.so
```

### Benchmark

```bash
llama-bench -m gemma-2-2b-it-Q4_K_M.gguf -p 512 -n 0 -r 3 -t 8
```

No `--device` needed. Measure on an idle machine -- every comparison in this
file was invalidated once by benchmarking through a package build, where the
CPU baseline itself had halved.

### One-shot generation

```bash
llama-cli -m gemma-2-2b-it-Q4_K_M.gguf --device XDNA1 -ngl 0 \
    -f prompt.txt -n 128 --temp 0 -c 4096 -t 8 -st
```

### Server

```bash
llama-server -m gemma-2-2b-it-Q4_K_M.gguf --device XDNA1 -ngl 0 \
    --host 127.0.0.1 --port 8080 -c 4096 -t 8
```

Verified working: a 522-token prompt served at 370 t/s against 286 t/s with the
backend absent. The first request is slower (269 t/s) because each weight is
quantised and packed on first use; that cost is paid once per process.

```bash
curl -s http://127.0.0.1:8080/completion -H 'Content-Type: application/json' \
  -d '{"prompt":"...","n_predict":64,"temperature":0}' | jq .timings
```

Confirm it is actually being used -- `[xdna1] ready:` on stderr at startup, and
`XDNA1_PROFILE=1` for a per-shape breakdown of what was offloaded and what was
declined. A silent absence of those lines means the plugin was never loaded, and
throughput will look like a normal CPU run rather than an error.

### What to expect

Prefill is faster; **generation is not, by design**. Decode is a single column
per step, far below `XDNA1_MIN_BATCH`, and the NPU reaches ~13.5 GB/s through the
shim against ~65 GB/s of DDR5 for the CPU, so it cannot win at any kernel
quality. Expect prompt processing around 1.2-1.35x and generation unchanged.

## Results

### Model

```bash
GGML_BACKEND_PATH=./build/lib/libggml-xdna1.so \
  llama-bench -m gemma-4-E2B-it-Q4_K_M.gguf -p 512 -n 0 -t 8 -r 3
```

Measure on an idle machine. Every comparison here was invalidated once by
benchmarking through a package build: the CPU baseline itself had halved, from
236 to 124 t/s, with the package at 91 C.

All measured on an idle machine, three repetitions, with a CPU run either side
of every NPU run so drift would show:

| model | prompt | CPU (8 threads) | XDNA1 | ratio |
| :-- | --: | --: | --: | --: |
| Gemma-2-2B | pp512 | 292.1 t/s | **410.7 t/s** | **1.41x** |
| Gemma-4-E2B | pp512 | 291.0 t/s | **362.5 t/s** | **1.25x** |
| Gemma-4-E2B | pp1024 | 282.6 t/s | **352.8 t/s** | **1.25x** |
| Gemma-4-E2B | pp128 | 291.0 t/s | **303.0 t/s** | **1.04x** |
| SmolLM2-135M | pp512 | 2825 t/s | 2977 t/s | 1.05x |

**These CPU baselines are ~25% higher than earlier revisions of this file
reported** (236 t/s for Gemma-2, 234 for Gemma-4). That is llama.cpp's CPU
backend getting faster, not a measurement error -- the NPU numbers rose too. Any
ratio quoted here is only meaningful against the baseline printed beside it.

SmolLM2 at 1.04x is the offload gate working rather than the NPU winning: at
135M parameters no shape is big enough to beat eight CPU cores, so the gate
declines all of them and the result is the CPU's own number. Before the gate the
same model measured 0.83x.

The ratio improves with prompt length because the block loop is
software-pipelined and a short prefill has too few blocks to overlap; the NPU
only pulls ahead once there are enough. **pp128 was 0.72x when this started and
is 1.04x now**, so every prompt length measured is a win.

Three things got it there. `supports_op` no longer varies its answer with batch
size -- see Known issues, that one was worth 34% on its own. The cost model
charges `n_blocks + 1` blocks rather than `n_blocks`, because the first block's
pack and upload hide behind nothing and the last block's output scaling has no
successor, which is the per-matmul cost a short prompt cannot amortise. And the
next matmul's weights are now uploaded while the current one is still on the
device, which removed that cost rather than merely pricing it.

The manual `clflush` duplicates the cache maintenance `SYNC_BO` already
performs, and skipping it is worth ~10%. It was opt-in while the only evidence
was a handful of clean benchmark runs -- three of those are not proof that a
coherency operation is redundant. It is the default now because the whole
conformance suite passes without it, 1245/1245, both `MUL_MAT` and
`MUL_MAT_ID`, across every quantisation type. `XDNA1_CLFLUSH=1` puts it back;
the escape hatch stays because if this is ever wrong on some other part the
failure mode is silent wrong answers rather than a crash.

Decode is deliberately left on the CPU: `supports_op()` rejects any matmul with
fewer than `XDNA1_MIN_BATCH` (default 64) columns. The NPU needs INT8 weights
(2.6 GB for a 2.6B model against 1.59 GB of Q4_K_M) and reaches ~13.5 GB/s
through the shim against ~65 GB/s of DDR5, so single-token decode cannot win
here at any kernel quality. That one is hardware, not engineering.

### Kernel

```bash
./build/bin/test-gemm kernels/gemm_<M>x<K>x<N> <M> <K> <N> 50
```

| M x K x N | MACs | us/dispatch | GMAC/s | correctness |
| :-- | --: | --: | --: | :-- |
| 64 x 512 x 64 | 2.10 M | 92.5 | 22.7 | PASS 0/4096 |
| 512 x 512 x 64 | 16.78 M | 185.3 | 90.5 | PASS 0/32768 |
| 1024 x 1024 x 64 | 67.11 M | 497.2 | 135.0 | PASS 0/65536 |
| 2304 x 2304 x 64 | 339.74 M | 2069.8 | 164.1 | PASS 0/147456 |
| 4096 x 64 x 64 | 16.78 M | 235.3 | 71.3 | PASS 0/262144 |

Fitting `t = overhead + bytes/BW + MACs/C` across those predicts every point to
within 6% over a 22x range of shapes:

| term | value |
| :-- | --: |
| fixed dispatch overhead | 85.3 us |
| shim DMA bandwidth (fit) | 19.1 GB/s |
| compute, one core tile | 242 GMAC/s |

The bandwidth term is a fit, not a measurement: it lumps reads and writes and
predates correcting for the one-core kernel's replicated B. Decomposing the
one-core/four-core pair properly gives **13.5 GB/s of shim read bandwidth**,
against a ceiling of 13.6 GB/s from AM020 -- see `docs/optimisations-tried.md`.
Use 13.5 when budgeting transfers.

### Where a prefill goes

`XDNA1_PROFILE=1` prints this. Per 128-token prefill at 4 contexts:

| phase | ms |
| :-- | --: |
| NPU dispatch | ~840 |
| B replication (host) | ~70 |
| output scaling | ~66 |
| activation quantisation | ~17 |

against ~547 ms for the whole prefill on the CPU. Weight dequantise-and-repack
is a further ~3.5 s, paid once at first use.

## Which models this helps

Anything unsupported falls back to the CPU backend through `supports_op`, so no
model is broken by installing this. But a fallback is not a win, and a shape the
NPU runs *slower* than the CPU is a regression that nothing downstream catches
-- `llama-bench` reports throughput, never which backend produced it. So the
backend predicts a rate for each shape and declines the ones it would lose.

Three things decide whether a shape is eligible at all:

1. **Size.** One dispatch's operands must fit the per-context device buffers
   (26 / 12 / 4 MiB for A, B and C). Vocabulary projections never fit.
2. **Shape.** M and K are zero-padded up to what the AIE2 template can express
   -- K to a multiple of 256, M to a multiple of `64 * cores`. Zero-padded rows
   and columns contribute nothing to an integer MAC, so the result is exact and
   the only cost is the wasted work, which the planner prices in.
3. **Batch.** Below `XDNA1_MIN_BATCH` (default 64) columns it stays on the CPU.
   Decode is *deliberately* excluded: the NPU needs INT8 weights and reaches
   ~13.5 GB/s through the shim against ~65 GB/s of DDR5, so single-token decode
   cannot win regardless of kernel quality.

Measured as a share of the multiply-accumulates one prefill performs -- which
is the thing that costs time, and is *not* the same as a share of parameters:

| model | offloadable | after the gate |
| :-- | --: | --: |
| Gemma-2-2B | 100% | 100% |
| Gemma-4-E2B | 100% | 96.8% |
| Qwen3.8-27B | 100% | 99.9% |
| gpt-oss-20B (MoE) | 100% | 97.3% |
| SmolLM2-135M | 100% | 0% |

**The hardware can now express every matmul these models perform.** The second
column is the gate declining small shapes it would lose on -- and for SmolLM2,
declining all of them, because at 135M parameters no shape is big enough for the
NPU to beat eight CPU cores. That is the intended answer, not a coverage gap.

Zero padding is what closed it, and it mattered enormously for models whose
hidden size is not a multiple of 256:

```
gpt-oss-20B    9.3% -> 100%      (K=2880)
SmolLM2-135M  25.0% -> 100%      (K=576)
```

Do not confuse any of this with a share of *parameters*, which is badly
misleading at the ends of the model -- Gemma-4 looks 41% covered by parameter
count because more than half its parameters are a 262144-row vocabulary table,
and that table is a `GET_ROWS` lookup, never a matmul at all. The LM head *is* a
matmul, but `ggml_get_rows` cuts the batch down to `n_outputs` before it
(`gemma2.cpp:116`), so in a prefill it runs on a single column and accounts for
roughly 0.01% of the work. Those two are the only tensors too large for one
dispatch, and offloading them would gain nothing.

`kernel/model_coverage.py` reports this for any GGUF without running a prefill.

What is *not* covered, and is not a weight: the attention matmuls (Q·Kᵀ and
·V) are 3-D, one batch per head, with both operands activations, so there is
nothing to cache and they are rejected by `supports_op`. They grow with the square of
context while the weight matmuls grow linearly, so on Gemma-2-2B they are 2.6%
of prefill MACs at 512 tokens, 9.7% at 2048 and 17.7% at 4096. That -- not the
vocabulary -- is the next real target.

One real cost remains: **the packed INT8 weight cache costs one byte per
parameter**, against roughly half that for Q4_K_M, so offloading a model roughly
doubles its resident footprint (Gemma-2-2B: 2733 MiB peak RSS on the CPU, 5058
MiB with the NPU). That is bounded, not unbounded -- see `XDNA1_CACHE_MB`.

## Environment variables

| | |
| :-- | :-- |
| `XDNA1_MIN_BATCH` | smallest `src1` column count to offload (default 64) |
| `XDNA1_CPU_GMACS` | CPU reference rate the offload gate compares against |
| `XDNA1_DERATE` | how much slower a backend dispatch is than the fitted kernel model (default 2.8) |
| `XDNA1_FORCE` | offload every eligible shape, ignoring the gate |
| `XDNA1_CACHE_MB` | hard ceiling on the packed weight cache |
| `XDNA1_CACHE_RESERVE_MB` | memory to leave free when sizing that ceiling (default 2048) |
| `XDNA1_CONTEXTS` | hardware contexts to open (default 4, one per column) |
| `XDNA1_CLFLUSH` | restore the manual clflush around DMA (off by default) |
| `XDNA1_HEAP_MB` | device heap size (default 64) |
| `XDNA1_PROFILE` | print where prefill time goes, and every planning decision |

## Using all four columns

NPU1 has four columns. The way to use them is **four hardware contexts driven
from four threads**. Commands serialise within a context but the firmware
partitions spatially across contexts:

| | wall per round | per GEMM |
| :-- | --: | --: |
| 1 context | 216.4 us | 216.4 us |
| 2 contexts | 222.6 us | 111.3 us |
| 4 contexts | 213.8 us | 53.4 us |

That is 4.05x, and it holds for DMA-heavy shapes too (a 5.1 MB/dispatch GEMM
scales 4.0x), so contexts do not contend for bandwidth. Submitting several
commands to *one* context does not help -- four took 1030 us against 214 us for
one, i.e. fully serialised.

`XDNA1_CONTEXTS` sets the count (default 4). The backend shards each matmul's M
across contexts, which needs a kernel for the per-shard M; `shard_count()`
picks the largest split it has kernels for and falls back to 1.

A multi-worker *kernel* does not work: it hangs the NPU (see Known issues).

## Building

### Kernels

Nothing to build. GEMM kernels are synthesised in-process by patching a
built-in AIE2 template (`src/xdna1-template.h`), so a deployment is one shared
object plus `/dev/accel/accel0` -- no mlir-aie, no XRT, no kernel directory, no
per-shape build step. `ldd` on the plugin shows only libstdc++, libm, libgcc
and libc.

`kernel/gen_gemm.py` and `kernel/make_template.py` remain for regenerating the
templates themselves, which needs mlir-aie; see
[docs/kernel-generation.md](docs/kernel-generation.md).

**A hardware context takes at most 32 compute units**, so the backend caps the
number of distinct shapes it will register. Exceeding it used to make
`CONFIG_HWCTX` fail and the backend disable itself while llama.cpp quietly ran
on the CPU.

### Host code

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/bin/test-gemm kernels/gemm_2304x2304x64 2304 2304 64
```

For the ggml plugin, point at a ggml source tree:

```bash
cmake -B build -DGGML_SOURCE_DIR=/path/to/llama.cpp/ggml
```

The plugin tracks the current `ggml_backend_i` / `ggml_backend_buffer_i` layout,
so it needs a recent ggml: it does not compile against a tree from mid-2025
(`too many initializers for 'ggml_backend_i'`). Developed against llama.cpp
`169e4a7ff`. Only `ggml-backend-impl.h` forces a source tree rather than
installed headers.

Load it as a plugin -- see "Running a model" for the `--device` requirement
that applies to everything except `llama-bench`:

```bash
GGML_BACKEND_PATH=/path/to/libggml-xdna1.so llama-bench -m model.gguf -p 512
```

Correctness is checked with llama.cpp's own conformance harness:

```bash
GGML_BACKEND_PATH=... XDNA1_FORCE=1 XDNA1_MIN_BATCH=1 \
  test-backend-ops test -b xdna1
```

Gemma-4 needs a llama.cpp new enough to know the `gemma4` architecture.

## Kernel design

`kernel/gen_gemm.py` emits an mlir-aie (IRON) design. The core tile is fixed at
64x64x64 so the working set fits AIE2's 64 KB core data memory (A 4 KB + B 4 KB
+ C 16 KB, double buffered = 48 KB). Problem size is carried by looping in the
core, not by growing the tile:

```python
for _ in range_(out_tiles):          # M/64 * N/64
    elem_c = c_out.acquire(1); zero_fn(elem_c)
    for _ in range_(n_kt):           # K/64 -- the accumulation loop
        ea = a_in.acquire(1); eb = b_in.acquire(1)
        mm_fn(ea, eb, elem_c)        # mm() is C += A*B
        a_in.release(1); b_in.release(1)
    c_out.release(1)
```

The host pre-packs A and B into the (4,8,8) MMUL micro-tile order the core
expects, so every shim DMA is a flat contiguous stream. Expressing that layout
as a shim access pattern instead would need more descriptor dimensions than the
hardware has, which is what made earlier attempts crash in resource allocation.

## What has been tried and rejected

Five attempts to close the gap, all implemented, all verified correct, none
faster. Details and numbers in [docs/optimisations-tried.md](docs/optimisations-tried.md):

1. **Stage B in the MemTile** (`repeat_count` via `forward()`) -- 25% slower
   while moving 6x less B data.
2. **Chunk M** so staging is legal -- the extra submits and weight uploads cost
   more than staging saves.
3. **Reuse each A tile across N-tiles** (wide accumulator) -- 21% slower while
   reading half the weights.
4. **Deeper ObjectFifo buffering** (depth 2/3/4/6) -- flat, all within noise.
5. **Spinning shard pool** instead of a condition variable -- 6% slower;
   spinning threads take cores llama.cpp needs for the rest of the graph.

Reducing bytes has been measured three times and never paid; increasing overlap
has been measured twice and never paid. One real cost was found and quantified:
**selecting a different compute unit between dispatches costs ~97 us**, about a
quarter of a dispatch, and the backend switches once per matmul (~31 ms per
prefill). That is worth knowing but is a fifth of the gap. **There is a 2.8x
that none of it explains**: the fitted cost model predicts 274 ms of NPU time per 128-token
prefill and the measurement is ~764 ms, with submit+wait alone 1.8x the
prediction for the same work. Explaining why a dispatch issued from the backend
is slower than the identical dispatch issued from `test-gemm` is the next
useful question; more dataflow work before that is guesswork.

Two host-side things that *did* work, for contrast:

* Hand-vectorising the INT8 quantisers with AVX-512: activation quantisation
  440 ms -> 17 ms. `std::lround` plus a clamp does not auto-vectorise.
* Reordering the output loop so writes are sequential rather than striding by M
  floats: 316 ms -> 100 ms.

And one that made things dramatically worse: **OpenMP on the packing and output
loops made prefill four times slower** (94 -> 18 t/s). Those loops run tens to a
hundred iterations and are called thousands of times, so fork/join dominates.

Also established and not worth retrying: weights cannot be made device-resident
(`CREATE_BO` on a DEV_HEAP above 64 MB fails with `ENOSPC`, against ~900 MB of
packed weights), and caching quantised activations across matmuls gains nothing
(Q/K/V share an input mathematically, but each matmul's `src1` is a distinct
tensor because the norms between them run on the CPU).

## Known issues

### Multi-worker kernels hang the NPU

`gen_gemm.py --cores N` compiles and runs, but the dispatch never completes:
the mailbox drops to a bad state and the driver's timeout detection resets the
device about two seconds later.

```
amdxdna: xdna_mailbox: Channel in bad state, work aborted
amdxdna: [drm] *ERROR* aie2_tdr_detect: TDR timeout detected
```

Workers 0 and 2 finish their DMAs before the hang; 1 and 3 never start. The
firmware still reports ERT state `COMPLETED` and signals its fence, so neither
`wait_gemm_seq()` nor `command_completed()` notices -- only a CPU reference
does. Treat a passing fence as "the command was consumed", never as "the work
ran".

Established: the instruction stream is complete (12 `DDR_PATCH` ops for 4
workers, all patched to distinct per-column BD registers); each worker's
section ends in a `SYNC` on its own column's completion token; the failure is
deterministic across repeated dispatches; and a *single* worker runs correctly
on any column, which rules out column addressing. Use hardware contexts
instead.

### Do not exceed 16 tiles in `CREATE_HWCTX`

Requesting 24 or 32 makes it fail with `EINVAL` and leaves the NPU firmware
unable to allocate any further context, including for previously working
kernels. Recovery needs a driver rebind:

```bash
sudo sh -c 'echo 0000:c6:00.1 > /sys/bus/pci/drivers/amdxdna/unbind'
sudo sh -c 'echo 0000:c6:00.1 > /sys/bus/pci/drivers/amdxdna/bind'
```

### `RLIMIT_MEMLOCK` looks exactly like a wedged NPU

The driver pins the 64 MB device heap, so if `ulimit -l` is below that every
allocation fails:

```
[ggml-xdna] Failed to mmap DEV_HEAP: Resource temporarily unavailable
```

That is `EAGAIN`, it survives a driver rebind, and `dmesg` shows nothing new --
so it reads as a hung device. It is not. Check `ulimit -l` first; the same
binary run under `sudo` works immediately, which is the quickest way to tell the
two apart.

On this machine `/etc/security/limits.d/99-npu.conf` sets memlock unlimited but
PipeWire's `20-pw-defaults.conf` sets `* - memlock 8192`, and 8 MB is what
`pam_limits` leaves in place -- `/proc/self/limits` shows 8388608 for both soft
and hard, so it cannot be raised from inside the session either.

```bash
ulimit -l                      # 8192 means this will fail
sudo prlimit --memlock=unlimited --pid $$    # or fix limits.d and log in again
```

### `supports_op` must not depend on batch size

llama.cpp reserves its scheduler at `n_ubatch` and allocates against the split
that produces. If a shape is accepted at reservation (N=512) and declined when
the real graph runs (N=128), the scheduler disagrees with its own allocation,
and the cost is severe and silent:

```
Gemma-4-E2B pp128, context reserved for 512, nothing offloaded either way
  answer varies with N     196.5 t/s
  answer consistent        299.0 t/s      (CPU: 301.8)
```

A 34% loss with every profile counter reading zero -- no work reached the
device in either case. Anything that makes `supports_op` a function of more
than the op itself is a trap of this shape. The offload gate is inherently
batch-size dependent, so it latches the largest batch each shape has been asked
about; the reservation pass comes first and carries the maximum, which pins the
answer from the first query.

### INT8 leaves little headroom on tiny outputs

The whole suite passes:

```
GGML_BACKEND_PATH=... XDNA1_FORCE=1 XDNA1_MIN_BATCH=1 test-backend-ops test -b xdna1
  1245/1245 tests passed      (365 MUL_MAT, 872 MUL_MAT_ID)
```

but `MUL_MAT(f32,f32,m=1,n=1,k=2048)` sits close to the 5e-4 tolerance -- a
single 2048-element dot product, INT8 on both operands, with no other outputs
for the error metric to average over. It has measured 0.0027 on one packing
choice and inside tolerance on another. Nothing in normal use reaches it:
`XDNA1_MIN_BATCH` and the offload gate both exclude a 1x1 output, which is why
the suite needs both overridden to run at all.

Note the suite also needs `supports_op` to answer true for `GGML_OP_NONE` and
the view ops, as every upstream backend does: it asks about *every tensor in
the context*, not just the op under test, so answering false makes it skip
every case and report OK. That is what previously made this backend look
untestable.

## Synthesising kernels instead of compiling them

The per-shape mlir-aie generator needed an install and a couple of minutes per
shape. It is gone from the runtime path. Every single-core instruction stream is
420 bytes with an identical op sequence and only **6 differing bytes** -- three
`uint16` DMA lengths in KiB -- and the core's two loop bounds are plain
immediates in the PDI. So one template blob plus five patched integers covers
every shape the hardware can express, and `src/xdna1-kernel.cpp` does it in
about seventy lines. See [docs/kernel-generation.md](docs/kernel-generation.md)
for how the offsets were found and verified.

## License

MIT. See [LICENSE](LICENSE).
