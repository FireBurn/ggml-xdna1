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
| GGML backend plugin (`libggml-xdna1.so`) | working, correct |
| Prefill speed vs llama.cpp's CPU backend | 0.61x (pp128) to 0.83x (pp512+) |

**Gemma-4-E2B runs end to end on the NPU and produces output token-for-token
identical to the CPU backend at `--temp 0`, at 0.61x to 0.83x of CPU prefill
depending on prompt length.** It is a correct foundation that is still slower
than the CPU, with the remaining gap measured and attributed rather than
guessed at.

## Results

### Model

```bash
XDNA1_KERNELS=./kernels-g4 GGML_BACKEND_PATH=./build/lib/libggml-xdna1.so \
  llama-bench -m gemma-4-E2B-it-Q4_K_M.gguf -p 128 -n 0 -t 8 -r 2
```

| prompt | CPU (8 threads) | XDNA1 | ratio |
| --: | --: | --: | --: |
| pp128 | 217 - 241 t/s | 147 - 149 t/s | ~0.65x |
| pp256 | 219 - 248 t/s | 175 t/s | ~0.75x |
| pp512 | 226 - 236 t/s | 204 t/s | ~0.88x |
| pp1024 | 232 t/s | 192 t/s | 0.83x |

The CPU baseline moves 10% run to run with thermal state, so ranges are given
where several runs disagree. NPU figures use `XDNA1_NO_CLFLUSH=1`; without it
pp128 is ~134 t/s.

The ratio improves with prompt length because the block loop is
software-pipelined and a short prefill has too few blocks to overlap. It
plateaus near 0.85x -- the NPU does not reach parity with llama.cpp's CPU
backend on this hardware.

### Would using both at once close it?

When the NPU runs a matmul the CPU idles, and vice versa, so splitting each
matmul between them is the obvious remaining idea. It was costed rather than
built:

| | GMAC/s |
| :-- | --: |
| NPU, 4 contexts, pp512 | ~690 |
| hand-written AVX-512 INT8 GEMM, 4 threads | 157 |
| llama.cpp's own CPU backend (Q4_K, 8 threads) | ~416 |

Adding the CPU would be worth roughly +23%, taking pp512 from ~204 to ~250 t/s
against a CPU-only 226-236. So it would edge ahead -- but those four threads
come out of the eight llama.cpp uses for every other operator in the graph, and
a hand-written INT8 GEMM is about half as fast per core as the Q4_K kernel it
would displace. The margin is thin enough that it is a judgement call rather
than an obvious win, and it is not implemented.

`XDNA1_NO_CLFLUSH=1` skips a manual `clflush` that duplicates the driver's own
`SYNC_BO` cache maintenance. It is worth 15% and has passed every correctness
check here, but it is opt-in: three clean runs are not proof that a coherency
operation is redundant, and the failure mode is silent wrong answers.

Decode is deliberately left on the CPU: `supports_op()` rejects any matmul with
fewer than `XDNA1_MIN_BATCH` (default 64) columns. The NPU needs INT8 weights
(2.6 GB for a 2.6B model against 1.59 GB of Q4_K_M) and reaches ~19 GB/s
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
| shim DMA bandwidth | 19.1 GB/s |
| compute, one core tile | 242 GMAC/s |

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

### Kernels (needs mlir-aie)

```bash
MLIR_AIE_VENV=/path/to/venv-with-mlir_aie ./kernel/build_kernels.sh
```

For a specific model, ask which shapes it needs:

```bash
python3 kernel/shapes_for_model.py model.gguf     # prints a SHAPES line
SHAPES="$(python3 kernel/shapes_for_model.py model.gguf)" ./kernel/build_kernels.sh
```

A weight is offloadable when M and K are both multiples of 64 and all three
operands fit the 64 MB device heap together (`2*M*K + M*64*4`). Vocabulary
projections normally fail the second test and stay on the CPU. Coverage of the
models to hand:

```
SmolLM2-135M    4 kernels cover 210/211 weight tensors
gemma-2-2b      5 kernels cover 182/183
gemma-4-E2B    12 kernels cover 316/318
```

**A hardware context takes at most 32 compute units**, so keep the kernel
directory trimmed to the shapes one model needs. Exceeding it used to make
`CONFIG_HWCTX` fail and the backend disable itself while llama.cpp quietly ran
on the CPU; that is now capped with a warning.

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

### `test-backend-ops` cannot validate this backend

Every one of its `MUL_MAT` cases uses `n=1` or dimensions that are not
multiples of 64, so zero tests run and it reports OK. Correctness here is
established by `tests/test-gemm` against a CPU reference, and by checking that
greedy generation matches the CPU backend token for token.

## Replacing the Python kernel generator with C

The per-shape generator needs an mlir-aie install and a couple of minutes per
shape. It can be almost entirely removed: every single-core instruction stream
is 420 bytes with an identical op sequence and only **6 differing bytes** --
three `uint16` DMA lengths in KiB -- and IRON's `ScratchpadParameter` can make
the core's loop bounds runtime values so one PDI serves every shape. See
[docs/kernel-generation.md](docs/kernel-generation.md).

## License

MIT. See [LICENSE](LICENSE).
