# ggml-xdna1

A GGML backend for the AMD Ryzen AI **XDNA1 / AIE2** NPU, talking directly to the
upstream Linux `amdxdna` DRM driver via `/dev/accel/accel0`. No XRT userspace.

Hardware: Ryzen 7040 (Phoenix) / 8040 (Hawk Point). Developed on a Ryzen 9 8945HS.

## Status

| Component | State |
| :-- | :-- |
| Direct DRM UAPI driver (BO alloc, hwctx, PDI load, exec, timeline fences) | working |
| AIE2 INT8 GEMM kernel with real K-accumulation | working, verified vs CPU |
| Host tiling / packing layer | working, verified vs CPU |
| `test-gemm` correctness + throughput harness | working |
| Multi-kernel registration (one CU per GEMM shape) | working |
| GGML backend plugin (`libggml-xdna1.so`) | working, correct, slower than CPU |

Every number below is reproducible with the command printed next to it. Nothing
in this README is estimated.

## Measured kernel performance

Single AIE2 column, one core tile, INT8 x INT8 -> INT32.

```
$ ./build/bin/test-gemm kernels/gemm_<M>x<K>x<N> <M> <K> <N> 50
```

| M x K x N | MACs | us/dispatch | GMAC/s | DMA GB/s | correctness |
| :-- | --: | --: | --: | --: | :-- |
| 64 x 512 x 64 | 2.10 M | 92.5 | 22.7 | 0.89 | PASS 0/4096 |
| 512 x 512 x 64 | 16.78 M | 185.3 | 90.5 | 3.54 | PASS 0/32768 |
| 1024 x 1024 x 64 | 67.11 M | 497.2 | 135.0 | 4.75 | PASS 0/65536 |
| 2304 x 2304 x 64 | 339.74 M | 2069.8 | 164.1 | 5.41 | PASS 0/147456 |
| 4096 x 64 x 64 | 16.78 M | 235.3 | 71.3 | 6.69 | PASS 0/262144 |

The last two rows are the interesting pair: identical MAC counts, 2.4x the
bytes, but only 1.26x the time -- so this is not DMA-bound. Fitting
`t = overhead + bytes/BW + MACs/C` across all five shapes gives

| term | value |
| :-- | --: |
| fixed dispatch overhead | 85.3 us |
| shim DMA bandwidth | 19.1 GB/s |
| compute, one core tile | 242 GMAC/s |

which predicts every measured point above to within 6% over a 22x range of
shapes. At the 2304 shape the 2070 us splits as 85 us overhead, 585 us DMA and
1401 us compute -- **compute-bound, on one of the 20 core tiles this device
has.** The `GMAC/s` column in the table is the end-to-end rate including
overhead and DMA, which is why it reads lower than 242.

## Honest assessment: what this can and cannot beat

The relevant baseline is llama.cpp's CPU backend on the same machine:

```
$ llama-bench -m gemma-2-2b-it-Q4_K_M.gguf -p 64 -n 64 -t 8
| gemma2 2B Q4_K_M | pp64 | 198.49 t/s |   <- 408 GMAC/s
| gemma2 2B Q4_K_M | tg64 |  26.09 t/s |
```

**Token generation (decode) is not winnable on this hardware.** Decode is
memory-bandwidth bound, and the NPU is on the wrong side of two ratios at once:

* it needs INT8 weights -- 2.6 GB for a 2.6B model, against 1.59 GB of Q4_K_M
  that the CPU reads;
* it reaches ~19 GB/s through the shim, against ~65 GB/s of DDR5 available to
  the CPU.

Streaming 2.61 GB at 19.1 GB/s is ~136 ms per token, i.e. ~7.3 t/s against the
CPU's 26.09 t/s. More cores do not help -- this is a bandwidth wall, not a
compute one. **This backend should leave decode on the CPU.**

**Prefill and batched decode are winnable.** They are compute-bound and reuse
each weight across many tokens, and compute is exactly where the headroom is:
one core tile does 242 GMAC/s against the CPU's 408 GMAC/s, and an AIE2 column
has 4 core tiles (the npu1 device has 5 columns). Four tiles at perfect scaling
would be ~970 GMAC/s, ~2.4x the CPU. That multi-core kernel is not yet built,
so this is a projection from the measured single-tile rate, not a result.

## Running a model

Gemma-4-E2B runs end to end on the NPU and produces **token-for-token
identical output to the CPU backend** at `--temp 0`:

```bash
XDNA1_KERNELS=/path/to/kernels \
GGML_BACKEND_PATH=/path/to/libggml-xdna1.so \
llama-cli -m gemma-4-E2B-it-Q4_K_M.gguf -f prompt.txt -n 60 --temp 0 -t 8
```

Measured on Ryzen 9 8945HS, `llama-bench -p 128 -n 0 -t 8 -r 2`:

| backend | pp128 |
| :-- | --: |
| CPU | 225.62 t/s |
| XDNA1 (4 contexts) | 111.68 t/s |

**The NPU is currently 0.50x the CPU on prefill**, with every one of the
model's twelve GEMM shapes offloaded. It is correct, not fast.
Set `XDNA1_PROFILE=1` to see where the time goes; per 128-token prefill it is
roughly 532 ms NPU dispatch against 422 ms of host quantisation, packing and
copying, plus a one-time ~3 s to dequantise and repack every weight at first
use. The NPU averages ~150 GMAC/s across the six Gemma-4 shapes:

| kernel M x K | us/dispatch | GMAC/s |
| :-- | --: | --: |
| 1536 x 256 | 242.1 | 103.9 |
| 256 x 1536 | 233.6 | 107.7 |
| 2048 x 1536 | 1432.9 | 140.5 |
| 6144 x 1536 | 3601.1 | 167.7 |
| 1536 x 2048 | 1246.7 | 161.5 |
| 1536 x 6144 | 3553.5 | 170.0 |

Where the time goes per 128-token prefill (`XDNA1_PROFILE=1`), after
vectorising the quantisers:

| phase | ms |
| :-- | --: |
| NPU dispatch | 545 |
| B replication (host memcpy) | 247 |
| weight upload | 134 |
| output scaling | 99 |
| activation quantisation | 17 |

against 567 ms for the whole thing on the CPU. Two notes on that table:

* Activation quantisation was 440 ms before hand-vectorising it. `std::lround`
  plus a clamp does not auto-vectorise, and this runs over ~90 M elements per
  prefill; AVX-512 took it to 17 ms.
* **B replication is the next target, and it is a kernel problem.** The core
  wants a B tile on every (mt, nt, kt) step, so the host writes M*K bytes of B
  when only K*64 are distinct. That costs both the 247 ms memcpy and half the
  NPU's DMA.

IRON can do it, and it was implemented and measured: `ObjectFifo(...,
repeat_count=n)` replays a descriptor from the MemTile without re-reading DDR,
reached via `handle.forward()` because `repeat_count` is rejected on shim
tiles. Staging the K column as one large object (not K/64 small ones) keeps it
inside the MemTile DMA's BD budget; the real limit is the kernel's M, since
`repeat_count = M/64` exhausts the 24 BD IDs per channel at `M/64 = 12`.

**It is 25% slower.** On 384x2048x64, staged runs 474 us against 379 us
non-staged, while moving 6x less B data. The MemTile replay costs more latency
than the DDR traffic it saves. End-to-end that was 104.6 t/s against 113.2 t/s.

The capability is kept behind `XDNA1_STAGE_B=1` in the generator and defaults
off, since a deeper MemTile buffer or a different core loop could change the
trade. Chunking M to make staging legal is separately a loss: it costs a fixed
~85 us submit plus a weight upload per chunk, so `pick_kernel()` minimises
chunk count first and only lets staging break ties.

### The ceiling with this dataflow

The NPU half alone is 544 ms against 567 ms for the CPU's *entire* prefill. So
even driving every host cost to zero would only reach parity: this kernel
cannot beat llama.cpp's CPU backend at prefill, and no amount of host tuning
changes that.

The reason is bytes, not arithmetic. Four columns give ~968 GMAC/s against the
CPU's measured ~416 GMAC/s, so the NPU has 2.3x the compute. But the design
streams **both** operands as `M*K*N/64` bytes each -- ~4956 MB per 128-token
prefill -- where the CPU reads its Q4_K weights once, ~1.5 GB. That is 3.3x the
traffic over a path that is ~3.4x slower.

Two changes would fix it, and they are the same piece of work:

1. **B resident in the MemTile.** `M*K` bytes of B are streamed when only
   `K*64` are distinct. Halves the traffic.
2. **A reused across N-tiles.** The core reloads each A tile once per N-tile,
   so a 128-token prefill streams the weights twice and a 512-token prefill
   eight times. Requires holding C for every N-tile in core memory
   (`nt * 16 KB`), which bounds how far it goes.

Together those take ~4956 MB to ~1239 MB, putting the NPU half near 180 ms.
With the host costs below, that clears the CPU comfortably. Until then the
honest position is that this backend is correct and roughly half CPU speed.

Contexts do **not** contend for DMA, which was worth checking: a 5.1 MB/dispatch
GEMM still scales 4.0x across four contexts (962 us wall for one, 961 us for
four). The sub-linear scaling in the full model is host work sitting inside the
dispatch phase, not the NPU.

### Host costs, for when the dataflow is fixed

| | NPU | host | pp128 |
| :-- | --: | --: | --: |
| today | 532 ms | 422 ms | 94 t/s |
| with 4 core tiles | 133 ms | 422 ms | 154 t/s |
| with 4 core tiles + host halved | 133 ms | 211 ms | 265 t/s |

The CPU is 194 t/s, so multi-core alone still loses. See the multi-core known
issue below for why that half is currently blocked.

Three host-side findings worth recording, since two of them are the opposite of
what the shapes suggest:

* **Do not use OpenMP here.** Parallelising the packing and output loops made
  prefill *four times slower* (94 -> 18 t/s): the loops run tens to a hundred
  iterations and are called thousands of times, so fork/join dominates.
* The output loop was writing `dst[n*M + m]`, striding by M floats per element.
  Swapping the loop order to make those writes sequential took it from 316 ms
  to 100 ms on its own.
* Caching quantised activations across matmuls does nothing. Q/K/V do share an
  input mathematically, but each matmul's `src1` is a distinct tensor because
  the norms between them run on the CPU and produce new nodes.

Device-heap residency for weights is not possible: `CREATE_BO` on a DEV_HEAP
larger than 64 MB fails with `ENOSPC`, against ~900 MB of packed weights.

Decode is deliberately left on the CPU: `supports_op()` rejects any matmul with
fewer than `XDNA1_MIN_BATCH` (default 64) columns.

### Building kernels for a different model

A kernel is compiled per GEMM shape. Find the shapes a model needs from its
weight tensors -- for a `MUL_MAT`, `M = ne1` and `K = ne0` of the weight -- and
build one kernel per distinct pair. Gemma-4-E2B needs six:

```bash
SHAPES="1536,256,64 256,1536,64 2048,1536,64 6144,1536,64 1536,2048,64 1536,6144,64" \
  ./kernel/build_kernels.sh
```

All of them are registered as separate compute units on one hardware context
and selected per dispatch through the command's CU mask.

## Building

### Kernels (needs mlir-aie)

```bash
MLIR_AIE_VENV=/path/to/venv-with-mlir_aie ./kernel/build_kernels.sh
```

Kernels land in `kernels/gemm_<M>x<K>x<N>/` as `main.pdi` + `insts.bin`.

### Host code

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/bin/test-gemm kernels/gemm_2304x2304x64 2304 2304 64
```

To also build the ggml plugin, point at a ggml source tree:

```bash
cmake -B build -DGGML_SOURCE_DIR=/path/to/llama.cpp/ggml
```

## Kernel design

`kernel/gen_gemm.py` emits an mlir-aie (IRON) design. The core tile is fixed at
64x64x64 so the working set fits AIE2's 64 KB core data memory (A 4 KB + B 4 KB
+ C 16 KB, double buffered = 48 KB). Problem size is carried by looping in the
core, not by growing the tile:

```python
for _ in range_(out_tiles):          # M/64 * N/64
    elem_c = c_out.acquire(1); zero_fn(elem_c)
    for _ in range_(n_kt):           # K/64  -- the accumulation loop
        ea = a_in.acquire(1); eb = b_in.acquire(1)
        mm_fn(ea, eb, elem_c)        # mm() is C += A*B
        a_in.release(1); b_in.release(1)
    c_out.release(1)
```

The host pre-packs A and B into the (4,8,8) MMUL micro-tile order the core
expects, so every shim DMA is a flat contiguous stream. Expressing that layout
as a shim access pattern instead would need more descriptor dimensions than the
hardware has.

## Note on earlier revisions

The kernels this project previously shipped (`layer576`, `layer1536`) declared
K=576 but their generated core body had no K-accumulation loop -- one `acquire`,
one `matmul`, no loop -- so they reduced over only the first 64 elements of K
and discarded 8/9ths of the data they streamed. Any result with K > 64 was
wrong. The old correctness test only ever covered 64x64x64, the single shape
where the missing loop does not matter, so this went unnoticed.

Earlier published benchmark tables measured a fixed-shape dispatch loop against
a hardcoded baseline and reported the result as model tokens/sec. Those numbers
were withdrawn; the tables above replace them.

## License

MIT. See [LICENSE](LICENSE).

## Using more than one core tile

NPU1 has four columns. The way to use them is **four hardware contexts driven
from four threads**, not a multi-worker kernel. Commands serialise within a
context but the firmware partitions spatially across contexts, so N contexts
run N GEMMs genuinely in parallel. Measured on one 576x576x64 GEMM:

| | wall per round | per GEMM |
| :-- | --: | --: |
| 1 context | 216.4 us | 216.4 us |
| 2 contexts | 222.6 us | 111.3 us |
| 4 contexts | 213.8 us | 53.4 us |

That is 4.05x, and it uses only the single-worker kernels that are known good.
Submitting several commands to *one* context does not help -- four commands
took 1030 us against 214 us for one, i.e. serialised.

The backend shards each matmul's M dimension across contexts, which needs a
kernel for the per-shard M as well as the full M; `shard_count()` picks the
largest split it has kernels for and falls back to 1. `XDNA1_CONTEXTS` sets the
count (default 4). On Gemma-4-E2B prefill:

| contexts | pp128 |
| --: | --: |
| 1 | 47.3 t/s |
| 2 | 60.4 t/s |
| 4 | 83.2 t/s |

## Known issue: multi-core kernels

`gen_gemm.py --cores N` compiles and runs, but only some workers produce
output. **Use multiple hardware contexts instead (above); this path is a dead
end and is kept only because the diagnosis is worth having.** With `--cores 4` (one worker pinned per column) workers 0 and 2 write
correct results and workers 1 and 3 never write at all:

```
$ tilechk kernels/gemm_2304x2304x64_c4 4 4
.........|w0 PPPPPPPPP|w1 .........|w2 PPPPPPPPP|w3
  . = correct   x = wrong   P = never written (still poison)
```

**A multi-core dispatch hangs the NPU.** The command never completes, the
mailbox drops to a bad state and the driver's timeout-detection resets the
device about two seconds later:

```
amdxdna: xdna_mailbox.112: Unexpected ret -22, disable irq
amdxdna: xdna_mailbox.112: Channel in bad state, work aborted
amdxdna: [drm] *ERROR* aie2_tdr_detect: TDR timeout detected
```

Workers 0 and 2 finish their DMAs before the hang; 1 and 3 never start. The
firmware nevertheless reports ERT state `COMPLETED` and the timeline fence
signals normally, so neither `wait_gemm_seq()` nor `command_completed()`
detects it -- only comparing against a CPU reference does. Treat a passing
fence as "the command was consumed", never as "the work ran".

The behaviour is deterministic and unaffected by repeated dispatches, so it is
not a fence or timing problem. What is established so far:

* The instruction stream is complete and well-formed: 12 `DDR_PATCH` ops for
  4 workers, and the driver patches all 12 to distinct per-column BD registers
  (columns 0/1/2/3 at `0x1d004`, `0x201d004`, `0x401d004`, `0x601d004`).
* Each worker's section is terminated by a `SYNC` op that blocks on a DMA
  completion token for its own column.
* It is not a fixed set of physical columns: column 2 works with `--cores 4`
  but not with `--cores 2 --col-stride 2`.

The likely cause is that the minimal `ERT_START_NPU` command this driver builds
does not carry the per-column completion-token accounting that XRT's does, so
the firmware stops consuming the stream at a `SYNC` it cannot satisfy. Until
that is implemented, use single-core kernels.

**Do not raise the hardware-context tile count above 16.** Requesting 24 or 32
makes `CREATE_HWCTX` fail with `EINVAL` and leaves the NPU firmware unable to
allocate any further context (`aie2_alloc_resource: Allocate AIE resource
failed`), including for previously working single-core kernels. Recovery needs
a driver rebind:

```bash
sudo sh -c 'echo 0000:c6:00.1 > /sys/bus/pci/drivers/amdxdna/unbind'
sudo sh -c 'echo 0000:c6:00.1 > /sys/bus/pci/drivers/amdxdna/bind'
```
