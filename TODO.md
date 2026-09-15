# NPU upscaler on Hawk Point: corrected plan

The idea: the 780M renders at 1080p, the XDNA1 NPU upscales, the 780M displays.
The original note (a pasted chat answer) got the plumbing broadly right and the
feasibility wrong. What follows has been checked against `/usr/src/linux` (the
running kernel's tree) and this repo's own measurements.

## What holds

- **amdxdna imports dma-bufs.** `CREATE_BO` with `type = AMDXDNA_BO_SHARE` and
  `vaddr` pointing at `struct amdxdna_drm_va_tbl { dmabuf_fd, num_entries = 0 }`
  goes through `amdxdna_gem_create_ubuf_object()` -> `amdxdna_gem_prime_import()`.
- **The NPU addresses it directly.** This machine runs the NPU in PASID/SVA mode
  (identity IOMMU group, no "PASID not available" warning), so a SHARE BO's
  device address is its user VA (`amdxdna_obj_dma_addr()`). Only the 64 MB
  instruction buffer is special; inputs and outputs are ordinary host buffers.
  `patch_insts()` already writes user VAs, so an imported BO needs no new
  addressing, only an mmap through the amdxdna fd.
- **Discrete GPU: not worth it.** amdxdna attaches without `peer2peer`, so
  amdgpu pins the exported BO into GTT (`amdgpu_dma_buf.c:178,231`). For the
  R9700 that is a migration across PCIe.
- **Frame transfer is cheap.** 1080p RGB in (6.2 MB) plus 4K RGB out (24.9 MB)
  is about 2.3 ms at the shim ceiling.

## What was wrong or missing

1. **Bandwidth is 13.5 GB/s, not 19.** 19.1 was the early fit; the corrected
   one-core/four-core decomposition measures 13.5 GB/s against an AM020
   ceiling of 13.6 (`docs/optimisations-tried.md`). *README fixed: the table
   now labels 19.1 as a fit and the prose uses 13.5.*
2. **No MemTile hop is required.** The one-core kernel feeds the core straight
   from the shim. The NPU has 2560 KB of L2 in total.
3. **Compute is the wall.** Whole NPU ~= 242 GMAC/s x 2.3 (four cores) x 4.05
   (four columns) ~= 2,250 GMAC/s. One 3x3 16->16 convolution at 1080p is
   2.07M x 9 x 256 ~= 4.8 GMAC, so at 60 fps the NPU affords about **eight such
   layers with zero transfer cost**. A 32-channel network is 4x over.
4. **Activations cannot live on the NPU.** A 16-channel 1080p activation is
   33 MB against 2.5 MB of L2; im2col'd it is ~300 MB, 22 ms of DMA per layer.
   ggml-xdna1's shape (a GEMM per op, every operand across the shim) cannot
   meet a frame budget. Only a streaming dataflow kernel -- line buffers in
   tile memory, layer N feeding tile N+1, RGB the only thing crossing the
   shim -- could. That is a new kernel, not a reuse of this one.
5. **Allocate in GTT.** A render target in the 780M's 2 GB VRAM carve-out is
   migrated into GTT when the NPU attaches it.
6. **Synchronisation is explicit.** aie2 adds its out-fence to the imported
   BO's reservation (`aie2_ctx.c:1185`) but never waits on the GPU's fences
   before running. GPU -> NPU needs a sync_file wait before `EXEC_CMD`.
7. **One fragile path.** amdgpu mmaps are `VM_PFNMAP | VM_IO`. amdxdna
   pre-faults them at mmap, which works, but if the mapping is ever
   invalidated `aie2_populate_range()` calls `hmm_range_fault()`, which
   refuses such VMAs (`mm/hmm.c:598`): every later submit fails `-EFAULT`.
   *Confirmed by `test-dmabuf --invalidate`: an mprotect RW -> R -> RW round
   trip on the imported mapping makes the next `EXEC_CMD` fail with "Bad
   address"; heap BOs on the same context keep working; munmap + mmap of the
   BO (`Xdna1Driver::remap()`) recovers it, because an unmapped mapping is
   skipped by the repopulation.*
8. `SYNC_BO` on an imported BO returns `-EOPNOTSUPP` since 0ba8e0f. The
   driver must not call it for them.

## Plan

### 1. Import probe -- `tests/test-dmabuf.cpp` (done)

Allocates the GEMM A and C operands as GTT BOs on the 780M (libdrm_amdgpu),
exports them as dma-bufs and imports them into amdxdna. A is written through
amdgpu's own CPU mapping, the NPU writes C straight into the GPU's BO, and C is
verified through amdgpu's mapping against a CPU reference. A is frame-sized
(4096x1536 -> 6.3 MB; a 1080p RGB frame is 6.2 MB).

```bash
cmake --build build --target test-dmabuf
./build/bin/test-dmabuf            # full run: heap baseline, 5 buffer mixes, rewrite, timing
./build/bin/test-dmabuf --vram     # VRAM-preferred BOs instead of GTT
./build/bin/test-dmabuf --variant 4  # one mix as a fresh context's first dispatch
```

- [x] `Xdna1Driver::import_dmabuf()`; imported BOs skip `SYNC_BO`
- [x] **Import works.** `xdna_addr` equals the amdxdna mapping's VA (PASID
      addressing), and heap/shmem/iGPU A and C in every combination are
      bit-exact; rewriting A through amdgpu changes the result, so the NPU reads
      the GPU's pages live, not a copy taken at import.
- [x] **No per-dispatch cost.** Heap 974-1048 us, imported 979-1011 us, within
      +-4% either way over 8 runs of 150 dispatches each.
- [x] **VRAM-preferred BOs migrate on import:** vram_used -7.3 MB, gtt_used
      +7.3 MB. Point 5 confirmed; allocate in GTT.

Two NPU behaviours found on the way, neither specific to dma-buf:

- **CPU-written pages must be flushed before the dispatch.** With C filled from
  the CPU and not flushed, 8 of 15 fresh-context dispatches wrote only part of C
  and never finished, while the fence and ERT state reported success; `SYNC_BO`
  or a userspace clflush of C each gave 0/15. `SYNC_BO` is just a clflush for
  heap BOs and is refused for imports, so imported buffers written by the CPU
  need a userspace clflush. A GPU-written frame should not, but step 2 has to
  confirm that. The earlier "opening amdgpu breaks the NPU" correlation was
  this same stall; it vanished once C was flushed.
- **The fence can precede the tail of C.** In some runs 16-688 C words were
  still in flight at the fence and landed within 500 ms; in the last 64 checked
  dispatches, none were. The probe checks C against a sentinel instead of
  trusting the fence. The backend reads C straight after `SYNC_BO`, which takes
  ~10 us and so does not cover this. *Targeted test done:
  `XDNA1_CHECK_TAIL=1 test-gemm` reads C exactly as the backend does and found
  0 late reads in 1100 dispatches (4096x1536 and 2304x2304 on four cores,
  1536x1536 and 512x512 on one). Every late tail seen came from a context that
  had CPU-written, unflushed C, which the backend never has.*

- [x] Point 7 tested (see above): invalidation breaks the BO until it is remapped.

### 2. GPU in the loop -- `tests/test-vk-npu.cpp` (done)

A Vulkan compute job on the 780M generates A into an exported, host-visible,
non-device-local (GTT) `VkBuffer`; the NPU computes C into a second exported
`VkBuffer`; a second Vulkan job consumes C. Nothing is copied, and the CPU's
only part in either hand-off is waiting.

- **GPU -> NPU:** the A job's fence is exported as a sync_file
  (`VK_KHR_external_fence_fd`) and polled before `EXEC_CMD`.
- **NPU -> GPU:** `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` on the C dma-buf lifts the
  NPU job's fence off the reservation aie2 publishes it on; Vulkan imports it
  as a temporary semaphore and the C job waits on it, so the CPU does not wait
  at all.

```bash
cmake --build build --target test-vk-npu
./build/bin/test-vk-npu 10
```

- [x] **Correct:** 10 frames, 0 errors in A, C or the GPU's read of C; the GPU
      never read C before the NPU finished writing it. A 100-frame run (under
      unrelated CPU load, so its timings are not used) also had 0 errors.
- [x] **Latency (mean of frames 1-9):** GPU A job 437 us, NPU 1018 us, NPU fence
      -> GPU C job done 129 us against 151 us for the C job alone, i.e. the
      NPU -> GPU hand-off costs nothing measurable. Total 1.60 ms per frame for
      a 6.3 MB A and 1.05 MB C.
- [x] **A GPU-written operand needs no CPU flush.** Only CPU writes do.
- [x] **Point 6 shown:** skipping the GPU -> NPU wait with a slow A job
      (9.6 ms) left 262064 of 262144 C values equal to the *previous* frame's
      result. aie2 does not wait on fences already on the BO.
- [x] **Point 7 checked** under step 1 (`test-dmabuf --invalidate`).
- Note: this system's Vulkan loader does not export `vkGetMemoryFdKHR`,
  `vkGetFenceFdKHR` or `vkImportSemaphoreFdKHR`; the test resolves them with
  `vkGetDeviceProcAddr`.

### 3. Budget for a streaming conv kernel -- `kernel/upscaler_budget.py`

```bash
python3 kernel/upscaler_budget.py --budget-only
python3 kernel/upscaler_budget.py --steps 12000 --channels 16 24         # plain int8
python3 kernel/upscaler_budget.py --npu --steps 12000 --channels 16 24   # conv2dk3-runnable
```

#### Part 1: does it fit? (done)

Design budgeted: the frame split into one vertical strip per column (488 px
including a 4-px halo per side, so strips stitch exactly), each column's four
cores chained one 3x3 layer per core, a row at a time. Layers 3->c, c->c, c->c,
c->12, pixel shuffle and the residual add over bilinear on the GPU. Per-core
constants from this repo: 64 KB data memory (8 KB reserved, an allowance),
242 GMAC/s measured (435 peak), shim 13.5 GB/s.

| ch | fps | worst layer memory | worst layer compute | fits memory | fits measured rate |
| --: | --: | --: | --: | :-: | :-: |
| 8 | 60 | 18.1 KB | 27.3 GMAC/s | yes | yes |
| 16 | 60 | 32.9 KB | 72.9 GMAC/s | yes | yes |
| 24 | 60 | 51.0 KB | 163.9 GMAC/s | yes | yes |
| 32 | 30 | 70.3 KB | 145.7 GMAC/s | **no** | yes |
| 32 | 60 | 70.3 KB | 291.4 GMAC/s | **no** | **no** |

Shim traffic is 1.87 GB/s at 60 fps (RGB in, 12 channels out), a seventh of
the ceiling. So **up to 24 channels at 1080p60 fits** on paper. The original
worry in point 4 -- activations crossing the shim -- does not apply to this
design, because only RGB in and the output rows cross it. Not budgeted:
requantisation per value, row hand-off between cores, and ObjectFifo overhead.

mlir-aie ships a suitable AIE2 kernel, `aie_kernels/aie2/conv2dk3.cc`, which
constrains the network: channel counts must be multiples of 8, there is no
bias (a constant input channel has to stand in for it), requantisation is a
rounding right-shift (power-of-two scales), activations are uint8 clamped to
[0, 255], and a signed residual output needs a +128 offset.

#### Part 2: does it buy visible quality?

Trained in numpy (no torch here) on 46 luxmark textures (hallbench and food, 4 random 512x512 crops each), 12000 steps, batch
16, 32x32 LR patches; tested on three held-out images (a luxmark render, a
photo, a text-and-graphics teaser), 1024x1024 centre crops. Degradation is a
2x box downsample, i.e. a render at half resolution. PSNR on RGB with an 8-px
border cropped.

| PSNR (dB) | reference | iceCream | teaser | mean |
| :-- | --: | --: | --: | --: |
| nearest | 30.75 | 37.26 | 24.93 | 30.98 |
| bilinear | 30.45 | 38.71 | 25.14 | 31.43 |
| bicubic | 30.86 | 40.72 | 26.13 | 32.57 |
| lanczos | 30.49 | 41.58 | 26.44 | 32.83 |
| FSR1 EASU | 30.99 | 40.01 | 26.23 | 32.41 |
| FSR1 EASU + RCAS 1.0 | 31.10 | 40.06 | 26.32 | 32.49 |
| FSR1 EASU + RCAS 0.2 | 30.74 | 38.47 | 26.29 | 31.83 |
| net 16 ch, float | 30.56 | 41.86 | 28.06 | 33.50 |
| net 16 ch, int8 | 30.51 | 41.24 | 27.99 | 33.25 |
| net 24 ch, float | 30.49 | 41.83 | 28.31 | 33.54 |
| net 24 ch, int8 | 30.46 | 41.52 | 28.29 | 33.42 |
| net 16 ch, conv2dk3 integer sim | 30.27 | 41.49 | 27.94 | 33.23 |
| net 24 ch, conv2dk3 integer sim | 30.58 | 41.52 | 28.19 | 33.43 |

The conv2dk3 rows are the network the stock kernel can run (15 or 23 learned
hidden channels plus a bias-carrying constant channel, power-of-two shifts,
uint8 activations), simulated with its exact integer arithmetic; no bias
saturated the constant channel. Constraints and int8 together cost ~0.1 dB.
At 2000 steps the same networks were ~0.4 dB worse, so this is near what the
architecture gives, not an undertrained number.

FSR1 is the numpy port of EASU and RCAS in `upscaler_budget.py`, taken line
for line from `ffx_fsr1.h`/`ffx_a.h` (gamescope 3.16.28's copy), including the
float-bit reciprocal approximations; it preserves flat images (RCAS to within
its own 0.3% `APrxMedRcpF1`) and keeps ramps monotonic.

For the conv2dk3-runnable 24-channel network:

- vs bilinear: **+2.0 dB**, on every image.
- vs FSR1 (its best setting here, EASU + RCAS 1.0): **+0.94 dB mean**, but
  mixed -- -0.52 on the luxmark render, +1.46 on the photo, +1.87 on the teaser.
- vs Lanczos: +0.6 dB mean, almost all of it on the teaser.

**Verdict: the gate passes, weakly.** The question was whether it buys any
visible quality over bilinear or FSR1: it clearly does over bilinear and does
on average over FSR1, but not on every image, on three test images only, and
on PSNR, which penalises the sharpening FSR1 is tuned for perceptually. Step 4
is therefore built as a prototype whose job is to measure real throughput and
exactness on the NPU, not as a product. A spatial-only network also does not
compete with temporal upscalers (FSR2/3), which use motion vectors this design
never sees.

### 4. The upscaler kernel -- `kernel/gen_upscaler.py`, `tests/test-upscaler*.cpp`

Frame-pipelined (GPU renders N+1 while the NPU upscales N) to decouple the
NPU from the GPU's frame budget, at the cost of one frame of latency.

```bash
python3 kernel/upscaler_budget.py --npu --steps 12000 --channels 16 --save W   # train
python3 kernel/upscaler_export.py W_ch16_npu.npz NET --width 32 --height 512    # integer network
./kernel/build_upscaler.sh NET DESIGN                                          # IRON, needs mlir-aie
./build/bin/test-upscaler DESIGN NET                                           # bit-exact + timing
```

**Deployed network** (`upscaler_export.py`): conv2dk3 integer weights, a
power-of-two shift per layer, and biases plus the output's +128 offset carried
on a constant channel through the centre tap. The constant's size is
propagated backwards so no bias saturates. Deployed PSNR (mean of the three
test images): **32.99 dB** at 16 channels, **33.39 dB** at 24 (float: 33.36
and 33.56). A first export that fixed the constant at 255 got 32.31; one that
let it shrink layer by layer collapsed to 11.5.

**On the NPU** (one column, one layer per compute tile, rows streamed through
three-row ObjectFifo windows, weights as tile Buffers):

- [x] **Bit-exact** against the numpy reference of conv2dk3's integer
      arithmetic at 32x64 and 32x512.
- [x] **Throughput with mlir-aie's conv2dk3 is the problem.** Its vector path
      hardcodes a 32-px row ("TODO temporary workaround"); making the width a
      compile-time constant (`kernel/aie/conv2dk3_w.cc`) gives wrong output at
      36, 64 and 488 px, so the width-32 assumption runs deeper than the three
      constants. The scalar path is bit-exact at 488 px but runs at 0.2 GMAC/s
      over four cores. The vector path at its 32-px width runs at **69.9 GMAC/s
      over four cores, ~17 per core** -- against the 242 GMAC/s per core the
      budget in step 3 assumed from the GEMM kernel. At 16 channels that
      extrapolates to roughly 50 fps for 540p -> 1080p and 12 fps for
      1080p -> 4K on four columns, not 60.
- Note: the scalar path's "replicate" border comments are wrong; both paths
  have a zero border, which is what the reference models.

**Whole frames on four columns** (`gen_upscaler.py --windows T`,
`tests/test-upscaler-frame.cpp`): since only the 32-px width works, the frame
is cut into 32-px windows at a stride of 24, each with a 4-px halo per side
(one per layer) except at the frame's own edges, where the kernel's zero
border is the frame border the network was trained with. Windows are dealt
to four hardware contexts, one per column, and the valid centres stitched.

```bash
python3 kernel/upscaler_export.py W_ch16_npu.npz NET --width 32 --height 512 --frame 960 512 --no-eval
./kernel/build_upscaler.sh NET DESIGN --windows 10
./build/bin/test-upscaler-frame DESIGN NET 10 4
```

| network | LR frame -> output | NPU per frame | with CPU pack + stitch | NPU throughput |
| :-- | :-- | --: | --: | --: |
| 16 ch | 960x512 -> 1920x1024 | 16.4 ms (60.9 fps) | 50.2 fps | 322 GMAC/s |
| 24 ch | 960x512 -> 1920x1024 | 33.5 ms (29.8 fps) | 27.0 fps | 304 GMAC/s |
| 16 ch | 1920x1024 -> 3840x2048 | 64.1 ms (15.6 fps) | 12.1 fps | 330 GMAC/s |

- [x] Every frame **bit-exact** against the whole-frame integer reference.
- [x] The four contexts scale: ~320 GMAC/s against 70 for one.

**GPU in the loop, frame-pipelined** (`tests/test-vk-upscaler.cpp`, shaders
`up_pack`, `up_unpack`, `up_shuffle`): the 780M cuts each LR frame into the
windows directly in exported NPU input buffers, the four contexts run the
network, and the 780M stitches the exported outputs, pixel-shuffles the 12
residual channels and adds them to a bilinear upsample. The CPU copies
nothing; it polls the pack job's sync_file and waits on NPU fences. Pipelined,
the GPU packs frame N+1 while the NPU runs frame N and unpacks N while the NPU
runs N+1, on two alternating sets of NPU buffers.

```bash
./build/bin/test-vk-upscaler DESIGN NET 60
```

Frames alternate between the test frame and its mirror, so stale data shows.

| LR frame -> output (16 ch) | sequential | pipelined | latency (pipelined) |
| :-- | --: | --: | --: |
| 960x512 -> 1920x1024 | 18.4 ms, 54.3 fps | **16.3 ms, 61.5 fps** | 32.2 ms |
| 1920x1024 -> 3840x2048 | 73.6 ms, 13.6 fps | **64.4 ms, 15.5 fps** | 125.6 ms |

- [x] Every checked frame (sequential and pipelined, both buffer sets, both
      contents) has a stitched map **bit-exact** with the reference and a 2x
      frame within 1.8e-7 of the CPU reconstruction.
- [x] Moving pack and stitch to the GPU removed the CPU's 3.5 ms (540p) and
      19 ms (1080p) per frame; pipelining adds another 12-13%, and no more,
      because the NPU is 90% of each frame.

#### Conclusion

It works, exactly, and zero-copy: a trained 2x upscaler runs on Hawk Point's
NPU between two 780M compute passes at **61 fps for 540p -> 1080p** (16
channels), or 30 fps at 24 channels. **1080p -> 4K is 15 fps**, a quarter of
what it would need. The limit is not the shim (under 1 GB/s here) or the
hand-offs (both within a millisecond) but compute: mlir-aie's conv2dk3 reaches
~20 GMAC/s per core, and only on 32-px rows. The step-3 budget said 24
channels at 1080p60 fit, but it assumed the 242 GMAC/s per core of this
repo's GEMM kernel. A conv kernel that got near that -- im2col of a row chunk
into core memory followed by the same MMUL loop the GEMM kernel uses -- is
the one change that could make 4K plausible; nothing else in the path is
close to a bottleneck. Quality remains the weaker argument: +0.9 dB over FSR1
on average, and worse on the one rendered test image.


---

# FSR4's INT8 model on the NPU

The step-4 upscaler was a network trained here. FSR4 is the real thing: AMD's
ML upscaler, whose v07 INT8 model Q2RTX's Vulkan port runs as generated compute
shaders. Its float pre-pass (pass 0) and post-pass (pass 13) read textures;
**passes 1-12 are pure INT8** and touch only an activation scratch buffer
(binding 3) and a weight buffer (binding 1). That is the seam: the GPU keeps
pre and post, the NPU can take any suffix of passes 1-12 in place on the
scratch buffer.

Nothing from the model is in this repository -- the rule from the Q2RTX
fork's `tools/ffx_dxil/CAPTURE.md`: commit manifests, notes and independently
written integration code only. The tools read the generated HLSL
(`passes_1080.hlsl`, from an FSR4 SDK source tree) and `initializers.bin`
(from a Q2RTX install) at run time; exported layer blobs and built designs,
which contain the weights, stay outside the tree.

```bash
SH=/usr/share/quake2rtx/baseq2/fsr4_shaders
HLSL=.../fsr4_model_v07_i8_quality/passes_1080.hlsl
INIT=$SH/fsr4_model_v07_i8_quality_initializers.bin
./build/bin/fsr4-gpu-reference $SH GPU quality 1 0xc8          # ground truth on the 780M
python3 tools/fsr4/fsr4_ref.py $HLSL $INIT GPU                  # float reference vs GPU
python3 tools/fsr4/fsr4_fixed.py $HLSL $INIT GPU --export EXP   # integer model + layer blobs
python3 tools/fsr4/fsr4_npu_sim.py EXP                          # blobs vs integer model
for p in $(seq 1 12); do ./kernel/build_fsr4.sh EXP/pass$p DESIGNS/pass$p; done
./build/bin/fsr4-npu DESIGNS EXP 5                              # NPU: bit-exact + timing
./build/bin/fsr4-gpu-reference $SH OUT quality 1 0xc8 DESIGNS 7 # GPU 1-6, NPU 7-12
```

### 1. References (done)

- [x] **GPU ground truth** (`tools/fsr4/fsr4-gpu-reference.cpp`): passes 1-12
      as Q2RTX dispatches them, scratch snapshots after each. 10.6 ms on the 780M.
- [x] **Float reference** (`fsr4_ref.py`): parses tensor slices, scales and
      operators (ConvNeXt block, FusedConv2D k2s2, FasterNet block, FasterNet +
      transposed conv + skip) out of the HLSL and reproduces the float32
      requantisation. Per pass within **0.0024%** of the GPU, +-1. The one
      exception is real: the schedule dispatches pass 11 as 8 groups of 64 px
      over its 480-px input, and the writes past 480 alias into the first 64 px
      of the next row (99.98% of that pass's differences are at x < 64).
- [x] **Integer model** (`fsr4_fixed.py`): what an AIE2 core can run -- int32
      per-channel multipliers, one shift per layer, bias as int32 << k, 64-bit
      accumulation, round half up. Per pass within **0.003%** of the float
      reference. Chained, both drift from the GPU the way any second
      implementation would (after pass 10: 5% of values differ for float, 13%
      for integer, nearly all by 1). A first version gave the residual term
      only 8 bits of multiplier and drifted to 60% with a bias; per-term
      precision fixed it.

### 2. Kernels and designs (done)

- [x] `kernel/aie/fsr4_ops.cc`: 3x3 (grouped), 1x1 expand + ReLU, 1x1
      contract + residual, 2x2 stride 2, 2x2 transposed + skip. Rows are laid
      out [C/8 blocks][W px][8 ch], so four pixels of a block are one
      `aie::mmul<4, 8, 8>` row block and 1x1 and 3x3 read their inputs in
      place. Weights arrive as layer blobs; the kernels hold no model data.
- [x] `kernel/gen_fsr4.py`: one design per pass for one vertical strip on one
      column, a stage per compute tile (3x3 / expand / contract / transposed),
      rows through ObjectFifos, layer blobs baked in as tile Buffers.
- [x] `src/xdna1-fsr4.h` (`Fsr4Npu`): every pass design as a compute unit on
      one hardware context per column; cuts a pass's input into four strips
      (one halo pixel per side before a 3x3), dispatches them together and
      writes the results back into the scratch buffer.

Traps, each silent:

- **`aie::load_v` / `store_v` truncate the address** to vector alignment (32
      bytes here) instead of failing. Found by an in-core probe after the
      output matched a weight pointer 16 bytes early exactly. This is very
      likely why mlir-aie's conv2dk3 vector path is only correct 32 px wide
      (step 4). Use `load_unaligned_v` / `store_unaligned_v`.
- IRON's default worker stack is 1 KB; 64-bit accumulators overflow it.
- IRON reuses a kernel object it finds in the work directory, so a rebuilt
      design can silently run the old kernel.
- `memcpy` on the core is a byte loop, ~7 ns a byte.

### 3. Results (done)

- [x] **All twelve passes bit-exact** on the NPU against the integer model,
      from host memory (`fsr4-npu`) and in place on the GPU's scratch buffer
      (`fsr4-gpu-reference ... DESIGNS 1`).

| pass | op | NPU (4 columns) | GMAC/s |
| :-- | :-- | --: | --: |
| 1, 2, 12 | ConvNeXt 960x540x16 | 21.0 ms each | 82 |
| 3 | k2s2 16 -> 32 | 4.3 ms | 62 |
| 4, 5, 10 | FasterNet 480x270x32 | 6.5 ms each | 128 |
| 6 | k2s2 32 -> 64 | 3.2 ms | 82 |
| 7, 8 | FasterNet 240x135x64, 2 groups | 4.7 ms each | 145 |
| 9 | FasterNet + transposed 64 -> 32 | 5.9 ms | 161 |
| 11 | FasterNet + transposed 32 -> 16 | 8.9 ms | 123 |
| **1-12** | 11.6 GMAC | **114 ms NPU, 122 ms with strip packing (8.2 fps)** | 102 |

(Since step 4's kernel rewrite: 108 ms a frame, 9.2 fps.)

Where the time went, frame by frame: 195 ms as first built; stubbing every
kernel showed data movement under 1 ms a pass, so it was all core time. k2s2's
byte-at-a-time gather vectorised and weights aligned: 167 ms. Row copies
vectorised: 122 ms. Splitting ConvNeXt's 3x3 over two tiles was slower (31
against 21 ms a pass): forwarding the three-row window costs more than it saves.

**GPU hand-off.** The scratch buffer has to be memory the CPU reads quickly:
on the 780M a cached host-visible (GTT) type. Its device-local host-visible
types map write-combined and made packing ~30x slower (33 ms against 0.9 for
pass 11). With that, taking over from the GPU at any pass costs under 1 ms
of packing a pass.

#### Conclusion

FSR4's INT8 model runs exactly on Hawk Point's NPU and can take over from the
GPU at any pass boundary, but at 114 ms against the 780M's 10.6 ms it is an
offload only where GPU time is worth far more than latency. The ConvNeXt
blocks at full resolution are 63 of the 114 ms, bound by one 3x3 tile per
strip at ~25 GMAC/s against the GEMM kernel's 242.

- [ ] Hook the hand-off into the Q2RTX fork's provider
      (`extern/ffx-vulkan/src/ffx_vk_fsr4_v07.c`): model passes are
      `PIPE_MODEL` jobs 1-12 with the scratch buffer at binding 3; the buffer
      would need cached host-visible memory and the command buffer a split
      (submit through pass 0, run the NPU, record pass 13 on). A pipelined
      variant would feed frame N's features to frame N+1's post-pass.
- [ ] A faster 3x3: the ConvNeXt tile, not the dataflow, sets the frame time.
- [ ] Settle whether pass 11's 512-px dispatch is intended.

### 4. 4K in real time -- measured out of reach

4K output is 4x the work: **46.4 GMAC and 792 M requantised values** a frame
(ConvNeXt 3x3s 20.9 GMAC, 1x1 expands 10.6 GMAC but 382 M values). The 780M
runs passes 1-12 in 36 ms.

```bash
FSR4_RES=2160 ./build/bin/fsr4-gpu-reference $SH GPU4K quality 1 0xc8
python3 tools/fsr4/fsr4_fixed.py passes_2160.hlsl $INIT GPU4K --export EXP4K
for p in $(seq 1 12); do ./kernel/build_fsr4.sh EXP4K/pass$p D4K/pass$p --windows 2; done
./build/bin/fsr4-npu D4K EXP4K 2
./build/bin/test-aie-opcost OPCOST        # kernel/build_opcost.sh OPCOST
```

- [x] **4K runs bit-exact**: 8 strips on 4 columns (`--windows 2`: a
      quarter-width strip's rows no longer fit a compute tile), **410 ms a
      frame, 2.4 fps**, 125 GMAC/s. 1080p is 108 ms (9.2 fps).
- [x] **Cost of each operation on one core** (`test-aie-opcost`, loop-carried
      state so nothing is folded away; Peano):

| operation | cost |
| :-- | --: |
| 18 `mmul<4,8,8>` macs, aligned loads | 37 ns (123 GMAC/s) |
| requantise 32 values, 64-bit | ~12 ns |
| requantise 32 values, int16 multiplier | ~8.5 ns |
| unaligned load + store of 32 bytes | ~10 ns |
| one `fsr4_3x3` pixel block (4 px, 16 -> 16, 9216 MACs) | 264 ns (35 GMAC/s) |

- [x] **The ceiling.** A 3x3 block with every row load aligned would take about
      140 ns (~66 GMAC/s); a 1x1 expand is bound by requantisation at ~30
      GMAC/s. Weighted by where the MACs are, ~50 GMAC/s per core is the best
      these loops reach. A hardware context set holds at most 16 compute
      tiles (4 columns x 4; asking for more wedges the firmware), so the NPU
      tops out near **800 GMAC/s with perfect balance and no data movement:
      about 17 fps at 4K**. 30 fps needs ~1.4 TMAC/s of products plus the
      requantisation -- roughly twice that ceiling -- and 60 fps four times.
      Measured kernels in the pipeline run at half their isolated speed on top.

- [x] **Nothing to skip exactly.** No 8x8 weight block in any layer is all
      zero (1-4% of individual weights are), and all-zero 4-pixel activation
      blocks are under 3% everywhere but one pass's ReLU output (10%). IRON's
      NPU1 has 4 columns, so 16 compute tiles is the hardware, not a setting.

So FSR4 at 4K does not run in real time on Hawk Point's NPU, and no amount
of dataflow work changes that: the stage bound is core arithmetic. What
could: a compiler that makes much better AIE2 code than Peano (AMD's
`xchesscc`, not installed here), XDNA2 / AIE2P silicon, or a smaller network
-- which would no longer be FSR4. Within this NPU the remaining steps (row
rings copied to aligned memory, int16 requantisation, fused passes) are worth
perhaps another 1.5-2x, to 4-5 fps at 4K and ~15-20 at 1080p.

# Beyond upscaling: what XDNA1 is for

The original note went on to rank other workloads and to propose splitting
this repo into a general runtime. That half never reached the corrected plan
above; it is folded in here, checked against what the repo has measured.

## The workloads, corrected

The note's framing holds: this NPU is good at large, self-contained INT8 jobs
and bad at many small dispatches (~85 us each) or at moving data (13.5 GB/s
read through the shim -- not ~19; that was the early fit). Against that:

- **Embeddings** -- *measured: nothing to gain with this backend.* "All
  prefill, no decode" is right, but the offload gate declines shapes the NPU
  would lose on, and embedding models are small. `model_coverage.py` predicts
  **0%** offloaded for BGE-large, BGE-base and nomic-embed-text-v1.5 at every
  batch from 512 to 4096 tokens; BGE-large's FFN comes closest, 542 GMAC/s
  against the 550 gate at N=4096. Measured with `llama-bench -embd 1 -ngl 0`,
  BGE-large pp512 is 4975 t/s on the CPU and 5071 with the plugin loaded, which
  declines all three shapes (215, 452 and 494 GMAC/s predicted).
- **Whisper encoder** -- *measured: 13% faster on large models, nothing on
  small ones.* whisper.cpp built against the system ggml loads the plugin like
  llama.cpp does. For large-v3-turbo the gate offloads the FFN up-projection
  (5120x1280 over 1500 frames, 666 GMAC/s predicted) and declines attention
  (301) and the down-projection (522), exactly as `model_coverage.py`'s planner
  predicted from the shapes: `whisper-bench -ng` encode time drops from
  2793-2798 ms to **2411-2429 ms**. Whisper small is declined entirely
  (502-506 ms against 497). Offloading more needs faster kernels, not more
  plumbing: attention's 1280x1280 is below the gate at any batch.
- **Vision (detection, OCR, background removal)** -- plausible, but needs
  Conv2D and friends as real primitives, not the upscaler-specific prototype.
- **Video / game super-resolution** -- measured in steps 1-4 above: neither
  bandwidth nor GPU <-> NPU synchronisation is the limit (zero-copy, both
  hand-offs within a millisecond); compute is. mlir-aie's conv2dk3 gives ~20
  GMAC/s per core, and only on 32-px rows. Video relaxes latency, not compute.

## Splitting the repo into a runtime

```text
libxdna1 (xdna1-core today)
   ├── driver: BOs, dma-buf import, contexts, PDIs, dispatch, fences   [done]
   ├── GEMM (synthesised kernels, tiling, four columns)                 [done]
   ├── Conv2D (IRON design + integer export + window tiling)            [prototype]
   ├── FSR4 INT8 passes (xdna1-fsr4: strips, CUs per pass, GPU hand-off) [done]
   ├── activations / pooling / softmax                                  [not started]
   └── tensor movement (zero-copy import, sync_file hand-off)           [done, in tests]
        ├── GGML backend (llama.cpp, whisper.cpp)                       [llama.cpp done]
        ├── ONNX execution provider                                     [not started]
        └── standalone API                                              [not started]
```

- [x] Move the step-4 Conv2D prototype into a library component:
      `src/xdna1-conv.h` (`ConvDesign`, `conv_plan_windows`, `ConvRunner`) in
      `xdna1-core`, used by `test-upscaler-frame` and `test-vk-upscaler`, both
      re-verified bit-exact at unchanged speed.
- [x] Get the ggml plugin building again: configure a separate build with
      `-DGGML_SOURCE_DIR` pointing at the ggml of the *installed* llama.cpp
      (`llama-cli --version` gives the commit; `git archive <commit> ggml` from
      a llama.cpp clone). It loads and runs under the installed llama.cpp and
      whisper.cpp.
- [x] Measure the gate's offload coverage for embedding models: 0% (above).
- [x] Measure it for whisper.cpp's encoder: FFN up only, -13% encode on
      large-v3-turbo (above).
