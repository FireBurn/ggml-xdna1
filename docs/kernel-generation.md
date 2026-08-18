# Replacing the Python kernel generator with C

`kernel/gen_gemm.py` needs an mlir-aie install and a couple of minutes per
shape, and a model needs one kernel per distinct GEMM shape (12 for
Gemma-4-E2B). That is the biggest usability problem in this project. It can be
removed almost entirely, and the reason is that the generated artifacts turn
out to barely vary.

## What actually differs between shapes

Every single-core kernel this generator produces has a **420-byte instruction
stream with an identical op sequence**:

```
0x1 (BLOCKWRITE) 0x81 (DDR_PATCH) 0x0  x3      -- one group per operand
0x3 (SYNC) 0x0 0x80                            -- fence and end
```

Comparing `gemm_576x576x64` against `gemm_1536x576x64`: **6 of 420 bytes
differ**, at offsets 33/34, 153/154 and 273/274. Those three `uint16` fields
are the DMA transfer lengths in KiB:

| kernel | fields | A bytes | B bytes | C bytes |
| :-- | :-- | --: | --: | --: |
| 576 x 576 | 324, 324, 144 | 331776 | 331776 | 147456 |
| 1536 x 576 | 864, 864, 384 | 884736 | 884736 | 393216 |
| 6144 x 1536 | 9216, 9216, 1536 | 9437184 | 9437184 | 1572864 |

`field == bytes / 1024` in every case. A `uint16` tops out at 65535 KiB ≈ 64
MiB, which is exactly the device heap limit, so every usable shape fits.

## The two pieces

**Instruction stream — trivially C.** Ship the 420-byte template as a header
blob and store three `uint16`s:

```c
static void patch_lengths(uint8_t *insts, int M, int K, int N) {
    const uint16_t a = (uint16_t)((size_t)M * K            >> 10);
    const uint16_t c = (uint16_t)((size_t)M * N * 4        >> 10);
    memcpy(insts +  33, &a, 2);   // A
    memcpy(insts + 153, &a, 2);   // B (replicated per M-tile, same length)
    memcpy(insts + 273, &c, 2);   // C
}
```

The DDR address patching this already needs is in `xdna1-driver.cpp`
(`patch_insts`), so the format is understood in C here.

**Core program — one PDI, compiled once.** Today the loop bounds are baked in
as compile-time constants:

```python
for _ in range_(out_tiles):      # M/64 * N/64
    for _ in range_(n_kt):       # K/64
```

which is the only reason a new PDI is needed per shape. IRON's
`ScratchpadParameter` passes a value from host to core at runtime:

```python
out_tiles = ScratchpadParameter("out_tiles", np.int32)
n_kt      = ScratchpadParameter("n_kt", np.int32)

def core_body(a_in, b_in, c_out, mm_fn, zero_fn, p_tiles, p_kt):
    for _ in range_(p_tiles.read()):
        ...
        for _ in range_(p_kt.read()):
```

With that change **one PDI serves every shape**. Compile it once, offline,
check it in as a header — the same way firmware blobs are normally shipped —
and the runtime dependency on Python and mlir-aie disappears completely.

## What this would and would not buy

Removes: the per-shape build step, the mlir-aie venv, `build_kernels.sh`,
`shapes_for_model.py`, and the multi-CU registration in the driver (one CU
instead of one per shape).

Does not change: tile geometry stays 64x64x64 with (4,8,8) MMUL, so M and K
must still be multiples of 64; the device-heap ceiling still applies; and it
does nothing for throughput. This is a packaging and usability change, not a
performance one.

Worth doing after multi-core, since a multi-column design changes the
instruction stream layout (4 workers produced 1632 bytes rather than 420) and
it would be wasteful to write the C generator against the single-core layout
and then redo it.
