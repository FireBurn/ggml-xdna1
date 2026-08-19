# The kernel "compiler"

`kernel/gen_gemm.py` needs an mlir-aie install and a couple of minutes per
shape, and a model needs one kernel per distinct GEMM shape. **None of that is
needed any more.** Kernels are synthesised in C at runtime from a single
built-in template, so the backend has no kernel directory, no build step, and
no Python dependency. `src/xdna1-kernel.cpp` is the whole of it.

## Why it works

The generator bakes exactly two things into a kernel that depend on the shape:
the number of output tiles and the accumulation depth. Both survive
compilation as plain immediates at fixed offsets. Diffing compiled kernels
makes this obvious -- PDIs for different shapes are **byte-identical apart from
three bytes**, and instruction streams apart from six:

| kernel | PDI bytes differing from the 384x2048 template |
| :-- | --: |
| 384x4096 | 1 |
| 384x6144 | 1 |
| 512x1536 | 2 |
| 1024x1536 | 3 |
| 3072x1536 | 3 |

## The five patches

```
PDI   uint8  @1480 = K/64 - 1                (accumulation depth)
PDI   uint16 @1592 = 32 * (M/64 - 1)         (output tile count)
inst  uint16 @33   = M*K / 1024              (A transfer, KiB)
inst  uint16 @153  = M*K / 1024              (B transfer -- replicated, same)
inst  uint16 @273  = M*N*4 / 1024            (C transfer, KiB)
```

Both PDI encodings were read straight off measurement: byte 1480 is 31, 63, 95,
191 and 23 for kt of 32, 64, 96, 192 and 24; the uint16 at 1592 is 160, 224,
480, 736, 1088 and 1504 for mt of 6, 8, 16, 24, 35 and 48, i.e. `32*(mt-1)`.

## Validity

Verified against a CPU reference on hardware:

* **M**: any multiple of 64, from 64 to at least 8192. Odd tile counts (5, 7,
  9, 11, 15) are fine.
* **K**: must be a **multiple of 256**. The template's accumulation loop is
  software-pipelined four deep, so `K/64` must be a multiple of 4. This is not
  a guess -- kt of 5, 6, 7, 9, 10 and 11 all produce wrong results, while 4, 8,
  24, 32, 36, 64, 144, 192 and 256 are all correct.
* **N**: 64 only.
* The dispatch must fit the device buffers. An oversized transfer does not
  fail cleanly, it hangs the NPU, so `dispatch_fits()` checks before use.

A shape outside this range is simply not offloaded; `supports_op()` returns
false and it stays on the CPU. Two of SmolLM2's shapes have K=576 and land
there.

## Regenerating the template

Only needed if the core loop in `gen_gemm.py` changes:

```bash
MLIR_AIE_VENV=... ./kernel/build_kernels.sh          # builds gemm_384x2048x64
python3 kernel/make_template.py kernels/gemm_384x2048x64
```

That rewrites `src/xdna1-template.h`. Nothing else in the build touches
mlir-aie.

## Testing it

`test-gemm` takes `-` in place of a kernel directory to synthesise the shape:

```bash
./build/bin/test-gemm - 2304 2304 64 20
```
