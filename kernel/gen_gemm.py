#!/usr/bin/env python3
"""AIE2 (XDNA1) INT8 GEMM kernel generator with real K-accumulation.

C[M,N] = A[M,K] * B[K,N],  int8 x int8 -> int32.

Design notes
------------
The core tile is fixed at 64x64x64 so the working set fits AIE2's 64 KB core
data memory (A 4 KB + B 4 KB + C 16 KB, double buffered = 48 KB).  The problem
shape is carried by *looping* in the core, not by growing the tile:

    for each output tile (mt, nt):
        zero(C)
        for kt in range(K/64):          <-- this loop is what the old kernel
            C += A[mt,kt] * B[kt,nt]        was missing entirely
        emit C

Host buffers are pre-tiled into the exact micro-tile layout the vector core
wants, so every DMA is a flat contiguous stream.  That keeps the shim access
patterns 1-D and sidesteps the >4-D descriptor problem that made the earlier
build_128 / build_576 / build_k128 attempts crash in resource allocation.
"""

import argparse
import os
from pathlib import Path
import numpy as np

import aie.iron as iron
from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.device.tile import Tile
from aie.iron.controlflow import range_
from aie.iron.kernels import mm
from aie.helpers.taplib import TensorAccessPattern
import aie.iron.device as dev
from aie.utils.compile import compile_mlir_module

T = 64  # core tile edge (M, K and N)


def build(M, K, N, outdir, cores=1, col_stride=1, verbose=True):
    assert M % T == 0 and K % T == 0 and N % T == 0, f"M,K,N must be multiples of {T}"
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # NPU1 (Phoenix/Hawk Point) has 4 columns. Each column's shim tile carries
    # its own DMA channels, so placing one worker per column gives each worker
    # a private A/B in + C out path and avoids contending for shim channels.
    device = dev.from_name("npu1", n_cols=min(4, cores * col_stride))
    iron.set_current_device(device)

    matmul = mm(T, T, T, input_dtype=np.int8, output_dtype=np.int32, vectorized=True)
    zero = matmul.zero
    r, s, t = matmul.mac_dims

    n_mt, n_kt, n_nt = M // T, K // T, N // T
    out_tiles = n_mt * n_nt
    assert n_mt % cores == 0, f"M/{T}={n_mt} must divide evenly across {cores} cores"
    tiles_per_core = out_tiles // cores

    if verbose:
        print(f"[gen] problem M={M} K={K} N={N}  core tile {T}x{T}x{T}  mac_dims r={r} s={s} t={t}")
        print(f"[gen] cores={cores}  output tiles={out_tiles} ({tiles_per_core}/core)  "
              f"k-accum depth={n_kt}  total MACs={M*K*N/1e6:.2f}M")

    tile_a = np.ndarray[(T * T,), np.dtype[np.int8]]
    tile_b = np.ndarray[(T * T,), np.dtype[np.int8]]
    tile_c = np.ndarray[(T * T,), np.dtype[np.int32]]

    # With one N-tile the core wants the same B tiles again for every M-tile.
    # Staging B in the MemTile and replaying it with repeat_count means DDR is
    # read once rather than M/64 times -- the difference between streaming M*K
    # bytes of B and streaming K*64. repeat_count is illegal on a shim tile,
    # hence forward() onto a MemTile. The MemTile DMA allows at most 48 BD
    # IDs, and the cost is in the kernel's M: repeat_count = M/64 exhausts the
    # 24 BD IDs per channel at M/64 = 12. K is effectively unconstrained (K =
    # 12288 stages fine) because the column is staged as one large object
    # rather than K/64 small ones. The host chunks M to stay under the limit.
    # The staged K column also has to fit MemTile memory (512 KB): depth 2
    # reaches K = 4096, depth 1 reaches K = 6144 at the cost of double
    # buffering. Beyond that, fall back to replicating B.
    MEMTILE = 448 * 1024
    col_bytes = n_kt * T * T
    b_depth = 2 if 2 * col_bytes <= MEMTILE else (1 if col_bytes <= MEMTILE else 0)
    # OFF by default: measured 25% *slower* (474 us vs 379 us on 384x2048x64)
    # despite moving 6x less B data. The MemTile replay costs more latency than
    # the saved DDR traffic is worth. Kept behind a flag because that trade may
    # change with a deeper MemTile buffer or a different core loop.
    b_repeat = (os.environ.get("XDNA1_STAGE_B") == "1"
                and n_nt == 1 and tiles_per_core <= 11 and b_depth > 0)

    fifos = []
    for c in range(cores):
        fa = ObjectFifo(tile_a, depth=2, name=f"in_a{c}")
        fc = ObjectFifo(tile_c, depth=2, name=f"out_c{c}")
        if b_repeat:
            col_b = np.ndarray[(n_kt * T * T,), np.dtype[np.int8]]
            fb3 = ObjectFifo(col_b, depth=b_depth, name=f"in_b{c}")
            fb = fb3.cons().forward(obj_type=tile_b, depth=2, name=f"in_b{c}_l1",
                                    repeat_count=tiles_per_core)
        else:
            fb3 = ObjectFifo(tile_b, depth=2, name=f"in_b{c}")
            fb = fb3
        fifos.append((fa, fb, fc, fb3))

    def core_body(a_in, b_in, c_out, mm_fn, zero_fn):
        for _ in range_(tiles_per_core):
            elem_c = c_out.acquire(1)
            zero_fn(elem_c)
            for _ in range_(n_kt):
                elem_a = a_in.acquire(1)
                elem_b = b_in.acquire(1)
                mm_fn(elem_a, elem_b, elem_c)
                a_in.release(1)
                b_in.release(1)
            c_out.release(1)

    # Pin one worker per column. Left to place workers itself the compiler packs
    # two per column, which needs both shim DMA channel pairs in that column --
    # and only channel 0 of each column actually runs, so the channel-1 workers
    # silently produce nothing. One worker per column keeps every stream on
    # channel 0.
    workers = [Worker(core_body, fn_args=[fa.cons(), fb.cons(), fc.prod(), matmul, zero],
                      tile=Tile(col * col_stride, 2))
               for col, (fa, fb, fc, _f3) in enumerate(fifos)]

    # Host-side streams, already in tile order:
    #   A: (mt, nt, kt) -> A_tile[mt][kt]      (A repeated n_nt times)
    #   B: (mt, nt, kt) -> B_tile[kt][nt]      (B repeated n_mt times)
    #   C: (mt, nt)     -> C_tile[mt][nt]
    ab_len = out_tiles * n_kt * T * T
    c_len = out_tiles * T * T
    b_len = (cores * n_kt * T * T) if b_repeat else ab_len
    a_stream = np.ndarray[(ab_len,), np.dtype[np.int8]]
    b_stream = np.ndarray[(b_len,), np.dtype[np.int8]]
    c_stream = np.ndarray[(c_len,), np.dtype[np.int32]]

    # Output tiles are split contiguously across cores, and the stream order is
    # (mt, nt, kt), so each core's share of A, B and C is a contiguous slice.
    def slice_tap(total, chunk, idx):
        return TensorAccessPattern(tensor_dims=[total], offset=idx * chunk,
                                   sizes=[1, 1, 1, chunk], strides=[0, 0, 0, 1])

    ab_chunk, c_chunk, b_chunk = ab_len // cores, c_len // cores, b_len // cores

    rt = Runtime()
    with rt.sequence(a_stream, b_stream, c_stream) as (a_arg, b_arg, c_arg):
        rt.start(*workers)
        for i, (fa, fb, fc, fb3) in enumerate(fifos):
            rt.fill(fa.prod(), a_arg, tap=slice_tap(ab_len, ab_chunk, i))
            rt.fill(fb3.prod(), b_arg, tap=slice_tap(b_len, b_chunk, i))
            rt.drain(fc.cons(), c_arg, tap=slice_tap(c_len, c_chunk, i), wait=True)

    mlir_mod = Program(device, rt).resolve_program()
    (out / "matmul.mlir").write_text(str(mlir_mod))

    compile_mlir_module(
        mlir_mod,
        xclbin_path=out / "matmul.xclbin",
        insts_path=out / "insts.bin",
        elf_path=out / "matmul.elf",
        work_dir=out,
        device=device,
        verbose=verbose,
    )
    (out / "b_elems.txt").write_text(str(b_len))
    if verbose:
        print(f"[gen] b_repeat={b_repeat}  b_len={b_len}")
        print(f"[gen] insts.bin {(out/'insts.bin').stat().st_size} B   "
              f"main.pdi {(out/'main.pdi').stat().st_size} B")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-M", type=int, default=64)
    p.add_argument("-K", type=int, default=64)
    p.add_argument("-N", type=int, default=64)
    p.add_argument("-o", "--outdir", default="./build_gemm")
    p.add_argument("-c", "--cores", type=int, default=1, help="worker count (1 per column, max 4)")
    p.add_argument("--col-stride", type=int, default=1, help="physical column spacing between workers")
    a = p.parse_args()
    build(a.M, a.K, a.N, a.outdir, cores=a.cores, col_stride=a.col_stride)
