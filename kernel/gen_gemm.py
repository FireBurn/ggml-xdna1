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
from pathlib import Path
import numpy as np

import aie.iron as iron
from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.kernels import mm
import aie.iron.device as dev
from aie.utils.compile import compile_mlir_module

T = 64  # core tile edge (M, K and N)


def build(M, K, N, outdir, verbose=True):
    assert M % T == 0 and K % T == 0 and N % T == 0, f"M,K,N must be multiples of {T}"
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    device = dev.from_name("npu1")
    iron.set_current_device(device)

    matmul = mm(T, T, T, input_dtype=np.int8, output_dtype=np.int32, vectorized=True)
    zero = matmul.zero
    r, s, t = matmul.mac_dims

    n_mt, n_kt, n_nt = M // T, K // T, N // T
    out_tiles = n_mt * n_nt

    if verbose:
        print(f"[gen] problem M={M} K={K} N={N}  core tile {T}x{T}x{T}  mac_dims r={r} s={s} t={t}")
        print(f"[gen] output tiles={out_tiles}  k-accum depth={n_kt}  total MACs={M*K*N/1e6:.2f}M")

    tile_a = np.ndarray[(T * T,), np.dtype[np.int8]]
    tile_b = np.ndarray[(T * T,), np.dtype[np.int8]]
    tile_c = np.ndarray[(T * T,), np.dtype[np.int32]]

    of_a = ObjectFifo(tile_a, depth=2, name="in_a")
    of_b = ObjectFifo(tile_b, depth=2, name="in_b")
    of_c = ObjectFifo(tile_c, depth=2, name="out_c")

    def core_body(a_in, b_in, c_out, mm_fn, zero_fn):
        for _ in range_(out_tiles):
            elem_c = c_out.acquire(1)
            zero_fn(elem_c)
            for _ in range_(n_kt):
                elem_a = a_in.acquire(1)
                elem_b = b_in.acquire(1)
                mm_fn(elem_a, elem_b, elem_c)
                a_in.release(1)
                b_in.release(1)
            c_out.release(1)

    worker = Worker(core_body, fn_args=[of_a.cons(), of_b.cons(), of_c.prod(), matmul, zero])

    # Host-side streams, already in tile order:
    #   A: (mt, nt, kt) -> A_tile[mt][kt]      (A repeated n_nt times)
    #   B: (mt, nt, kt) -> B_tile[kt][nt]      (B repeated n_mt times)
    #   C: (mt, nt)     -> C_tile[mt][nt]
    a_stream = np.ndarray[(out_tiles * n_kt * T * T,), np.dtype[np.int8]]
    b_stream = np.ndarray[(out_tiles * n_kt * T * T,), np.dtype[np.int8]]
    c_stream = np.ndarray[(out_tiles * T * T,), np.dtype[np.int32]]

    rt = Runtime()
    with rt.sequence(a_stream, b_stream, c_stream) as (a_arg, b_arg, c_arg):
        rt.start(worker)
        rt.fill(of_a.prod(), a_arg)
        rt.fill(of_b.prod(), b_arg)
        rt.drain(of_c.cons(), c_arg, wait=True)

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
    if verbose:
        print(f"[gen] insts.bin {(out/'insts.bin').stat().st_size} B   "
              f"main.pdi {(out/'main.pdi').stat().st_size} B")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-M", type=int, default=64)
    p.add_argument("-K", type=int, default=64)
    p.add_argument("-N", type=int, default=64)
    p.add_argument("-o", "--outdir", default="./build_gemm")
    a = p.parse_args()
    build(a.M, a.K, a.N, a.outdir)
