#!/usr/bin/env python3
"""Prototype: reuse each A tile across N-tiles.

The shipped kernel walks output tiles as (mt, nt, kt) and re-reads the whole
A operand once per N-tile, so a 128-token prefill streams the weights twice
and a 512-token prefill eight times. Here the core holds NT accumulators and
consumes each A tile once:

    for mt:
        c[0..NT-1] = 0
        for kt:
            a = A[mt,kt]                      <- read once
            for j in NT: c[j] += a * B[kt,j]
        emit c[0..NT-1]

A is then streamed M*K bytes total instead of NT*M*K.
"""
import argparse, os
from pathlib import Path
import numpy as np
import aie.iron as iron
from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.kernels import mm
from aie.iron.device.tile import Tile
import aie.iron.device as dev
from aie.utils.compile import compile_mlir_module

T = 64

def build(M, K, NT, outdir, verbose=True):
    N = NT * T
    out = Path(outdir).resolve(); out.mkdir(parents=True, exist_ok=True)
    device = dev.from_name("npu1", n_cols=1)
    iron.set_current_device(device)

    matmul = mm(T, T, T * NT, input_dtype=np.int8, output_dtype=np.int32, vectorized=True)
    zero = matmul.zero
    n_mt, n_kt = M // T, K // T

    tile_a = np.ndarray[(T * T,), np.dtype[np.int8]]
    tile_b = np.ndarray[(T * T * NT,), np.dtype[np.int8]]
    tile_c = np.ndarray[(T * T * NT,), np.dtype[np.int32]]

    of_a = ObjectFifo(tile_a, depth=1,        name="in_a")
    of_b = ObjectFifo(tile_b, depth=1,        name="in_b")
    of_c = ObjectFifo(tile_c, depth=1,        name="out_c")

    def core_body(a_in, b_in, c_out, mm_fn, zero_fn):
        for _ in range_(n_mt):
            c = c_out.acquire(1)
            zero_fn(c)
            for _ in range_(n_kt):
                a = a_in.acquire(1)
                b = b_in.acquire(1)
                mm_fn(a, b, c)          # one 64 x (64*NT) accumulator
                a_in.release(1)
                b_in.release(1)
            c_out.release(1)

    worker = Worker(core_body, fn_args=[of_a.cons(), of_b.cons(), of_c.prod(), matmul, zero],
                    tile=Tile(0, 2))

    # A: (mt, kt)      -> M*K bytes, each tile sent once
    # B: (mt, kt, nt)  -> still repeated per M-tile
    # C: (mt, nt)
    a_len = n_mt * n_kt * T * T
    b_len = n_mt * n_kt * NT * T * T
    c_len = n_mt * NT * T * T
    a_s = np.ndarray[(a_len,), np.dtype[np.int8]]
    b_s = np.ndarray[(b_len,), np.dtype[np.int8]]
    c_s = np.ndarray[(c_len,), np.dtype[np.int32]]

    rt = Runtime()
    with rt.sequence(a_s, b_s, c_s) as (a, b, c):
        rt.start(worker)
        rt.fill(of_a.prod(), a)
        rt.fill(of_b.prod(), b)
        rt.drain(of_c.cons(), c, wait=True)

    mod = Program(device, rt).resolve_program()
    (out / "matmul.mlir").write_text(str(mod))
    compile_mlir_module(mod, xclbin_path=out / "matmul.xclbin", insts_path=out / "insts.bin",
                        elf_path=out / "matmul.elf", work_dir=out, device=device, verbose=False)
    (out / "b_elems.txt").write_text(str(b_len))
    (out / "a_elems.txt").write_text(str(a_len))
    if verbose:
        print(f"[proto] M={M} K={K} N={N} (NT={NT})  A={a_len} B={b_len} C={c_len}")
        print(f"[proto] A is {a_len/1e6:.2f} MB; the shipped design would stream {NT*a_len/1e6:.2f} MB")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-M", type=int, default=384); p.add_argument("-K", type=int, default=2048)
    p.add_argument("--nt", type=int, default=2); p.add_argument("-o", "--outdir", default="./proto")
    a = p.parse_args()
    build(a.M, a.K, a.nt, a.outdir)
