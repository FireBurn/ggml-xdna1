#!/usr/bin/env python3
"""Four core tiles in one column, fed through the MemTile.

The earlier multi-worker attempt gave each worker its own shim DMA channels and
hung. The supported pattern is one shim stream per operand into the MemTile,
which then splits A across the cores, broadcasts B to all of them, and joins C
back. That fits 2 in + 1 out shim channels, and as a side effect each B tile is
fetched once for four cores instead of once each.

Stream order the host must produce, for NC cores:
  A: for g in M-tile groups: for kt: A[g*NC + 0..NC-1][kt]   (NC tiles, one per core)
  B: for g: for kt: B[kt]
  C: for g: C[g*NC + 0..NC-1]
"""
import argparse
from pathlib import Path
import numpy as np
import aie.iron as iron
from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.kernels import mm
from aie.iron.device.tile import Tile
import aie.iron.device as dev
from aie.helpers.taplib import TensorAccessPattern
from aie.utils.compile import compile_mlir_module

T = 64

# The core wants a B tile on every (group, kt) step, so without staging the
# host sends the whole K column once per group -- for 2304x2304 with four
# cores that is nine copies, and a Gemma-2 prefill spends 128 ms doing nothing
# but that memcpy. Staging the column in the MemTile and replaying it with
# repeat_count sends it once. The MemTile holds 448 KB, so this only applies
# while one K column fits: n_kt * 64 * 64 <= 448 KB, i.e. K <= 7168.
MEMTILE = 448 * 1024


def build(M, K, N, NC, outdir, verbose=True, stage_b=False, tap_b=False, nt=1,
          a_depth_l1=None, mem_depth=2, b_depth_l1=2):
    # nt > 1 is the wide accumulator: the core keeps nt C tiles live and reuses
    # each A tile across all of them, so A is streamed once per (mt, kt) instead
    # of once per (mt, nt, kt). A is 278 us of an 861 us dispatch, so this is
    # the only large device-side item left. The cost is core memory -- C is
    # 16 KB a tile against 64 KB total -- so nt C tiles cannot also be double
    # buffered.
    assert M % (T * NC) == 0 and K % T == 0 and N == T * nt
    out = Path(outdir).resolve(); out.mkdir(parents=True, exist_ok=True)
    device = dev.from_name("npu1", n_cols=1)
    iron.set_current_device(device)

    matmul = mm(T, T, T, input_dtype=np.int8, output_dtype=np.int32, vectorized=True)
    zero = matmul.zero
    n_mt, n_kt = M // T, K // T
    groups = n_mt // NC

    tile_a  = np.ndarray[(T * T,), np.dtype[np.int8]]
    tile_b  = np.ndarray[(T * T,), np.dtype[np.int8]]
    tile_c  = np.ndarray[(T * T,), np.dtype[np.int32]]
    tile_a4 = np.ndarray[(NC * T * T,), np.dtype[np.int8]]
    tile_c4 = np.ndarray[(NC * T * T,), np.dtype[np.int32]]

    of_a = ObjectFifo(tile_a4, depth=mem_depth, name="in_a")
    # 64 KB of core data memory: nt C tiles at 16 KB each leave little room, so
    # a wide accumulator has to buy its C buffers from A's double buffering.
    a_depth = a_depth_l1 if a_depth_l1 else (2 if nt == 1 else 1)
    a_parts = of_a.cons().split([i * T * T for i in range(NC)],
                                obj_types=[tile_a] * NC, depths=[a_depth] * NC,
                                names=[f"a{i}" for i in range(NC)])
    col_bytes = n_kt * T * T
    b_depth = 2 if 2 * col_bytes <= MEMTILE else (1 if col_bytes <= MEMTILE else 0)
    staged = stage_b and b_depth > 0 and groups > 1
    if staged:
        col_b = np.ndarray[(n_kt * T * T,), np.dtype[np.int8]]
        of_b_src = ObjectFifo(col_b, depth=b_depth, name="in_b")
        # repeat_count is illegal on a shim tile, hence forward() onto the
        # MemTile first; the L1 fifo then broadcasts single tiles to the cores.
        of_b = of_b_src.cons().forward(obj_type=tile_b, depth=b_depth_l1, name="in_b_l1",
                                       repeat_count=groups)
    else:
        of_b_src = ObjectFifo(tile_b, depth=b_depth_l1, name="in_b")  # broadcast to all cores
        of_b = of_b_src
    # Depth nt, not 2: nt C tiles are held live and 64 KB of core memory cannot
    # hold another set. C out is ~1 us against ~78 us of compute per group, so
    # losing the overlap costs little.
    of_c = ObjectFifo(tile_c4, depth=max(2, nt), name="out_c")
    c_parts = of_c.prod().join([i * T * T for i in range(NC)],
                               obj_types=[tile_c] * NC, depths=[2] * NC,
                               names=[f"c{i}" for i in range(NC)])

    def core_body(a_in, b_in, c_out, mm_fn, zero_fn):
        for _ in range_(groups):
            ecs = c_out.acquire(nt) if nt > 1 else [c_out.acquire(1)]
            for j in range(nt):
                zero_fn(ecs[j])
            for _ in range_(n_kt):
                ea = a_in.acquire(1)
                for j in range(nt):
                    eb = b_in.acquire(1)
                    mm_fn(ea, eb, ecs[j])
                    b_in.release(1)
                a_in.release(1)
            c_out.release(nt)

    # 'bank-aware' (the default) separates the ping-pong halves across banks,
    # which is right for DMA-versus-core contention but leaves A and B sharing a
    # bank -- and the core's two load units read both every cycle.
    import os as _os
    _sch = _os.environ.get("XDNA1_ALLOC")
    workers = [Worker(core_body,
                      fn_args=[a_parts[i].cons(), of_b.cons(), c_parts[i].prod(), matmul, zero],
                      tile=Tile(0, 2 + i),
                      **({"allocation_scheme": _sch} if _sch else {}))
               for i in range(NC)]

    a_len = groups * n_kt * NC * T * T
    # tap_b: leave B replication to the shim DMA instead of the host. The core
    # still consumes groups*n_kt tiles, but a stride-0 outer dimension makes the
    # descriptor re-read the same K column every group, so the host uploads it
    # once. Unlike the MemTile replay this adds no L2 hop -- the DMA moves the
    # same bytes it always did, from a smaller buffer.
    replay = tap_b and not staged and groups > 1
    b_len = (n_kt * nt * T * T) if (staged or replay) else (groups * n_kt * nt * T * T)
    c_len = groups * NC * nt * T * T
    a_s = np.ndarray[(a_len,), np.dtype[np.int8]]
    b_s = np.ndarray[(b_len,), np.dtype[np.int8]]
    c_s = np.ndarray[(c_len,), np.dtype[np.int32]]

    rt = Runtime()
    with rt.sequence(a_s, b_s, c_s) as (a, b, c):
        rt.start(*workers)
        rt.fill(of_a.prod(), a)
        if replay:
            rt.fill(of_b_src.prod(), b,
                    tap=TensorAccessPattern(tensor_dims=[b_len], offset=0,
                                            sizes=[groups, n_kt * nt, 1, T * T],
                                            strides=[0, T * T, 0, 1]))
        else:
            rt.fill(of_b_src.prod(), b)
        rt.drain(of_c.cons(), c, wait=True)

    mod = Program(device, rt).resolve_program()
    (out / "matmul.mlir").write_text(str(mod))
    compile_mlir_module(mod, xclbin_path=out / "matmul.xclbin", insts_path=out / "insts.bin",
                        elf_path=out / "matmul.elf", work_dir=out, device=device, verbose=False)
    (out / "shape.txt").write_text(f"{M} {K} {N} {NC} {a_len} {b_len} {c_len}\n")
    (out / "b_elems.txt").write_text(f"{b_len}\n")
    if verbose:
        print(f"[col4] M={M} K={K} N={N} cores={NC} groups={groups}  "
              f"A={a_len/1e6:.2f}MB B={b_len/1e6:.2f}MB C={c_len*4/1e6:.2f}MB"
              f"{'  (B staged in MemTile)' if staged else ''}"
              f"{'  (B replayed by shim DMA)' if replay else ''}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-M", type=int, default=1536); p.add_argument("-K", type=int, default=1536)
    p.add_argument("-N", type=int, default=64);   p.add_argument("-c", "--cores", type=int, default=4)
    p.add_argument("-o", "--outdir", default="./col4")
    p.add_argument("--b-depth", type=int, default=2,
                   help="per-core L1 depth for B")
    p.add_argument("--a-depth", type=int, default=0,
                   help="per-core L1 depth for A (0 = default)")
    p.add_argument("--mem-depth", type=int, default=2,
                   help="MemTile depth for the A stream")
    p.add_argument("--nt", type=int, default=1,
                   help="N-tiles held live per core (wide accumulator)")
    p.add_argument("--tap-b", action="store_true",
                   help="replay B from a stride-0 shim descriptor instead of the host copying it")
    p.add_argument("--stage-b", action="store_true",
                   help="replay B from the MemTile instead of the host sending it per group")
    a = p.parse_args()
    build(a.M, a.K, a.N, a.cores, a.outdir, stage_b=a.stage_b, tap_b=a.tap_b, nt=a.nt,
          a_depth_l1=(a.a_depth or None), mem_depth=a.mem_depth, b_depth_l1=a.b_depth)
