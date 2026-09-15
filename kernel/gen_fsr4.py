#!/usr/bin/env python3
"""IRON designs for the INT8 passes of FSR4's v07 model, one per pass.

Each design runs one pass on one vertical strip of the frame, on one NPU
column; the host (src/xdna1-fsr4.cpp) deals the strips of a frame to one
hardware context per column. Rows stream through ObjectFifos in
kernel/aie/fsr4_ops.cc's row layout, one pipeline stage per compute tile:

  convnext / fnb    tile 2: 3x3   tile 3: 1x1 expand   tile 4: 1x1 contract
  fnbct             ... then tile 5: 2x2 transposed conv + skip input
  k2s2              tile 2: 2x2 stride-2 conv

Rows into a 3x3 carry one halo pixel per side, so a strip of width W/strips
is sent W/strips + 2 wide. The layer blobs come from
tools/fsr4/fsr4_fixed.py --export and are baked into the design as tile
Buffers: the compiled design contains the model's weights, so build it outside
the repository and do not distribute it.

  MLIR_AIE_VENV=~/XRT/.venv312 ./kernel/build_fsr4.sh EXPORT_DIR/passN OUTDIR [--strips 4] [--windows 1]

A strip is W / (strips * windows) wide; 4K output needs --windows 2 to keep
rows within a tile's memory, at no cost in throughput.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import aie.iron as iron
from aie.iron import Buffer, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device.tile import Tile
from aie.iron.kernel import ExternalFunction
import aie.iron.device as dev
from aie.utils import config
from aie.utils.compile import compile_mlir_module

MIDDLE, TOP, BOTTOM = 0, 1, 2
STACK = 0x1400  # the kernels' 64-bit accumulators outgrow IRON's 1 KB default


def i8(n):
    return np.ndarray[(n,), np.dtype[np.int8]]


def build(passdir, outdir, strips=4, defines=(), windows=1):
    passdir, out = Path(passdir), Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # IRON reuses a kernel object it finds in the work directory; drop stale ones
    for stale in out.glob("fsr4_*"):
        stale.unlink()
    geo = json.loads((passdir / "pass.json").read_text())
    blobs = [np.fromfile(passdir / f"layer{i}.bin", dtype=np.int32) for i in range(len(geo["layers"]))]
    op, inp, L = geo["op"], geo["inp"], geo["layers"]
    C, W, H = inp["c"], inp["w"], inp["h"]
    assert W % (strips * windows) == 0, "frame width must divide into strips"
    sw = W // (strips * windows)  # each column runs `windows` strips back to back per dispatch

    device = dev.from_name("npu1", n_cols=1)
    iron.set_current_device(device)
    src = Path(__file__).resolve().parent / "aie" / "fsr4_ops.cc"
    inc = [config.cxx_header_path(), os.path.join(config.cxx_header_path(), "aie_kernels")]

    # the kernels cache replicated requantisation constants for the widest layer
    rep_blocks = max(l["groups"] * l["nout"] // 8 for l in geo["layers"])

    def fn(name, args):
        return ExternalFunction(name, object_file_name=f"{name}.o", source_file=str(src),
                                arg_types=args, include_dirs=inc,
                                compile_flags=[f"-DFSR4_REP_BLOCKS={rep_blocks}"] + [f"-D{d}" for d in defines])

    def layer(i):
        return Buffer(initial_value=blobs[i], name=f"layer{i}")

    def lty(i):
        return np.ndarray[(blobs[i].size,), np.dtype[np.int32]]

    workers, macs = [], 0
    if op == "k2s2":
        assert sw % 8 == 0
        wo, nout = sw // 2, L[0]["nout"]
        rows_in = ObjectFifo(i8(C * sw), depth=2, name="rows_in")
        rows_out = ObjectFifo(i8(nout * wo), depth=2, name="rows_out")
        k2s2 = fn("fsr4_k2s2", [i8(C * sw), i8(C * sw), lty(0), i8(nout * wo), np.int32])

        def body(of_in, of_out, lay, kern):
          for _ in range_(windows):
            for _ in range_(H // 2):
                r = of_in.acquire(2)
                o = of_out.acquire(1)
                kern(r[0], r[1], lay, o, sw)
                of_in.release(2)
                of_out.release(1)

        workers.append(Worker(body, fn_args=[rows_in.cons(), rows_out.prod(), layer(0), k2s2], stack_size=STACK, tile=Tile(0, 2)))
        in_bytes, out_bytes, skip_bytes = windows * H * C * sw, windows * (H // 2) * nout * wo, 0
        macs = windows * (H // 2) * wo * 4 * C * nout
        out_w, out_h, halo = wo, H // 2, 0
    else:
        assert sw % 4 == 0
        wp = sw + 2
        n_cr = L[0]["groups"] * L[0]["nout"]
        E = L[1]["nout"]
        f_in = ObjectFifo(i8(C * wp), depth=3, name="rows_in")
        f_cr = ObjectFifo(i8((n_cr + C) * wp), depth=2, name="rows_cr")
        f_rl = ObjectFifo(i8((E + C) * wp), depth=2, name="rows_rl")
        f_q = ObjectFifo(i8(C * wp), depth=2, name="rows_q" if op == "fnbct" else "rows_out")

        k3 = fn("fsr4_3x3", [i8(C * wp)] * 3 + [lty(0), i8((n_cr + C) * wp)] + [np.int32] * 3)
        kx = fn("fsr4_expand", [i8((n_cr + C) * wp), lty(1), i8((E + C) * wp)] + [np.int32] * 3)
        kc = fn("fsr4_contract", [i8((E + C) * wp), lty(2), i8(C * wp), np.int32])

        def t2(of_in, of_out, lay, kern):
          for _ in range_(windows):
            r = of_in.acquire(2)
            o = of_out.acquire(1)
            kern(r[0], r[0], r[1], lay, o, wp, C, TOP)
            of_out.release(1)
            for _ in range_(H - 2):
                r = of_in.acquire(3)
                o = of_out.acquire(1)
                kern(r[0], r[1], r[2], lay, o, wp, C, MIDDLE)
                of_in.release(1)
                of_out.release(1)
            r = of_in.acquire(2)
            o = of_out.acquire(1)
            kern(r[0], r[1], r[1], lay, o, wp, C, BOTTOM)
            of_out.release(1)
            of_in.release(2)

        def t3(of_in, of_out, lay, kern):
          for _ in range_(windows):
            for _ in range_(H):
                i = of_in.acquire(1)
                o = of_out.acquire(1)
                kern(i, lay, o, wp, n_cr, C)
                of_in.release(1)
                of_out.release(1)

        def t4(of_in, of_out, lay, kern):
          for _ in range_(windows):
            for _ in range_(H):
                i = of_in.acquire(1)
                o = of_out.acquire(1)
                kern(i, lay, o, wp)
                of_in.release(1)
                of_out.release(1)

        workers += [Worker(t2, fn_args=[f_in.cons(), f_cr.prod(), layer(0), k3], stack_size=STACK, tile=Tile(0, 2)),
                    Worker(t3, fn_args=[f_cr.cons(), f_rl.prod(), layer(1), kx], stack_size=STACK, tile=Tile(0, 3)),
                    Worker(t4, fn_args=[f_rl.cons(), f_q.prod(), layer(2), kc], stack_size=STACK, tile=Tile(0, 4))]
        macs = windows * H * sw * (9 * L[0]["cin"] * L[0]["nout"] * L[0]["groups"] + L[1]["cin"] * E + E * C)
        rows_in, rows_out = f_in, f_q
        in_bytes, skip_bytes, out_bytes = windows * H * C * wp, 0, windows * H * C * wp
        out_w, out_h, halo = wp, H, 1

        if op == "fnbct":
            Co, wo = L[3]["nout"], 2 * sw
            f_skip = ObjectFifo(i8(Co * wo), depth=2, name="rows_skip")
            f_out = ObjectFifo(i8(2 * Co * wo), depth=2, name="rows_out")
            kt = fn("fsr4_ct_add", [i8(C * wp), lty(3), i8(Co * wo), i8(Co * wo), i8(2 * Co * wo), np.int32])

            def t5(of_q, of_skip, of_out, lay, kern):
              for _ in range_(windows):
                for _ in range_(H):
                    q = of_q.acquire(1)
                    s = of_skip.acquire(2)
                    o = of_out.acquire(1)
                    kern(q, lay, s[0], s[1], o, wp)
                    of_q.release(1)
                    of_skip.release(2)
                    of_out.release(1)

            workers.append(Worker(t5, fn_args=[f_q.cons(), f_skip.cons(), f_out.prod(), layer(3), kt], stack_size=STACK, tile=Tile(0, 5)))
            macs += windows * H * sw * 4 * C * Co
            rows_out = f_out
            skip_bytes, out_bytes = windows * 2 * H * Co * wo, windows * H * 2 * Co * wo
            out_w, out_h, halo = wo, 2 * H, 0

    rt = Runtime()
    if skip_bytes:
        with rt.sequence(i8(in_bytes), i8(skip_bytes), i8(out_bytes)) as (a_in, a_skip, a_out):
            rt.start(*workers)
            rt.fill(rows_in.prod(), a_in)
            rt.fill(f_skip.prod(), a_skip)
            rt.drain(rows_out.cons(), a_out, wait=True)
    else:
        with rt.sequence(i8(in_bytes), i8(out_bytes)) as (a_in, a_out):
            rt.start(*workers)
            rt.fill(rows_in.prod(), a_in)
            rt.drain(rows_out.cons(), a_out, wait=True)

    mod = Program(device, rt).resolve_program()
    (out / "fsr4.mlir").write_text(str(mod))
    compile_mlir_module(mod, insts_path=out / "insts.bin", pdi_path=out / "main.pdi",
                        xclbin_path=out / "fsr4.xclbin", work_dir=out, device=device, verbose=False)
    desc = dict(op=op, strips=strips, windows=windows, strip_width=sw, halo=halo, in_bytes=in_bytes, skip_bytes=skip_bytes,
                out_bytes=out_bytes, out_width=out_w, out_rows=out_h, macs=macs)
    # where the pass reads and writes in the model's scratch buffer ([y][x][c] int8)
    for name, t in (("in", inp), ("out", geo["out"]), ("skip", geo.get("skip"))):
        for k in ("w", "h", "c", "offset"):
            desc[f"{name}_{k}"] = t[k] if t else 0
    (out / "design.json").write_text(json.dumps(desc, indent=2))
    print(f"[fsr4] {passdir.name}: {op}, {windows} x strip {sw} of {W}x{H}x{C}, {macs / 1e6:.1f} MMAC per dispatch -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("passdir")
    ap.add_argument("outdir")
    ap.add_argument("--strips", type=int, default=4)
    ap.add_argument("--define", action="append", default=[], metavar="NAME[=VALUE]",
                    help="preprocessor definition for kernel/aie/fsr4_ops.cc")
    ap.add_argument("--windows", type=int, default=1, help="strips per column, run back to back in one dispatch")
    a = ap.parse_args()
    build(a.passdir, a.outdir, a.strips, a.define, a.windows)
