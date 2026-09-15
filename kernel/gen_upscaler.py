#!/usr/bin/env python3
"""TODO step 4: the upscaler as an IRON design on one NPU column.

Four workers, one conv2dk3_ui8 layer per compute tile, chained by ObjectFifos
of image rows. Each worker holds a three-row sliding window: it consumes a
frame row by row and emits one output row per input row, with the kernel's
top/middle/bottom mode giving a zero border above and below. Weights are
Buffers on each tile. The runtime sequence takes (input rows, output rows).

Needs the mlir-aie virtualenv (see kernel/build_kernels.sh):

  MLIR_AIE_VENV=~/XRT/.venv312 ./kernel/build_upscaler.sh NETDIR OUTDIR [--scalar]

NETDIR comes from kernel/upscaler_export.py (net.json, L0-3_wts.bin).

Only a width of 32 gives correct results with the vector kernel (see
kernel/aie/conv2dk3_w.cc); wider frames are cut into 32-px windows, several
per dispatch with --windows, as tests/test-upscaler-frame.cpp and
tests/test-vk-upscaler.cpp do.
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

TOP, MIDDLE, BOTTOM = 0, 1, 2


def build(netdir, outdir, scalar=False, windows=1):
    netdir, out = Path(netdir), Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((netdir / "net.json").read_text())
    W, H, layers = meta["width"], meta["height"], meta["layers"]
    assert W % 4 == 0 and H >= 3, "width must be a multiple of 4 and height at least 3"

    device = dev.from_name("npu1", n_cols=1)
    iron.set_current_device(device)
    src = Path(__file__).resolve().parent / "aie" / "conv2dk3_w.cc"
    inc = [config.cxx_header_path(), os.path.join(config.cxx_header_path(), "aie_kernels")]
    flags = [f"-DCONV2DK3_WIDTH={W}"] + (["-DSCALAR"] if scalar else [])

    def line(ch):
        return np.ndarray[(W * ch,), np.dtype[np.uint8]]

    fifos = [ObjectFifo(line(layers[0]["cin"]), depth=3, name="rows_in")]
    for li, L in enumerate(layers):
        fifos.append(ObjectFifo(line(L["cout"]), depth=3 if li < len(layers) - 1 else 2,
                                name=f"rows_l{li}" if li < len(layers) - 1 else "rows_out"))

    def image(of_in, of_out, wts, conv, cin, cout, shift):
        rows = of_in.acquire(2)
        o = of_out.acquire(1)
        conv(rows[0], rows[0], rows[1], wts, o, W, cin, cout, 3, 3, TOP, shift, 0)
        of_out.release(1)
        for _ in range_(H - 2):
            rows = of_in.acquire(3)
            o = of_out.acquire(1)
            conv(rows[0], rows[1], rows[2], wts, o, W, cin, cout, 3, 3, MIDDLE, shift, 0)
            of_in.release(1)
            of_out.release(1)
        rows = of_in.acquire(2)
        o = of_out.acquire(1)
        conv(rows[0], rows[1], rows[1], wts, o, W, cin, cout, 3, 3, BOTTOM, shift, 0)
        of_out.release(1)
        of_in.release(2)

    # One dispatch carries `windows` independent images of W x H, back to
    # back, each with its own zero border above and below.
    def body(of_in, of_out, wts, conv, cin, cout, shift):
        for _ in range_(windows):
            image(of_in, of_out, wts, conv, cin, cout, shift)

    workers = []
    for li, L in enumerate(layers):
        cin, cout = L["cin"], L["cout"]
        wts_ty = np.ndarray[(9 * cin * cout,), np.dtype[np.int8]]
        conv = ExternalFunction(
            "conv2dk3_ui8", object_file_name=f"conv2dk3_l{li}.o", source_file=str(src),
            arg_types=[line(cin), line(cin), line(cin), wts_ty, line(cout)] + [np.int32] * 8,
            include_dirs=inc, compile_flags=flags, symbol_prefix=f"l{li}_")
        wts = Buffer(initial_value=np.fromfile(netdir / f"L{li}_wts.bin", dtype=np.int8), name=f"wts_l{li}")
        workers.append(Worker(body, fn_args=[fifos[li].cons(), fifos[li + 1].prod(), wts, conv,
                                             cin, cout, L["shift"]],
                              tile=Tile(0, 2 + li)))

    in_ty = np.ndarray[(windows * H * W * layers[0]["cin"],), np.dtype[np.uint8]]
    out_ty = np.ndarray[(windows * H * W * layers[-1]["cout"],), np.dtype[np.uint8]]
    rt = Runtime()
    with rt.sequence(in_ty, out_ty) as (a_in, a_out):
        rt.start(*workers)
        rt.fill(fifos[0].prod(), a_in)
        rt.drain(fifos[-1].cons(), a_out, wait=True)

    mod = Program(device, rt).resolve_program()
    (out / "upscaler.mlir").write_text(str(mod))
    compile_mlir_module(mod, insts_path=out / "insts.bin", pdi_path=out / "main.pdi",
                        xclbin_path=out / "upscaler.xclbin", work_dir=out, device=device, verbose=False)
    macs = windows * sum(H * W * 9 * L["cin"] * L["cout"] for L in layers)
    (out / "design.json").write_text(json.dumps(dict(width=W, height=H, windows=windows, scalar=scalar, macs=macs,
                                                     in_bytes=windows * H * W * layers[0]["cin"],
                                                     out_bytes=windows * H * W * layers[-1]["cout"]), indent=2))
    print(f"[upscaler] {windows} x {W}x{H}, {'scalar' if scalar else 'vector'} conv2dk3, "
          f"{macs / 1e6:.1f} MMAC per dispatch -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("netdir")
    ap.add_argument("outdir")
    ap.add_argument("--scalar", action="store_true", help="use conv2dk3's scalar path")
    ap.add_argument("--windows", type=int, default=1, help="images of width x height per dispatch")
    a = ap.parse_args()
    build(a.netdir, a.outdir, scalar=a.scalar, windows=a.windows)
