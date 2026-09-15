#!/usr/bin/env python3
"""One-core IRON design for kernel/aie/opcost.cc (see tests/test-aie-opcost.cpp).

  ./kernel/build_opcost.sh OUTDIR
"""
import os
import sys
from pathlib import Path

import numpy as np
import aie.iron as iron
from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.device.tile import Tile
from aie.iron.kernel import ExternalFunction
import aie.iron.device as dev
from aie.utils import config
from aie.utils.compile import compile_mlir_module

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
for stale in out.glob("opcost*"):
    stale.unlink()
device = dev.from_name("npu1", n_cols=1)
iron.set_current_device(device)
ty = np.ndarray[(4,), np.dtype[np.int32]]
src = Path(__file__).resolve().parent / "aie" / "opcost.cc"
inc = [config.cxx_header_path(), os.path.join(config.cxx_header_path(), "aie_kernels")]
k = ExternalFunction("fsr4_opcost", object_file_name="opcost.o", source_file=str(src), arg_types=[ty, ty], include_dirs=inc)
fin, fout = ObjectFifo(ty, depth=1, name="cmd"), ObjectFifo(ty, depth=1, name="res")


def body(of_in, of_out, kern):
    i = of_in.acquire(1)
    o = of_out.acquire(1)
    kern(i, o)
    of_in.release(1)
    of_out.release(1)


w = Worker(body, fn_args=[fin.cons(), fout.prod(), k], stack_size=0x2000, tile=Tile(0, 2))
rt = Runtime()
with rt.sequence(ty, ty) as (a, b):
    rt.start(w)
    rt.fill(fin.prod(), a)
    rt.drain(fout.cons(), b, wait=True)
mod = Program(device, rt).resolve_program()
compile_mlir_module(mod, insts_path=out / "insts.bin", pdi_path=out / "main.pdi", xclbin_path=out / "x.xclbin",
                    work_dir=out, device=device, verbose=False)
print("built", out)
