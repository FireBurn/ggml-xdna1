#!/usr/bin/env python3
"""Regenerate src/xdna1-template.h from one compiled kernel.

Only needed when the core loop in gen_gemm.py changes. Deploying, and adding
new GEMM shapes, needs neither this script nor mlir-aie -- see
src/xdna1-kernel.cpp, which patches this template at runtime.

    python3 kernel/make_template.py kernels/gemm_384x2048x64
"""
import sys, textwrap
from pathlib import Path

TEMPLATE_M, TEMPLATE_K, TEMPLATE_N = 384, 2048, 64


def carr(name, data):
    body = "\n".join(textwrap.wrap(", ".join(f"0x{b:02x}" for b in data), 92,
                                   initial_indent="    ", subsequent_indent="    "))
    return f"static const unsigned char {name}[] = {{\n{body}\n}};\n"


def main(src):
    d = Path(src)
    pdi, ins = (d / "main.pdi").read_bytes(), (d / "insts.bin").read_bytes()
    if len(pdi) != 4096:
        sys.exit(f"template PDI must be 4096 bytes (got {len(pdi)}); build "
                 f"M={TEMPLATE_M} K={TEMPLATE_K} N={TEMPLATE_N}")
    out = Path(__file__).resolve().parent.parent / "src" / "xdna1-template.h"
    out.write_text(f'''#pragma once
// GENERATED -- do not edit. Produced from a single mlir-aie build by
// kernel/make_template.py; see docs/kernel-generation.md.
//
// Template kernel: M={TEMPLATE_M}, K={TEMPLATE_K}, N={TEMPLATE_N}. Every other shape is
// this blob with three integers patched, which is why the Python generator is
// not needed to deploy or to add a shape.

#include <cstddef>

namespace ggml_xdna1 {{

{carr("XDNA1_TEMPLATE_PDI", pdi)}
{carr("XDNA1_TEMPLATE_INSTS", ins)}
static const size_t XDNA1_TEMPLATE_PDI_LEN   = sizeof(XDNA1_TEMPLATE_PDI);
static const size_t XDNA1_TEMPLATE_INSTS_LEN = sizeof(XDNA1_TEMPLATE_INSTS);

}} // namespace ggml_xdna1
''')
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "kernels/gemm_384x2048x64")
