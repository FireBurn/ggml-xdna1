#!/usr/bin/env python3
"""List the GEMM kernels a GGUF model needs, as SHAPES for build_kernels.sh.

    python3 kernel/shapes_for_model.py model.gguf
    SHAPES="$(python3 kernel/shapes_for_model.py model.gguf)" ./kernel/build_kernels.sh

Requires the `gguf` package (pip install gguf, or use llama.cpp's gguf-py).

A weight is offloadable when, for its MUL_MAT (M = ne1, K = ne0):
  * M and K are both multiples of 64 -- the core tile edge; and
  * all three operands fit the 64 MB device heap together:
        A = M*K bytes, B = M*K bytes, C = M*64*4 bytes
    B is M*K rather than K*64 because the core wants a B tile on every
    (mt, nt, kt) step, so the host replicates it once per M-tile.

Vocabulary projections usually fail the second test (a 256k-row lm_head needs
~590 MB for A alone) and stay on the CPU.
"""

import sys
from collections import Counter

HEAP_BYTES = 64 * 1024 * 1024
TILE = 64
N = 64

try:
    from gguf import GGUFReader
except ImportError:
    sys.exit("need the gguf package: pip install gguf "
             "(or set PYTHONPATH to llama.cpp/gguf-py)")


def main(path, verbose=True):
    reader = GGUFReader(path)
    counts, skipped = Counter(), []

    for t in reader.tensors:
        shape = tuple(int(x) for x in t.shape)
        if len(shape) != 2 or not t.name.endswith(".weight") or "norm" in t.name:
            continue
        K, M = shape
        if M % TILE or K % TILE:
            skipped.append((t.name, M, K, "not a multiple of 64"))
        elif (need := 2 * M * K + M * N * 4) > HEAP_BYTES:
            skipped.append((t.name, M, K, f"A+B+C = {need / 1e6:.0f} MB exceeds the 64 MB heap"))
        else:
            counts[(M, K)] += 1

    if verbose:
        for name, M, K, why in skipped:
            print(f"# CPU fallback: {name} ({M}x{K}) -- {why}", file=sys.stderr)
        covered = sum(counts.values())
        total = covered + len(skipped)
        print(f"# {len(counts)} kernels cover {covered}/{total} weight tensors",
              file=sys.stderr)

    print(" ".join(f"{M},{K},{N}" for M, K in sorted(counts)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
