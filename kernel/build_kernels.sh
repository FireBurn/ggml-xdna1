#!/usr/bin/env bash
# Compile AIE2 GEMM kernels. Requires an mlir-aie install (mlir_aie + llvm-aie
# wheels); point MLIR_AIE_VENV at the virtualenv holding them.
set -euo pipefail

VENV="${MLIR_AIE_VENV:-$HOME/XRT/.venv312}"
SITE="$VENV/lib/python3.12/site-packages"
[ -d "$SITE/mlir_aie" ] || { echo "mlir_aie not found under $SITE -- set MLIR_AIE_VENV" >&2; exit 1; }

export PATH="/usr/bin:$SITE/mlir_aie/bin:$SITE/llvm-aie/bin:$PATH"
export PYTHONPATH="$SITE/mlir_aie/python:${PYTHONPATH:-}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT_DIR:-$HERE/../kernels}"
mkdir -p "$OUT"

# Shapes are (M K N). N=64 is the narrowest the 4x8x8 MMUL geometry tiles to.
SHAPES="${SHAPES:-64,512,64 512,512,64 1024,1024,64 2304,2304,64}"
for sh in $SHAPES; do
    IFS=, read -r M K N <<< "$sh"
    d="$OUT/gemm_${M}x${K}x${N}"
    if [ -f "$d/insts.bin" ]; then echo "skip  ${M}x${K}x${N} (built)"; continue; fi
    echo "build ${M}x${K}x${N}"
    "$VENV/bin/python" "$HERE/gen_gemm.py" -M "$M" -K "$K" -N "$N" -o "$d" >/dev/null
done
echo "kernels in $OUT"
