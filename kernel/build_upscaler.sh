#!/usr/bin/env bash
# Build the upscaler IRON design. Requires the mlir-aie virtualenv, as
# kernel/build_kernels.sh does.
#   ./kernel/build_upscaler.sh NETDIR OUTDIR [--scalar]
set -euo pipefail
VENV="${MLIR_AIE_VENV:-$HOME/XRT/.venv312}"
SITE="$VENV/lib/python3.12/site-packages"
[ -d "$SITE/mlir_aie" ] || { echo "mlir_aie not found under $SITE -- set MLIR_AIE_VENV" >&2; exit 1; }
export PATH="/usr/bin:$SITE/mlir_aie/bin:$SITE/llvm-aie/bin:$PATH"
export PYTHONPATH="$SITE/mlir_aie/python:${PYTHONPATH:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$VENV/bin/python" "$HERE/gen_upscaler.py" "$@"
