#!/usr/bin/env bash
# Compile pyxrt (Python XRT bindings) for the venv's Python 3.12.
#
# Why: the Arch `xrt` package's pyxrt is built for system Python 3.14;
# our venv is Python 3.12 (pinned for mlir-aie wheel compat). ABI mismatch.
#
# Prereqs (system): xrt + xrt-plugin-amdxdna installed, libxrt_coreutil on linker path,
#                   boost headers, c++17-capable compiler.
# Prereqs (repo):   third_party/xrt cloned (handled by `just fetch-sources`).
# Prereqs (venv):   pybind11 (this script installs it).

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
VENV="$REPO_ROOT/.venv"
XRT_SRC="$REPO_ROOT/third_party/xrt"
PY="$VENV/bin/python"
SITE="$VENV/lib/python3.12/site-packages"

if [[ ! -x "$PY" ]]; then
  echo "error: $PY not found. Run 'just install-deps' first." >&2
  exit 1
fi

if [[ ! -d "$XRT_SRC" ]]; then
  echo "error: $XRT_SRC not found. Run 'just fetch-sources' first." >&2
  exit 1
fi

PYBIND_SRC="$XRT_SRC/src/python/pybind11/src/pyxrt.cpp"
if [[ ! -f "$PYBIND_SRC" ]]; then
  echo "error: $PYBIND_SRC not found." >&2
  echo "       The XRT clone may be on the wrong branch (need 2024.2)." >&2
  exit 1
fi

if [[ ! -f "/usr/include/xrt/xrt_device.h" ]]; then
  echo "error: XRT headers not found at /usr/include/xrt/." >&2
  echo "       Install with: pacman -S xrt" >&2
  exit 1
fi

uv pip install pybind11 >/dev/null

# shellcheck disable=SC2046
PYBIND_INCLUDES=$("$PY" -m pybind11 --includes)

OUT="$SITE/pyxrt.cpython-312-x86_64-linux-gnu.so"

echo "==> Compiling pyxrt for Python 3.12"
# shellcheck disable=SC2086
c++ -O2 -shared -std=c++17 -fPIC \
  $PYBIND_INCLUDES \
  -I/usr/include -I/usr/include/xrt \
  "$PYBIND_SRC" \
  -L/usr/lib -lxrt_coreutil -luuid -lpthread \
  -o "$OUT"

echo "==> Built: $OUT"
"$PY" -c "import pyxrt; print('  pyxrt importable, version:', pyxrt.__doc__ or 'n/a')"
