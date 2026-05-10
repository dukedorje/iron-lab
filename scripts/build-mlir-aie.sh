#!/usr/bin/env bash
# Build mlir-aie from source against the llvm-aie (Peano) wheel.
#
# Why source: the published v1.3.1 wheel was built against XRT 2.18; we run
# XRT 2.21.75. Wheel APIs and toolchain integration differ — must rebuild.
#
# Prereqs (system): cmake >= 3.20, ninja, lld, gcc/g++ (or clang), git.
# Prereqs (venv):   llvm-aie wheel installed (handled by `uv sync`).
#
# Result: third_party/mlir-aie/install/{bin,lib,python} populated.
# Wire-up: handled by `just wire-mlir-aie` (writes the .pth file).
#
# Long-running: 20-40 min on a laptop.

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
MLIR_AIE_SRC="$REPO_ROOT/third_party/mlir-aie"
VENV="$REPO_ROOT/.venv"

if [[ ! -d "$MLIR_AIE_SRC" ]]; then
  echo "error: $MLIR_AIE_SRC not found. Run 'just fetch-sources' first." >&2
  exit 1
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "error: $VENV/bin/python not found. Run 'just install-deps' first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Sanity check: llvm-aie wheel must be in venv (Peano clang++ comes with it).
PEANO_DIR="$VENV/lib/python3.12/site-packages/llvm-aie"
if [[ ! -x "$PEANO_DIR/bin/clang++" ]]; then
  echo "error: llvm-aie not installed in venv (looked for $PEANO_DIR/bin/clang++)." >&2
  echo "       Run 'just install-deps' first." >&2
  exit 1
fi

cd "$MLIR_AIE_SRC"

# Step 1: download the prebuilt MLIR/LLVM-distro wheel and extract.
if [[ ! -d "my_install/mlir" ]]; then
  echo "==> Downloading MLIR distro wheel (~1.1 GB)"
  mkdir -p my_install
  pushd my_install >/dev/null
  pip download mlir==23.0.0.2026031922+278dba37 \
    -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/mlir-distro
  unzip -qo mlir-*.whl
  popd >/dev/null
fi

# Step 2: build deps inside the venv.
uv pip install nanobind setuptools wheel >/dev/null

# Step 3: configure (skip if build/ already configured).
mkdir -p build
if [[ ! -f "build/build.ninja" ]]; then
  echo "==> Configuring with cmake"
  cmake -GNinja -S . -B build \
    -DCMAKE_PREFIX_PATH="$(realpath my_install/mlir)" \
    -DCMAKE_MODULE_PATH="$(realpath cmake/modulesXilinx)" \
    -DCMAKE_INSTALL_PREFIX="$(realpath install)" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DAIE_ENABLE_BINDINGS_PYTHON=ON \
    -DLLVM_ENABLE_RTTI=OFF \
    "-DAIE_VITIS_COMPONENTS=AIE2;AIE2P" \
    -DAIE_RUNTIME_TARGETS=x86_64 \
    -DPEANO_INSTALL_DIR="$PEANO_DIR" \
    -DLLVM_USE_LINKER=lld \
    -DCMAKE_DISABLE_FIND_PACKAGE_XRT=ON \
    -DCMAKE_DISABLE_FIND_PACKAGE_Vitis=ON
fi

# Step 4: known patch — GCC 15 sequence-point error in AIEDialect.cpp.
# `idx = (++idx) % size` triggers -Wsequence-point (treated as error).
AIE_DIALECT="lib/Dialect/AIE/IR/AIEDialect.cpp"
if [[ -f "$AIE_DIALECT" ]] && grep -q 'idx = (++idx) % size' "$AIE_DIALECT"; then
  echo "==> Applying GCC 15 sequence-point patch to $AIE_DIALECT"
  sed -i 's|idx = (++idx) % size|idx = (idx + 1) % size|' "$AIE_DIALECT"
fi

# Step 5: build & install.
echo "==> ninja install (this is the long step)"
ninja -C build
ninja -C build install

echo "==> Done. Installed to: $MLIR_AIE_SRC/install"
echo "    Wire into venv with: just wire-mlir-aie"
