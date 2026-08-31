#!/usr/bin/env bash
# Clone third_party sources at the revisions in toolchain-pins.toml.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PINS="$ROOT/toolchain-pins.toml"

pin() {
    grep -E "^$1[[:space:]]*=" "$PINS" | head -1 | cut -d'"' -f2
}

clone_at() {
    local dest="$1" url="$2" rev="$3"
    shift 3
    mkdir -p "$(dirname "$dest")"
    if [[ ! -d "$dest/.git" ]]; then
        git clone "$@" "$url" "$dest"
    fi
    git -C "$dest" fetch origin
    git -C "$dest" fetch origin "$rev" 2>/dev/null || true
    git -C "$dest" checkout --detach "$rev"
    if [[ -f "$dest/.gitmodules" ]]; then
        git -C "$dest" submodule update --init --recursive
    fi
}

mlir_url="$(pin mlir_aie_git)"
mlir_rev="$(pin mlir_aie_rev)"
xdna_url="$(pin xdna_driver_git)"
xdna_rev="$(pin xdna_driver_rev)"
xrt_url="$(pin xrt_git)"
xrt_rev="$(pin xrt_rev)"

clone_at "$ROOT/third_party/mlir-aie" "$mlir_url" "$mlir_rev"
clone_at "$ROOT/third_party/xdna-driver" "$xdna_url" "$xdna_rev" --recursive
clone_at "$ROOT/third_party/xrt" "$xrt_url" "$xrt_rev"

echo "third_party at pinned revisions:"
echo "  mlir-aie     $mlir_rev"
echo "  xdna-driver  $xdna_rev"
echo "  xrt          $xrt_rev"
