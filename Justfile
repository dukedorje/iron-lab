# IRON Lab — onboarding & dev tasks
#
# Install just:  pacman -S just  |  cargo install just  |  brew install just
# List recipes:  just            (or `just --list`)
#
# This Justfile is the SUPPORTED way to run NPU code in this repo.
# Why not `uv run`? — see docs/npu-toolchain-setup.md "Why not uv run".

set shell := ["bash", "-euo", "pipefail", "-c"]

# Repo-rooted paths used across recipes. Just expands these at parse time.
mlir_aie_src    := "third_party/mlir-aie"
mlir_aie_inst   := "third_party/mlir-aie/install"
xdna_driver_src := "third_party/xdna-driver"
xrt_src         := "third_party/xrt"
venv            := ".venv"

# All recipes that invoke Python or aiecc need the source-built mlir-aie
# tools on PATH and the venv python first. Centralized here.
export AIE_PATH := absolute_path(mlir_aie_inst / "bin") + ":" + absolute_path(venv / "bin")

# Default: print the menu.
default:
    @just --list

# ─── Run targets (everyday use) ────────────────────────────────────────────

# Run a Python script against the source-built mlir-aie toolchain. Use this in place of `uv run`.
run *ARGS:
    PATH="$AIE_PATH:$PATH" {{venv}}/bin/python {{ARGS}}

# Run the hello-world vector-add example end-to-end on the NPU.
hello:
    @just run examples/hello-vector-add/vector_add.py

# Run pytest with the AIE toolchain on PATH.
test *ARGS:
    PATH="$AIE_PATH:$PATH" {{venv}}/bin/python -m pytest {{ARGS}}

# IRON Lab CLI (doctor / status / load). Built with cargo.
ironlab *ARGS:
    cargo run -q -p ironlab -- {{ARGS}}

# Public site (SvelteKit SSG). Dev server; build with `just site-build`.
site:
    npm --prefix site install
    npm --prefix site run dev

site-build:
    npm --prefix site install
    BASE_PATH=/iron-lab npm --prefix site run build

# NPU diagnostic: PCI device, driver, firmware, MEMLOCK, XRT.
check:
    bash tools/npu-check.sh

# ─── Toolchain install (onboarding) ────────────────────────────────────────
# Full path: install-deps → fetch-sources → build-mlir-aie → build-pyxrt
#            → wire-mlir-aie → install-firmware (sudo) → build-xdna-driver
#            → load-driver (sudo, per boot)
#
# `just install-toolchain` runs the non-sudo userspace half. Driver and
# firmware steps require sudo and are intentionally separate recipes.

# Userspace toolchain install — safe to run on any machine with hardware.
install-toolchain: install-deps fetch-sources build-mlir-aie build-pyxrt wire-mlir-aie
    @echo
    @echo "Userspace toolchain installed."
    @echo "Driver/firmware (sudo) — only on the NPU host:"
    @echo "  just install-firmware    # one-time"
    @echo "  just build-xdna-driver"
    @echo "  just load-driver         # per-boot"
    @echo
    @echo "Verify with:  just check && just hello"

# Install Python deps via uv. Note: mlir-aie is intentionally NOT a uv dep.
install-deps:
    uv sync

# Clone third_party repositories at the revisions in toolchain-pins.toml.
fetch-sources:
    bash scripts/fetch-sources.sh

# Build mlir-aie from source against the llvm-aie (Peano) wheel — long-running (20-40 min).
build-mlir-aie:
    bash scripts/build-mlir-aie.sh

# Build pyxrt against the venv's Python 3.12 (Arch's system pyxrt is for 3.14).
build-pyxrt:
    bash scripts/build-pyxrt.sh

# Build the out-of-tree amdxdna kernel module (re-run after kernel updates).
build-xdna-driver:
    @echo "Building amdxdna out-of-tree (requires kernel headers + gcc)"
    cd {{xdna_driver_src}} && make -C src/driver/amdxdna

# Wire source-built mlir-aie + mlir core bindings into the venv via a .pth file.
wire-mlir-aie:
    rm -rf {{venv}}/lib/python3.12/site-packages/mlir_aie* {{venv}}/lib/python3.12/site-packages/aie.pth
    PTH={{venv}}/lib/python3.12/site-packages/mlir-aie-local.pth; \
    echo "$(realpath {{mlir_aie_inst}})/python" >  "$PTH"; \
    echo "$(realpath {{mlir_aie_src}})/my_install/mlir/python_packages/mlir_core" >> "$PTH"; \
    echo "Wired (see $PTH):"; cat "$PTH"

# ─── Sudo / hardware ──────────────────────────────────────────────────────

# Download the matching NPU firmware (one-time, requires sudo). URL from toolchain-pins.toml.
install-firmware:
    #!/usr/bin/env bash
    set -euo pipefail
    url=$(grep '^firmware_url' toolchain-pins.toml | cut -d'"' -f2)
    dest=$(grep '^firmware_install' toolchain-pins.toml | cut -d'"' -f2)
    echo "Downloading npu.dev.sbin to $dest"
    sudo wget -O "$dest" "$url"

# Swap in the out-of-tree amdxdna driver (per boot, requires sudo).
load-driver:
    @echo "Unloading in-tree amdxdna and loading out-of-tree build…"
    sudo modprobe -r amdxdna || true
    sudo insmod {{xdna_driver_src}}/src/driver/amdxdna/build/driver/amdxdna/amdxdna.ko
    @echo "Driver loaded. Verify with: just check"

# ─── Cleanup ──────────────────────────────────────────────────────────────

# Nuke just the mlir-aie build artifacts (keeps the source clone).
clean-mlir-aie:
    rm -rf {{mlir_aie_src}}/build {{mlir_aie_src}}/install {{mlir_aie_src}}/my_install
    @echo "Cleaned mlir-aie build dirs. Re-run: just build-mlir-aie"

# Wipe the venv. Re-create with `just install-deps`.
clean-venv:
    rm -rf {{venv}}
