# NPU Toolchain Setup

## Quick start

```bash
# 1. Install just (Arch):  pacman -S just
# 2. Onboard:
just install-deps        # uv sync — Python deps (numpy, onnx, llvm-aie, …)
just fetch-sources       # clones mlir-aie, xdna-driver, XRT into third_party/
just build-mlir-aie      # ~20-40 min source build
just build-pyxrt         # compiles pyxrt for venv Python 3.12
just wire-mlir-aie       # writes .pth file pointing at the source build

# Hardware-specific (sudo, only on an NPU host):
just install-firmware    # one-time
just build-xdna-driver
just load-driver         # per-boot

# 3. Verify:
just check               # NPU diagnostic
just hello               # vector add on NPU — should print "PASS"
```

`just install-toolchain` chains the userspace steps above. `just --list` shows
all recipes. The Justfile is the supported entry point — see also "Why not
`uv run`" below.

## Why not `uv run`

`uv run python …` resyncs from `uv.lock` on every invocation. Earlier this
project listed `mlir-aie` (the v1.3.1 wheel) as a uv dependency, which meant
`uv run` would reinstall the wheel and shadow our source build via the
`aie.pth` file the wheel ships. Symptom: `AttributeError: type object
'AnyComputeTile' has no attribute 'col'` at MLIR generation.

Fix shipped: `mlir-aie` was removed from `pyproject.toml` (the wheel can't
work here anyway — it was built against XRT 2.18, we run 2.21.75). The
source build at `third_party/mlir-aie/install/` is wired into the venv via
`mlir-aie-local.pth`, and `just run …` uses `.venv/bin/python` directly with
the right `PATH`, never `uv run`.

## Hardware

Supported **programming** target: **NPU6 / Krackan Point** (PCI `1022:17f0` rev `0x20`). Doctor will *detect* Phoenix (`1502`), Strix (`17f0` rev `10`), and Halo (rev `11`) but those are not a compile/load guarantee.

This tree was proven on a Framework Laptop 16, kernel 6.19, XRT 2.21.75. Distro is not part of the identity — `ironlab doctor` branches hints on apt / dnf / pacman / zypper.

## Component Stack

The NPU requires four aligned components:

| Component | Version | Source |
|-----------|---------|--------|
| **Kernel driver** (amdxdna.ko) | 2.21.75 (out-of-tree) | Built from `github.com/amd/xdna-driver` tag `2.21.75` |
| **XRT** (libxrt_coreutil) | 2.21.75 | Arch `xrt` package |
| **XRT XDNA plugin** (libxrt_driver_xdna) | 2.21.75 | Arch `xrt-plugin-amdxdna` package |
| **mlir-aie** (IRON compiler) | main (built from source) | `github.com/Xilinx/mlir-aie` |
| **Peano** (llvm-aie, LLVM for AIE cores) | 21.0.0 | Wheel from `github.com/Xilinx/llvm-aie/releases/nightly` |
| **pyxrt** (Python XRT bindings) | 2.21.75 | Compiled from XRT source against Python 3.12 |

### Why the in-tree driver doesn't work

Kernel 6.19 ships `amdxdna_accel_driver 0.6.0` in-tree. This driver's mailbox
protocol is incompatible with XRT 2.21.75 userspace -- kernel dispatch returns
`EINVAL` (-22) in the mailbox callback, causing `ERT_CMD_STATE_ABORT`. The
out-of-tree driver from `amd/xdna-driver` at tag `2.21.75` is version-matched
to the XRT packages.

### Firmware

The Arch `linux-firmware-other` package ships `npu.sbin` v1.0.0.63, but the
out-of-tree driver expects `npu.dev.sbin` (different name AND different binary).
The correct firmware is downloaded from the xdna-driver's `tools/info.json`:

```
https://gitlab.com/kernel-firmware/drm-firmware/-/raw/amd-ipu-staging/amdnpu/17f0_10/1.7_npu.sbin.1.1.2.64
```

Saved to `/lib/firmware/amdnpu/17f0_10/npu.dev.sbin` (430KB, uncompressed).

## Build Locations

All builds live under `third_party/` (gitignored):

```
third_party/
  mlir-aie/           # mlir-aie built from source
    install/          # binaries, Python packages
    my_install/mlir/  # pre-built MLIR/LLVM wheel (1.1GB)
    build/            # cmake build dir
  xdna-driver/        # out-of-tree kernel module
    src/driver/amdxdna/build/driver/amdxdna/amdxdna.ko
```

## Driver Swap Procedure

### First-time firmware setup

```bash
# Download the correct firmware (only needed once)
sudo wget -O /lib/firmware/amdnpu/17f0_10/npu.dev.sbin \
  "https://gitlab.com/kernel-firmware/drm-firmware/-/raw/amd-ipu-staging/amdnpu/17f0_10/1.7_npu.sbin.1.1.2.64"
```

### Load the out-of-tree driver (per boot)

```bash
# Unload the in-tree driver
sudo modprobe -r amdxdna

# Load the out-of-tree one
sudo insmod third_party/xdna-driver/src/driver/amdxdna/build/driver/amdxdna/amdxdna.ko
```

### Persist across reboots (optional)

```bash
# Blacklist the in-tree driver
echo "blacklist amdxdna" | sudo tee /etc/modprobe.d/blacklist-amdxdna.conf

# Auto-load the out-of-tree one (copy to extra modules)
sudo cp third_party/xdna-driver/src/driver/amdxdna/build/driver/amdxdna/amdxdna.ko \
  /lib/modules/$(uname -r)/extra/
sudo depmod
echo "amdxdna" | sudo tee /etc/modules-load.d/amdxdna.conf
```

**Note**: The out-of-tree module must be rebuilt after kernel updates.

## pyxrt Build

The system `pyxrt` is built for Python 3.14 (Arch's default). Our venv uses
Python 3.12 (pinned for mlir-aie wheel compat). We compile pyxrt from XRT
source against 3.12:

```bash
# Requires: pybind11 in venv, boost headers, libxrt_coreutil
uv pip install pybind11

c++ -O2 -shared -std=c++17 -fPIC \
  $(.venv/bin/python -m pybind11 --includes) \
  -I/usr/include -I/usr/include/xrt \
  /tmp/xrt-src/src/python/pybind11/src/pyxrt.cpp \
  -L/usr/lib -lxrt_coreutil -luuid -lpthread \
  -o .venv/lib/python3.12/site-packages/pyxrt.cpython-312-x86_64-linux-gnu.so
```

XRT source: `github.com/Xilinx/XRT` branch `2024.2`

## mlir-aie Build

Built from source to match XRT 2.21.75 (the v1.3.1 wheel was built against
XRT 2.18.0).

```bash
cd third_party/mlir-aie

# Activate venv (cmake must find Python 3.12)
source .venv/bin/activate

# Download and extract MLIR wheel
mkdir -p my_install && cd my_install
pip download mlir==23.0.0.2026031922+278dba37 \
  -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/mlir-distro
unzip -q mlir-*.whl
cd ..

# Build deps: cmake, ninja, lld, nanobind, setuptools, wheel
uv pip install nanobind setuptools wheel

# Configure (disable XRT/Vitis/aiebu cmake packages -- not needed at build time)
# Note: temporarily hide /usr/share/cmake/AIEBU before cmake if it picks it up
mkdir -p build && cd build
cmake -GNinja \
  -DCMAKE_PREFIX_PATH=$(realpath ../my_install/mlir) \
  -DCMAKE_MODULE_PATH=../cmake/modulesXilinx \
  -DCMAKE_INSTALL_PREFIX=../install \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DAIE_ENABLE_BINDINGS_PYTHON=ON \
  -DLLVM_ENABLE_RTTI=OFF \
  "-DAIE_VITIS_COMPONENTS=AIE2;AIE2P" \
  -DAIE_RUNTIME_TARGETS=x86_64 \
  -DPEANO_INSTALL_DIR=$VIRTUAL_ENV/lib/python3.12/site-packages/llvm-aie \
  -DLLVM_USE_LINKER=lld \
  -DCMAKE_DISABLE_FIND_PACKAGE_XRT=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_Vitis=ON \
  ..

# Build and install
ninja && ninja install
```

### Fix: AIEDialect.cpp UB warning

GCC 15 flags `idx = (++idx) % size` as `-Wsequence-point` (treated as error).
Fix: change to `idx = (idx + 1) % size` at line 2383.

### Wiring into the venv

```bash
# Remove old wheel
rm -rf .venv/lib/python3.12/site-packages/mlir_aie*

# Add pth file pointing to local build
echo "$PWD/third_party/mlir-aie/install/python" \
  > .venv/lib/python3.12/site-packages/mlir-aie-local.pth
```

## Running Examples

The venv's `bin/` and mlir-aie's `install/bin/` must be on PATH for `aiecc`:

```bash
PATH="third_party/mlir-aie/install/bin:$PWD/.venv/bin:$PATH" \
  python examples/hello-vector-add/vector_add.py
```

## Known Issues

- **SequentialPlacer removed**: The new mlir-aie deprecates `aie.iron.placers.SequentialPlacer`. Use `program.resolve_program()` with no arguments.
- **npu_tensor dtype**: `aie.utils.tensor()` defaults to `np.uint32`. Pass `dtype=` explicitly for non-uint32 data.
