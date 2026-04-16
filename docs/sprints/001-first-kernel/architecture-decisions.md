# Sprint 001: First Kernel — Architecture Decisions

## AD-1: Python environment via uv

**Decision:** Use `uv` for all Python dependency management. Initialize with `uv init` in the parakeet-aie repo root. Add mlir-aie wheel as a dependency.

**Rationale:** Project standard. No pip, conda, or bare venv.

## AD-2: Single tile first, multi-tile as stretch

**Decision:** Implement depthwise conv on 1 tile. All 1024 channels on one tile, input streamed via ObjectFifo with depth=2. Multi-tile (4 tiles, 256 channels each) is a stretch goal only if single-tile works cleanly.

**Rationale:** Minimize variables when validating an untested toolchain on an untested platform. Debug the toolchain, not the kernel.

## AD-3: Peano compiler, no proprietary tools

**Decision:** Use Peano (open LLVM-AIE) exclusively. No xchessccc, no Vitis. If Peano cannot compile our kernel, file an issue rather than installing proprietary tools.

**Rationale:** NFR-2 (no proprietary dependencies). The mlir-aie project documents Peano as sufficient for AIE2P/XDNA2.

## AD-4: INT8 data path matches ONNX checkpoint

**Decision:** Use INT8 (UINT8 weights, INT8 activations) throughout, matching the quantization already present in the ONNX checkpoint. Do not convert to BF16 or FP16.

**Rationale:** The shipped model is INT8. AIE's sweet spot is 64 MACs/cycle at INT8. Converting to a different precision would add complexity and lose performance for no reason. If the i8 arith.muli issue (mlir-aie #2937 / April 2026 filing) blocks us, fall back to INT16 rather than BF16.

## AD-5: Extract real weights from ONNX for testing

**Decision:** Extract the actual depthwise conv weights from `encoder-model.int8.onnx` for use in the NPU kernel test. Don't use random weights — use the model's trained weights so the test is maximally realistic.

**Rationale:** Real weights exercise real value distributions. Random INT8 weights might mask overflow/underflow issues that real trained weights expose.

## AD-6: Project file structure follows architecture.md

**Decision:** Place files per the existing architecture doc:
- `kernels/conv/dwconv_1d.py` — IRON kernel script
- `reference/numpy_kernels/dwconv_1d.py` — CPU reference
- `tools/bench/dwconv_bench.py` — benchmark harness
- `tests/correctness/test_dwconv.py` — NPU vs CPU comparison
- `pyproject.toml` (uv-managed) at repo root

## AD-7: Krackan Point (NPU6) as primary target

**Decision:** Target NPU6 (Krackan Point, PCI `1022:17f0` rev 0x20). This is the hardware we have. NPU6 uses the same firmware path as NPU4 (Strix Point) and should be functionally identical for our purposes. If any NPU6-specific issues arise, document them.

**Hardware confirmed:**
- Device: `amdxdna 0000:c3:00.1`
- Driver: `amdxdna_accel_driver 0.6.0` (in-tree, kernel 6.19)
- Device node: `/dev/accel/accel0` (crw-rw-rw-)
- Firmware: `amdnpu/17f0_10/` present in linux-firmware-other
