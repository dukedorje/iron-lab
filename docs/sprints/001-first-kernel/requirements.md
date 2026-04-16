# Sprint 001: First Kernel — Requirements

## Functional Requirements

### FR-1: Toolchain installation on Arch Linux
Install mlir-aie/IRON on Arch Linux (kernel 6.19) with a working Python environment. The installation must support IRON Python API, Peano (open-source LLVM-AIE) compilation, and xclbin generation. No dependency on Vitis/Chess proprietary tools.

### FR-2: NPU hardware verification
Confirm XDNA2 NPU is present and accessible: PCI device enumerated, firmware loaded, `/dev/accel/accel0` exists, amdxdna driver probed successfully. Produce a diagnostic report capturing: lspci output, dmesg amdxdna lines, firmware file verification, XRT version.

### FR-3: Trivial IRON hello-world
Run a minimal IRON program (vector add or scalar multiply) on the NPU that exercises the full path: Python IRON script → MLIR-AIE lowering → Peano compilation → xclbin packaging → XRT device load → execute → read result. Verify output against expected value.

### FR-4: Depthwise conv 1D kernel
Implement a depthwise conv 1D operator on the NPU via IRON:
- Channels: 1024, kernel_size: 9, groups: 1024 (each channel independent)
- Input: INT8 tensor (T, 1024) where T is configurable (start with T=32 for testing, scale to T=375)
- Weights: INT8 tensor (1024, 9), loaded once as stationary data
- Output: INT8 tensor (T, 1024)
- Stationarity: weight-stationary (weights resident in tile SRAM, input streams via FIFO)

### FR-5: CPU reference implementation
Implement the same depthwise conv 1D in Python/NumPy as a ground truth. Must accept the same INT8 inputs and produce the same INT8 outputs (accounting for integer arithmetic rounding).

### FR-6: Correctness validation
Compare NPU output against CPU reference. Pass criteria: bit-exact match for INT8 arithmetic, OR maximum absolute difference ≤ 1 (to account for potential rounding differences in accumulator truncation).

### FR-7: Performance measurement (OpStats)
Collect and report for the depthwise conv kernel:
- Wall-clock time (host-side, including DMA setup)
- Cycle count (if accessible via AIE profiling counters)
- Analytical prediction (computed before running, from MACs ÷ throughput and bytes ÷ bandwidth)
- Prediction vs measurement comparison with gap explanation

## Non-Functional Requirements

### NFR-1: Reproducibility
All steps must be documented in a script or Makefile. Another developer with the same hardware should be able to reproduce the result by running one command.

### NFR-2: No proprietary dependencies
The full path must work with open-source tools only: Peano (not xchessccc), mlir-aie (not Vitis), linux-firmware (not AMD private blobs).

### NFR-3: Clean project structure
New files go in the project layout from `docs/architecture.md`: kernels/ for IRON Python, reference/ for CPU NumPy, tools/ for benchmark/profiling scripts, tests/ for correctness comparisons.

## Out of scope

- Dense GEMM kernel (Phase 1, next sprint)
- Softmax / exp() approximation (Phase 2)
- Full conformer block (Phase 3)
- Streaming / chunked inference
- Rust crate / morphist integration
- Session type checking for FIFOs
- Solver-aided scheduling
- Multi-tile depthwise conv (start with 1 tile; multi-tile is an extension if time permits)

## Constraints

- Hardware: AMD Ryzen AI with XDNA2 (NPU4/5/6), Arch Linux, kernel 6.19
- Toolchain: mlir-aie ≥ v1.2.0, Peano compiler, XRT
- Model reference: encoder weights from `~/.local/share/ai.morphist.desktop/models/parakeet-tdt-0.6b-v2-int8/encoder-model.int8.onnx`
