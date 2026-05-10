# Sprint 001: First Kernel — Epics & Stories

## Epic 1: Toolchain & Hardware Validation

Status: done

**Goal:** Prove the full path works: uv env → mlir-aie → IRON → Peano → xclbin → XRT → NPU → correct result.

### Story 1.1: Project Python environment setup

**As a** developer, **I want** a working uv-managed Python environment with mlir-aie installed, **so that** I can import IRON and run compilation scripts.

**Acceptance criteria:**
- `uv init` in repo root with Python 3.12 (or compatible with mlir-aie wheels)
- `uv add` mlir-aie wheel (from GitHub release or PyPI)
- `uv run python -c "import aie; print('ok')"` succeeds
- `.python-version` and `pyproject.toml` committed
- `.gitignore` includes `.venv/`, `__pycache__/`, `build/`, `*.xclbin`

**Notes:** mlir-aie wheels are published on GitHub releases, not PyPI. May need `uv add --url` or a local wheel path. If the wheel doesn't work on Arch (glibc mismatch), fall back to building from source — document what happens.

### Story 1.2: NPU device verification script

**As a** developer, **I want** a diagnostic script that confirms the NPU is accessible and ready, **so that** I have a baseline before attempting kernel execution.

**Acceptance criteria:**
- Script at `tools/firmware-check.sh` (or Python equivalent)
- Checks: lspci for `17f0`, `/dev/accel/accel0` exists, firmware files present, dmesg shows clean amdxdna probe
- Outputs a pass/fail summary
- Documents the DefaultLimitMEMLOCK=infinity requirement (from XDNA2 research) and checks whether it's set

**Notes:** The XDNA2 research identified `DefaultLimitMEMLOCK=infinity` in `/etc/systemd/system.conf` as a prerequisite. Verify this is set on our machine.

### Story 1.3: Hello-world IRON program on NPU

**As a** developer, **I want** a trivial IRON program (vector add) running on the NPU and producing a correct result, **so that** the full compilation and execution path is proven before writing real kernels.

**Acceptance criteria:**
- `examples/hello-vector-add/` directory with IRON Python script
- Adds two INT8 vectors of length 1024 on 1 tile
- Result read back to host and compared against NumPy
- Bit-exact match
- Script prints: "NPU vector add: PASS" or "FAIL: expected X got Y"

**Notes:** Adapt from mlir-aie programming guide examples. This is the most important story in the sprint — if it fails, everything else is blocked. Expect to debug driver permissions, XRT version mismatches, and possibly mlir-aie import errors here.

---

## Epic 2: Depthwise Conv 1D Kernel

Status: in-progress

**Goal:** Implement, validate, and measure the first real Parakeet operator on the NPU.

### Story 2.1: CPU reference implementation

**As a** developer, **I want** a NumPy depthwise conv 1D that matches the ONNX operator semantics, **so that** I have ground truth for NPU correctness testing.

**Acceptance criteria:**
- `reference/numpy_kernels/dwconv_1d.py` with function `dwconv_1d(input: np.ndarray, weights: np.ndarray) -> np.ndarray`
- Input: (T, 1024) INT8, Weights: (1024, 9) INT8, Output: (T, 1024) INT8 (or INT32 accumulator, truncated)
- Tested against a known-good ONNX runtime execution of the same weights + synthetic input
- Weight extraction script that pulls the depthwise conv weights from `encoder-model.int8.onnx`

**Notes:** INT8 convolution accumulates into INT32 then truncates. The accumulator behavior must match AIE's behavior — document the rounding/truncation rule explicitly.

### Story 2.2: Depthwise conv 1D IRON kernel (single tile)

**As a** developer, **I want** an IRON kernel implementing depthwise conv 1D on one AIE tile, **so that** we have a working NPU operator for the first time.

**Acceptance criteria:**
- `kernels/conv/dwconv_1d.py` — IRON script implementing:
  - 1 compute tile, weight-stationary
  - Weights (9 × 1024, INT8) loaded once into tile SRAM as stationary data
  - Input (T × 1024, INT8) streamed in via ObjectFifo, depth=2
  - Output (T × 1024, INT8) streamed out via ObjectFifo, depth=2
  - Start with T=32 (small, fast iteration), parameterize for T=375
- C++ tile kernel using `aie::vector<int8_t, 64>` intrinsics for the inner loop
- Compiles to xclbin via Peano (no xchessccc)
- Runs on NPU via XRT, result read back to host

**Notes:** This is the core story. The three-layer view: Algorithm = depthwise conv pure function. Schedule = weight-stationary, 1 tile, 1024 channels. Routing = 1 input FIFO (shim→tile), 1 output FIFO (tile→shim), weights loaded at init.

### Story 2.3: Correctness validation

**As a** developer, **I want** automated comparison of NPU output vs CPU reference, **so that** I can trust the kernel produces correct results.

**Acceptance criteria:**
- `tests/correctness/test_dwconv.py` — runs both CPU and NPU implementations on identical inputs
- Uses real weights extracted from ONNX (Story 2.1)
- Tests at T=32 (fast) and T=375 (full Parakeet)
- Pass criteria: bit-exact match, OR max absolute difference ≤ 1
- Prints per-channel max/mean error statistics
- Runnable via `uv run pytest tests/correctness/`

### Story 2.4: Performance measurement & prediction

**As a** developer, **I want** analytical performance prediction AND measured OpStats for the depthwise conv kernel, **so that** we establish the predict→measure→explain loop from day one.

**Acceptance criteria:**
- `tools/bench/dwconv_bench.py` — runs the kernel N times, collects:
  - Wall-clock time (host-side)
  - Cycle count (if available via AIE profiling API)
  - Throughput (frames/sec, MACs/sec)
- `docs/sprints/001-first-kernel/perf-prediction.md` — written BEFORE measurement:
  - Compute cycles = T × 9 × 1024 / 64 MACs_per_cycle
  - DMA cycles = T × 1024 × 2 (in+out) / DMA_bandwidth
  - Predicted total = max(compute, DMA) with ping-pong
  - Expected MAC utilization
- After measurement: append actual numbers and gap analysis to the prediction doc

**Notes:** The gap between prediction and measurement is the most valuable output of this story. It calibrates our cost model for every future kernel.

---

## Story dependency graph

```
1.1 (uv env) ──→ 1.2 (NPU check) ──→ 1.3 (hello vector add)
                                            │
                                            ▼
                  2.1 (CPU reference) ──→ 2.2 (IRON kernel) ──→ 2.3 (correctness)
                                                                      │
                                                                      ▼
                                                                2.4 (perf measurement)
```

Stories 1.1, 1.2, and 2.1 can start in parallel. 1.3 depends on 1.1+1.2. 2.2 depends on 1.3 (proven toolchain) and 2.1 (reference to test against). 2.3 and 2.4 depend on 2.2.
