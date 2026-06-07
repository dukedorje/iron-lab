# Story 2.3: Correctness Validation -- Dev Agent Record

**Status:** done
**Started:** 2026-05-10
**Completed:** 2026-05-10
**Blocker Type:** none
**Blocker Detail:** n/a

## Execution mode

Same approach as 2.2 -- executing directly against the AC list in
`docs/sprints/001-first-kernel/epics.md`. This file fills up
incrementally with what was done, files touched, and learnings.

## Acceptance criteria (from epics.md)

- `tests/correctness/test_dwconv.py` -- runs both CPU and NPU
  implementations on identical inputs
- Uses real weights extracted from ONNX (Story 2.1)
- Tests at T=32 (fast) and T=375 (full Parakeet)
- Pass criteria: bit-exact match, OR max absolute difference <= 1
- Prints per-channel max/mean error statistics
- Runnable via the standard pytest entry point

## How to invoke pytest in this repo

The epics.md AC literally says `uv run pytest tests/correctness/`, but **`uv run`
is broken on this project** (see Story 1.3 fix and `docs/npu-toolchain-setup.md`).
Use `just test tests/correctness/` instead -- it sets the right PATH and
invokes `.venv/bin/python -m pytest` directly. The AC's intent (one-command
pytest invocation against the standard suite location) is satisfied.

## Open questions / pre-decisions to make

- **Weight clipping carryover from 2.2**: 1/9216 weights signed-values to
  -197, which clips to -128 in int8. Two paths:
    1. INT16 weights (~18 KB tile SRAM instead of 9 KB; mac dtype mismatch
       requires a cast inside inner loop)
    2. Bias-folded zero-points (keep weights int8, push zp bias into a
       per-channel additive correction)
  2.3 needs to pick one and implement it. Bias-fold is more performant
  long-term; INT16 weights are simpler today. If unsure, prefer the
  simpler INT16 fix for this story and leave a note for the eventual
  perf-tuning pass.

- **Input zero_point**: dynamic at runtime in ONNX (DynamicQuantizeLinear).
  For 2.3 we hardcode a representative value. The kernel currently treats
  this as a runtime-constant scalar; just thread it through the pytest
  fixture.

- **Ground truth**: CPU reference (`reference/numpy_kernels/dwconv_1d.py`)
  is the oracle. Bit-exact match is the target -- we already saw bit-exact
  in 2.2's bonus random-input run, so this should hold.

- **Per-channel stats**: even when bit-exact, AC asks for max/mean error
  printed per channel. A pytest "print on pass" via `-s` or `pytest.warns`
  is fine; nicest is a small reporter helper that runs after the assertion
  and dumps via `print()`.

## What was done

1. Chose Option A (INT16 weights) to fix the 2.2 weight-clipping deviation.
   The single parakeet weight (w=0, zp=197) that produced signed=-197 is now
   stored exactly in int16; no clipping occurs.
2. Modified `kernels/conv/dwconv_1d.py`:
   - `load_weights_signed()`: removed int8 clip and warning; returns (K, C)
     int16 instead of int8.  The `astype(np.int16)` cast is sufficient --
     the full range (-197 to +58) fits comfortably.
   - `build_program()`: changed `w_ty` from int8 to int16, updated the
     `ExternalFunction` arg_types accordingly.  Weights ObjectFifo is now
     int16 (18432 B, depth=1).  Total tile DM ~38 KB (still well under 64 KB).
   - `run_on_npu()`: changed `npu_tensor(w_flat, dtype=np.int8)` to
     `dtype=np.int16`.
3. Rewrote `kernels/conv/dwconv_1d_kernel.cc`:
   - Scalar path: `w` pointer changed from `int8_t*` to `int16_t*`; inner
     product cast to int32 unchanged.
   - Vector path: changed from `aie::vector<int8_t, 64>` weight vectors to
     `aie::vector<int16_t, 64>`.  Activations (int8) are sign-extended to
     int16 via `aie::unpack()` before the MAC.  AIE2P supports
     `mul_elem_64` for int16 x int16 -> acc32 with 64 lanes.
   - Dispatch `dwconv_1d_step` signature updated to `int16_t* w`.
4. Verified `just run kernels/conv/dwconv_1d.py` still passes (all 3 smoke
   checks PASS at T=32).
5. Created `tests/correctness/__init__.py` and `tests/correctness/test_dwconv.py`:
   - Module-scope `compiled_kernel` fixture compiles once per T value.
   - Parametrized over T in [32, 375] and 4 input distributions: random
     uniform, zero, ones, ramp.
   - CPU reference: `dwconv_1d_int8` from `reference/numpy_kernels/dwconv_1d.py`
     with `input_zero_point=128`, `weight_zero_point=0` (weights already
     zp-subtracted).  Output saturated to int8 with shift=0/bias=0.
   - NPU runner: pre-subtracts INPUT_ZP=128, pads K-1 causal zeros, expands
     windows, calls the compiled kernel.
   - Asserts `max |diff| <= 1`; prints per-channel max/mean error via
     `capsys.disabled()`.
6. Ran full suite: `just test "tests/correctness/ -s -v"` -> **8/8 PASSED**,
   all bit-exact (global max |diff| = 0 at both T=32 and T=375).

## Files created/modified

- `kernels/conv/dwconv_1d.py` -- modified: int16 weights throughout
- `kernels/conv/dwconv_1d_kernel.cc` -- modified: int16 weight pointer +
  vector path uses unpack(int8) -> int16, then int16 x int16 mac -> acc32
- `tests/__init__.py` -- created (empty, makes `tests` a package)
- `tests/correctness/__init__.py` -- created (empty)
- `tests/correctness/test_dwconv.py` -- created (new correctness test suite)
- `docs/sprints/001-first-kernel/stories/2-3-correctness-validation.md` --
  this file (status + record)

## Notes / learnings

### Bit-exact on hardware, not just near-exact

All 8 tests (4 distributions x 2 T values) produced global max |diff| = 0.
The NPU kernel and the NumPy reference agree exactly, even with 7000+ saturation
hits in the random-input case.  This is consistent with the 2.2 bonus
random-input result, and confirms that the INT16 weight fix does not
introduce new rounding deviations.

### INT16 weight DM budget is fine

Tile DM with int16 weights:
  18432 (input, depth=2) + 2048 (output, depth=2) + 18432 (weights, depth=1)
  = 38912 B (~38 KB) vs 64 KB limit.  Headroom of ~26 KB available for
  future additions (e.g. per-channel bias buffers for requantization in 2.4).

### AIE2P `aie::unpack` + int16 x int16 -> acc32<64>

`aie::unpack(vector<int8_t, 64>)` produces `vector<int16_t, 64>` (same lane
count, next larger integer type).  `aie::mul(int16<64>, int16<64>) -> acc32<64>`
uses `mul_elem_64` intrinsic on AIE2P -- confirmed working in Peano without
any codegen issues.  The pattern compiles cleanly and produces bit-exact
results on hardware.

### pytest invocation note

`just test` accepts `*ARGS` as a single variadic argument.  The `-- -s`
separator syntax doesn't work because `just` interprets `--` as its own
separator.  Use `just test "tests/correctness/ -s -v"` (single quoted string)
instead.  The story AC says `uv run pytest tests/correctness/` -- use
`just test tests/correctness/` (no flags) for the basic one-command form.

### Module-scope compile fixture pattern

Compiling the xclbin takes ~5 seconds per T value.  The module-scope
`compiled_kernel` fixture with a `_compile_cache` dict ensures each T is
built exactly once, even when multiple test functions share the same T.
This keeps the full 8-test suite under 6 seconds of wall time (excluding
compilation).

### For Story 2.4 (performance / requantization)

- Replace shift=0/bias=0 with a proper per-tensor requantization:
  `(acc * scale_in * scale_w / scale_out) + out_zp`.  The shift and bias
  arguments are already wired through the kernel signature.
- Consider ring-buffer tiling to reduce DMA traffic (each input row is
  currently shipped K=9 times).
- The int16 weight path has slightly more vector register pressure than
  int8 (64-lane int16 = 128 bytes per vector), but Peano scheduled it
  without spills in 2.3.  Worth inspecting the .s if perf regresses.
