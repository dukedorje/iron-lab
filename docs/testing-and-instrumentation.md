# Testing and Instrumentation

> **Claim:** for hardware-adjacent code, instrumentation is not a nice-to-have layered on top — it *is* the development loop. This document describes how we test, how we profile, and how those two things are the same thing.

## The problem with testing NPU code the normal way

Unit tests work for pure functions. They struggle with anything that depends on a device because:

1. **You can't run the tests on CI without the hardware** (or you can, but only after building a simulator, which is a project in itself).
2. **"Correct" and "fast" are separate questions**, and passing correctness doesn't tell you whether your kernel is 5% or 95% of the theoretical peak.
3. **Regressions are silent.** A 20% perf regression from a bad DMA schedule won't fail any test unless you wrote one that catches it.
4. **Intermediate state is invisible** unless you specifically expose it. When a kernel produces wrong output, the failure point could be the input layout, the weight layout, the DMA transfer, the compute kernel itself, or the output gather — and by default you can't see any of them.

The response is not to write more tests. It's to make every kernel **observable from the moment it exists**, so that when a bug or a perf cliff shows up, you already have the data you need to explain it.

## Three classes of tests

### 1. Correctness

**Question:** does the NPU produce the same output as a known-good reference for the same input?

**How:**
- For each kernel, a Python-side test that (a) generates a deterministic input tensor, (b) computes the expected output using NumPy, (c) runs the NPU kernel, (d) compares bit-exact (for integer ops) or within tolerance (for float ops).
- Per-layer Rust tests for composed operators: take a fixed input, run layer-by-layer, compare each intermediate tensor against the reference.
- End-to-end integration tests: run a golden audio file through the full pipeline, compare the transcript token-by-token against a reference transcript.

**Reference sources:**
- `reference/numpy_kernels/` — hand-rolled NumPy implementations of each op. These are the layer-level ground truth. They are allowed to be slow; they are not allowed to be wrong.
- `reference/nemo_reference.py` — the NeMo `parakeet-tdt-0.6b-v2` model running on CPU. This is the end-to-end ground truth for transcription.
- `tests/golden_audio/` — a small, fixed set of LibriSpeech dev-clean samples + their expected transcripts. Committed to the repo so tests are reproducible without network access.

**Tolerance policy:**
- Integer kernels: bit-exact. No exceptions.
- Float kernels: absolute tolerance `1e-4` for bf16, `1e-6` for fp32. Relative tolerance `1e-3` / `1e-5`. If a kernel genuinely needs a looser bound, the test comment must explain why.
- End-to-end transcripts: first compare tokens; if tokens diverge, compare WER. WER regression is a test failure.

### 2. Performance

**Question:** is this kernel achieving an acceptable fraction of peak hardware throughput, and is that fraction stable over time?

**How:**
- Every kernel has an accompanying microbenchmark in `tools/bench/`.
- Benchmark output is structured JSON: `{kernel, tile_count, cycles, achieved_ops, peak_ops, pct_utilization, dma_wait_cycles, ...}`.
- `tools/bench/run_all.sh` runs the full suite and emits a report.
- `tests/regression/` contains **floor tests**: "this kernel must achieve at least X cycles-per-output or the build fails." Floors are conservative — we'd rather have a noisy false positive than miss a real regression.
- We track benchmark output in `tools/bench/history/` over time (JSONL, one run per line) so perf drift is visible in `git diff`.

**Peak reference:**
- The theoretical peak for each op is computed analytically from the tile count, vector width, and clock. A table lives in `docs/perf-peaks.md` (to be written in Phase 1).
- "Acceptable utilization" starts at 20% of peak for a new kernel and is revised upward as the implementation matures. Kernels below the floor are marked `[slow]` in the bench report but do not fail the build until they've had one pass of optimization.

### 3. Equivalence

**Question:** does a composite change (new scheduling, new weight layout, new op fusion) change any observable output?

**How:**
- Golden tensors at layer boundaries: committed once, diffed on every change.
- Any PR that changes kernel output must either (a) update the golden tensor with an explicit justification in the commit message, or (b) keep the golden tensor unchanged.
- Equivalence is the cheap safety net that catches "I refactored the DMA pattern and now the output is subtly wrong in a way that bit-exact tests miss because I also changed tolerances."

## Instrumentation: what we capture, by default, always

Every kernel invocation captures:

| Metric | Units | Source |
|---|---|---|
| Wall-clock latency | microseconds | host timestamps around `xrt::run()` |
| Tile cycles | per-tile cycle counters | mlir-aie tracing (perf counters per tile) |
| DMA wait cycles | per-tile, per-DMA | DMA engine counters |
| Input bytes, output bytes | bytes | measured from buffer sizes |
| Achieved bandwidth | GB/s | derived |
| Achieved ops | INT8 MACs / bf16 MACs | derived from kernel spec + cycle count |
| Peak ops | ops/cycle × tiles × clock × cycles | theoretical ceiling for this op shape |
| Utilization | percent | achieved / peak |
| Stall bubbles | count + type | from tracing (bank conflicts, DMA waits, etc.) |

These are **always captured**, not opt-in. The `OpStats` struct in the Rust operator layer is a required return value from every `Operator::run()` call. You can't accidentally forget to instrument a kernel because the type system won't let you.

When running in a non-benchmark context (e.g. inside `morphist` serving a user), stats collection is still on, but they're aggregated and periodically flushed to a ring buffer rather than logged per call. Overhead target: under 1% of runtime.

## The development loop

For a new kernel, the intended loop is:

1. **Write the NumPy reference** first. This is your oracle. It must produce the right answer on the deterministic test input.
2. **Write the correctness test** that compares NumPy output to a stub NPU kernel (the stub can just memcpy zeros initially). The test will fail, loudly.
3. **Write the kernel** in IRON until the test passes.
4. **Look at the instrumentation.** Read the cycle count. Read the DMA wait. Compare to the theoretical peak.
5. **Write the microbenchmark** that captures current perf as a floor.
6. **Optimize** — tile more aggressively, rebalance DMA, fuse adjacent ops — and watch the numbers move. If you can't explain why the numbers moved, you don't understand the change you made, and you should back it out until you do.
7. **Commit with the benchmark delta in the message.** "Reduces cycles/output from 142 → 89 by double-buffering the weight DMA." Numbers in commit messages make future debugging possible.

## Tools we'll need (Phase 0–1)

- **Cycle-count reader**: a small Rust utility that parses mlir-aie perf counter output into the `OpStats` struct
- **DMA trace parser**: read the device-side trace buffer and reconstruct DMA timelines
- **Equivalence differ**: compare a golden tensor against a fresh run, produce a readable diff (not just "differs")
- **Peak calculator**: given a kernel spec and a tile assignment, compute the theoretical cycles floor
- **Benchmark dashboard**: cheap Markdown table generator from `bench/history/*.jsonl`, committed to the repo

None of these are particularly hard individually. Writing them *first* — before optimizing anything — is the discipline that separates "this kernel is fast" from "we think this kernel is fast."

## Anti-patterns we refuse

- **"I'll add instrumentation later."** Later means never, and by then you've made optimization decisions based on intuition rather than data.
- **"It works on my machine."** The whole test suite must run against the target hardware from a clean checkout. If it needs manual setup steps, those steps are part of the test infra and get automated.
- **Silently loosening tolerances** because a kernel diverged. Tolerance changes require a commit message explaining the physical reason (lower precision, different accumulation order, etc.).
- **Benchmarks that only report "it took N microseconds."** Microseconds are meaningless without utilization percent and peak comparison.
- **Catching perf regressions in review instead of CI.** Reviewers miss things. The floor tests don't.

## A note on the compiler being young

`mlir-aie` is still evolving. Kernels that are fast today may get faster when the compiler improves, and kernels that "should" be fast today may be bottlenecked by a compiler limitation you can't work around without filing an upstream issue. This is fine, but it has one implication for our tests:

**When a kernel underperforms, we want to know whether the ceiling is our code or the compiler's scheduler.** The theoretical peak calculator is what distinguishes "our kernel is bad" from "the compiler can't schedule this pattern yet." If a kernel is at 80% of the compiler's best effort but 30% of theoretical peak, that's a compiler bug to file, not a kernel to rewrite.

Keeping that distinction visible is part of what the instrumentation is for.
