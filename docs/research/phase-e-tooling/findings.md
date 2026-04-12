# Phase E — Tooling Evaluation for `parakeet-aie`

> Doc-based evaluation of candidate tooling. Hands-on validation still required where flagged.

## Recommendations summary

| Tool | Depend on it? | Watch it? | Ignore? | Hands-on follow-up needed? |
|---|---|---|---|---|
| `mlir-aie` / IRON | **Yes** | — | — | Yes — Arch Linux compat, i8 op coverage |
| Exo 2 | No | Yes (low priority) | — | No — no AIE backend exists |
| IREE + `iree-amd-aie` | Not yet | **Yes** (high priority) | — | Yes — attention/layernorm coverage test |
| Apache TVM + Relax | No | No | **Yes** (for AIE) | No |
| Timeloop + Accelergy | No | Yes (medium) | — | Yes — write AIE2P arch model |
| MAESTRO | No | No | **Yes** | No |
| Gemmini | No | No | Yes (as dependency) | No — reference only |

---

## 1. `mlir-aie` / IRON

**What it is**: MLIR-based compiler toolchain for AMD AI Engine-enabled devices, maintained by AMD (Xilinx org). IRON is the Python API layer — "a close-to-metal toolkit that empowers performance engineers to create fast and efficient designs for Ryzen AI NPUs." The project explicitly disclaims being an end-to-end inference compiler: *"it is designed to complement, not replace, mainstream NPU tooling for inference."*

**Status / activity**:
- Latest releases: v1.3.1 (2025-03-23), v1.3.0 (2025-03-17), v1.2.0 (2025-01-23). Roughly monthly cadence.
- 608 stars, 174 forks (April 2026), 119 open issues.
- Active maintenance: issues filed and closed weekly.
- Recent additions in v1.3: new C++ `aiecc` compiler replacing Python-based `aiecc.py`; expanded bf16/f32 vector ops; DMA `repeat_count` support; Mobilenet v3 example; Conv3D in draft PRs.

**Install / build story (Linux)**:
1. Pre-built Python wheels from GitHub releases (Python 3.10–3.14).
2. Requires `amdxdna` kernel driver + XRT; Linux kernel 6.17+ required; primary tested platform is Ubuntu 24.04/24.10.
3. Peano (open-source LLVM-AIE) covers most use cases; Vitis/Chess proprietary tools optional.
4. From-source LLVM build takes hours.
- Known NPU-hang issues require driver module removal/re-insertion.
- **Arch Linux compatibility is not documented** — first hands-on test needed.

**AIE relevance**: This IS the AIE toolchain.
- AIE2 (XDNA / Ryzen AI 100 "Phoenix"): fully supported.
- AIE2P (XDNA2 / Ryzen AI 300 "Strix", "Strix Halo", "Krackan"): supported with rough edges.
- AIE1 (Versal): partial, not the focus.

**Fit for `parakeet-aie`**: Primary dependency — no alternative exists.

**Known rough edges**:
- `arith.muli` and `arith.maxsi` fail to lower on AIE2P — filed 2026-04-10, open (**directly relevant for i8 quantized Parakeet inference**).
- Python import errors in latest wheel build (issue #2937, March 2026).
- Build behavior confusion: issue #2542 "Offer unsurprising build behavior."
- GEMM correctness regression under certain buffer indexing conditions.
- `--no-xchesscc` in new C++ `aiecc` does not actually disable xbridge (filed 2026-04-11).
- Buffer allocation being redesigned (April 2026 RFC) — API churn expected.
- **No end-to-end ASR or transformer example in-tree.** Highest-level examples are GEMM and Mobilenet v3.

---

## 2. Exo / Exo 2

**What it is**: "User-schedulable language" from MIT CSAIL where the schedule is itself a program, not compiler flags. Exo 2 (ASPLOS 2025, arXiv:2411.07211) extends this with formal composable scheduling primitives users can define outside the compiler. Philosophically aligned with IRON's close-to-metal approach but at a different abstraction level.

**Status / activity**:
- Latest release: v1.0.0 (2024-11-05). 1,253 commits, active CI.
- Maintained by MIT CSAIL. Research-paced.
- ASPLOS 2025 artifact repo: https://github.com/exo-lang/exo2-artifact

**Install**: `pip install exo-lang`. Easy — the hard part is writing hardware backend extensions, which is the user's job by design.

**AIE relevance**: **None found.** Documented targets are x86 (AVX-512, AMX) and Arm (NEON, SVE). No AIE, Xilinx, AMD NPU, or IRON references anywhere. An AIE backend would have to be built from scratch.

**Fit for `parakeet-aie`**: Watch (low priority). The Exo philosophy matches ours perfectly but the absence of an AIE backend means there's no shortcut — we'd still have to write the same IRON code either way. Revisit if someone starts an AIE backend effort.

---

## 3. IREE + `iree-amd-aie`

**What it is**: IREE is Google's MLIR-based end-to-end ML compiler. `iree-amd-aie` (https://github.com/nod-ai/iree-amd-aie) is an out-of-tree IREE plugin from nod.ai (now AMD) that adds AMD NPU as a target, lowering through IREE's scheduling infrastructure to MLIR-AIE dialects.

**Status / activity**:
- 126 stars, 47 forks, 96 open issues, 1,002 commits. **No formal releases** — source-only.
- Active CI through February 2026.
- README's architectural overview is explicitly marked "(out of date)."

**Install**: IREE source + CMake plugin integration. XDNA driver pinned to specific commit `20e1f74`. LLVM-AIE (Peano). **No packaged binaries. Source build only.** High complexity.

**AIE relevance**: Real, but early. CI evidence shows:
- Matmul (i8→i8, i32→i32) with pack-peel-4-level tiling on Phoenix + Strix.
- Batch matmul on Strix.
- Issue #449 ("Support this accumulating matmul") suggests basic matmul variants are still being stabilized.
- **No convolution, attention, pooling, or speech/ASR operations confirmed.**

**Fit for `parakeet-aie`**: **Watch closely (high priority)**. This is the only open-source project attempting a higher-level compilation path to AIE. Not ready for current use, but warrants re-evaluation in ~12 months or when attention/layernorm support lands.

**Known rough edges**:
- No releases — breaking changes at any commit.
- Pinned driver commit dependency is fragile.
- 96 open issues with no visible triage.

---

## 4. Apache TVM + Relax

**What it is**: Major ML compiler framework. Accepts PyTorch, ONNX, TF; compiles to CPU/GPU/custom backends. Vitis AI BYOC integration merged in 2020–2021 but targets Alveo FPGAs and older Versal/AIE1.

**AIE relevance**: **Essentially none for AIE2/AIE2P.** Search of ~57 relevant issues found only pre-2022 Vitis AI BYOC work targeting FPGAs. No open RFC or PR proposing an AIE2/AIE2P backend. AMD's open-source NPU strategy is in MLIR-AIE/IRON, not TVM.

**Fit for `parakeet-aie`**: **Ignore for AIE targeting.** Could be useful for host-side CPU work, but contributes nothing to the AIE kernel problem.

---

## 5. Timeloop + Accelergy

**What it is**: Analytical modeling and mapping framework for tensor-algebra accelerators (NVIDIA Research + MIT). Given a workload, architecture description, and mapping, computes performance (cycles) and energy analytically. Not a compiler or runtime — a cost modeling tool.

**Status / activity**:
- Latest tagged release: v3.0.3 ("Ruby"), January 2024.
- 476 stars, 131 forks, 938 commits, 68 open issues.
- PyTimeloop: last commit January 2025, 12 stars.

**Install**: Docker recommended. Native requires isl + barvinok (non-standard). v4 install docs contain a "TO DO: NEED AN INSTALL SCRIPT" note.

**AIE relevance**: **None in official repo.** No AIE architecture model found. However, Timeloop's component YAML (hierarchical spatial arrays, configurable memory levels) can in principle describe AIE's tile mesh + L1 scratchpad + stream-switch topology. A contribution is technically plausible but does not yet exist.

**Fit for `parakeet-aie`**: **Watch** — future design-space exploration utility. If an AIE2P model were written, it would answer questions like "what is the optimal tile size for this attention head on Strix" without hardware runs. That is a research contribution, not a build dependency.

---

## 6. MAESTRO

**What it is**: Analytical DNN mapping cost model from Georgia Tech. Accepts DNN model + hardware resources + mapping, produces 20+ metrics.

**Status / activity**: No formal releases. Last substantive activity ~2021–2025. 248 stars. **Primary language: 51.1% MATLAB** — a barrier for open-source pipelines. Appears largely dormant.

**AIE relevance**: None. Validation architectures are Eyeriss and MAERI (circa 2016–2018).

**Fit for `parakeet-aie`**: **Ignore.** Timeloop is better-maintained for the same use case.

---

## 7. Gemmini + Spike (contrast case)

**What it is**: UC Berkeley's Chisel-based systolic array generator (RISC-V custom instruction). Not an AMD tool. Included as a reference for what a mature open-source systolic-array project looks like.

**Status**: 827 commits, 92 open issues — healthy research infrastructure.

**Software stack reference lessons**: Gemmini has a clean three-tier stack:
1. Raw RISC-V instruction macros (lowest level).
2. `gemmini.h` C library wrapping instructions into DNN operators.
3. ONNX-Runtime integration for model-level execution.

Plus: baremetal + Linux + proxy-kernel test targets; FireSim for scaled simulation.

**Fit for `parakeet-aie`**: **Ignore as a dependency; useful as a structural reference.** `parakeet-aie` is currently at tier 1 (IRON intrinsics) and will need tiers 2 and 3 — Gemmini's architecture is worth studying as a template.

---

## Optional checks

**PyTorch → AIE path**: Yes, via AMD's proprietary stack:
- PyTorch → ONNX → AMD Quark quantization → ONNX Runtime + Vitis AI EP → NPU.
- Demonstrated in AMD's Riallto framework (https://riallto.ai) with ResNet-50.
- A fully open-source path (PyTorch → torch-mlir → StableHLO → `iree-amd-aie` → AIE) exists in theory but covers matmul only, not full Parakeet.
- **Neither path supports Parakeet's transformer topology end-to-end today.**

**Cycle-accurate AIE simulator**: **No public one found.** SCALE-Sim (Arm) and PyTorchSim (MICRO 2025) are NPU simulators but not AIE-specific. AMD's Vitis AIE simulation infrastructure is proprietary. This is a meaningful gap: performance modeling without a simulator requires real hardware runs.

---

## Critical gaps requiring hands-on validation

1. **Arch Linux + kernel 6.19 compatibility for mlir-aie**: Official target is Ubuntu 24.04. Whether the pre-built wheels and XDNA driver work on Arch 6.19 is unknown.
2. **AIE2P i8 vector op coverage**: Issue opened 2026-04-10 (`arith.muli`, `arith.maxsi` failing). Whether specific intrinsics for Parakeet's depthwise conv and MHSA are covered requires a compilation test.
3. **`iree-amd-aie` attention and layernorm coverage**: CI shows matmul only. Whether it can compile Parakeet's attention block is unknown.
4. **IRON GEMM performance at Parakeet matrix sizes**: Published benchmarks claim 85% peak at large sizes. Performance at Parakeet's 256×256 / 512×512 encoder projections requires measurement.
5. **Timeloop AIE2P model feasibility**: Can the YAML architecture model represent AIE topology?
6. **No cycle-accurate simulator**: All perf modeling requires real hardware or analytical estimation only.
7. **Exo AIE backend interest**: Whether the MIT team is open to community-contributed AIE backends is unknown — a single conversation would clarify.

## Sources

- [1] https://github.com/Xilinx/mlir-aie — main repo, README, issues
- [2] https://github.com/Xilinx/mlir-aie/releases — release history
- [3] https://xilinx.github.io/mlir-aie/buildHostLin.html — Linux build docs
- [4] https://github.com/nod-ai/iree-amd-aie — IREE AMD AIE plugin
- [5] https://github.com/nod-ai/iree-amd-aie/issues/449 — accumulating matmul
- [6] https://github.com/exo-lang/exo — Exo repository
- [7] https://exo-lang.dev/ — Exo project site
- [8] https://arxiv.org/abs/2411.07211 — Exo 2 ASPLOS 2025 paper
- [9] https://github.com/apache/tvm/issues — TVM issue search
- [10] https://github.com/NVlabs/timeloop — Timeloop repository
- [11] https://timeloop.csail.mit.edu/v4/installation — v4 install guide
- [12] https://github.com/maestro-project/maestro — MAESTRO repository
- [13] https://github.com/ucb-bar/gemmini — Gemmini repository
- [14] https://riallto.ai/notebooks/5_1_pytorch_onnx_inference.html — Riallto PyTorch→NPU path
- [15] https://dl.acm.org/doi/10.1145/3725843.3756045 — PyTorchSim (MICRO 2025)
