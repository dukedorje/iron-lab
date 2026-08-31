# Research Agenda

> **Status:** living document. The literature tree below is the intellectual territory for **IRON Lab** (this repo; formerly sketched as `parakeet-aie`). Individual deep dives live in [`docs/theory/`](./theory/). External research synthesis lives in [`docs/research/`](./research/). Parakeet remains the first-party operator set, not the product.

## Purpose

This project sits at the intersection of several 20+ year research threads that have been developing largely independently:

- Systolic arrays and spatial compute
- Dataflow models of computation
- Polyhedral loop compilation
- FPGA high-level synthesis
- ML accelerator DSLs and IRs
- Coarse-grained reconfigurable architectures (CGRAs)

None of these threads is a pre-baked answer. All of them contribute ideas we need. This document is a navigation map — deliberately opinionated about what matters, organized for retrieval rather than linear reading. When you hit a design question, this is where you look for "what lens applies."

## Literature tree

### Tier 1 — foundational, you cannot ship without these

| Work | Year | Why it matters |
|---|---|---|
| Kung & Leiserson, "Systolic Arrays (for VLSI)" | 1978 | Founding vocabulary. Short, readable. |
| Kung, "Why Systolic Architectures?" (IEEE Computer) | 1982 | The accessible framing paper. |
| Ragan-Kelley et al., "Halide" (PLDI) | 2013 | **The** algorithm/schedule decoupling. Most important single idea in this space. |
| Ikarashi et al., "Exocompilation" / Exo (PLDI) | 2022 | Explicit schedules as user programs; compiler as verifier. Matches our escape-hatch philosophy almost word for word. |
| Chen et al., "Eyeriss" (ISCA / JSSC) | 2016–17 | The dataflow stationarity taxonomy: weight/output/input/row-stationary. |
| Jouppi et al., "In-Datacenter Performance Analysis of a TPU" (ISCA) | 2017 | Closest production analog to what AIE wants to be. |

### Tier 2 — come up repeatedly

| Work | Year | Why it matters |
|---|---|---|
| Lee & Messerschmitt, "Synchronous Data Flow" (Proc. IEEE) | 1987 | Scheduling-theoretic foundation for static dataflow. AIE's object-FIFO model *is* SDF. |
| Feautrier, polyhedral scheduling papers | 1990s | Mathematical foundation for loop-nest reasoning. |
| Bondhugula et al., "Pluto" (PLDI) | 2008 | Practical polyhedral autoparallelizer. |
| Koeplinger et al., "Spatial" (PLDI) | 2018 | Accelerator DSL with explicit parallelism and memory hierarchy. Spiritually close to AIE. |
| Kwon et al., "MAESTRO" (MICRO) | 2019 | Analytical cost model for dataflow accelerators. |
| Parashar et al., "Timeloop" (ISPASS) | 2019 | Mapping and analysis tool for DNN accelerators. |
| Vivado/Vitis HLS pragma catalogues | ongoing | Distilled catalogue of accelerator transformations. |

### Tier 3 — context and adjacent threads

| Work | Year | Why it matters |
|---|---|---|
| Chen et al., "TVM" (OSDI) | 2018 | Halide-for-ML; has an emerging AIE target. |
| Tillet et al., "Triton" (MAPL) | 2019 | GPU-focused; block-level abstraction is influential mental model. |
| IREE + AIR dialect | ongoing | Experimental "official" MLIR path for AIE. Watch, don't depend. |
| CIRCT (LLVM sub-project) | ongoing | MLIR for hardware; where software and hardware compilation are merging. |
| mlir-aie / IRON tutorials | ongoing | The actual tool. Closest thing to a textbook this ecosystem has. |
| XDNA bare-metal programming (arxiv 2504.03083) | 2024 | Gen-1 focus but concepts transfer. |
| CGRA compilation literature (Morphosys, ADRES, HyCUBE, SPR) | 2000s–now | 20-year thread on mapping to coarse-grained reconfigurable arrays. |

### Tier 4 — enrichment, non-load-bearing

| Work | Why it matters |
|---|---|
| Lafont, "Interaction Combinators" (1997) + HVM2 | Useful mental model (computation as local rewriting). **Wrong implementation target** — see [`theory/interaction-combinators-and-dataflow.md`](./theory/interaction-combinators-and-dataflow.md). |
| Dahlia (Nigam et al., PLDI 2020) | Type-safe accelerator DSL. Elegant, niche. |
| Aetherling (Hsu et al., PLDI 2019) | Space/time tradeoff compiler for streaming pipelines. |
| StreamIt (MIT, ~2002) | Historical dataflow language; pedagogical value. |

## Mental models

The framings the project should internalize, in rough priority order. These are lenses, not facts.

1. **Computation is a dataflow graph, not a sequence of instructions.** The AIE is not a program that runs — it *is* a graph that data flows through.
2. **Algorithm vs schedule (Halide).** These are separable concerns, separately expressible, separately optimized. If they're tangled in the code, refactor.
3. **Explicit rewrites, not magic (Exo).** The compiler verifies transformations; the programmer specifies them. Auto-scheduling is a pleasant surprise, never a plan.
4. **Stationarity as the first question.** Weight-stationary vs output-stationary vs input-stationary vs row-stationary — pick deliberately for every operator, don't default.
5. **Space-time tradeoff (Kung).** You can trade clock cycles for parallel PEs. Every mapping is a point on this curve.
6. **Locality is performance.** For dense tensor ops, compute is free; communication is everything.
7. **Memory hierarchy is spatial, not vertical.** Your neighbor's SRAM is your L2. Routing between tiles *is* the memory hierarchy.
8. **Static scheduling removes classes of both bugs and optimizations.** No cache misses, no mispredictions — and no data-dependent control flow either. Trade deliberately.
9. **Confluence as a gift.** Used correctly, dataflow graphs are bit-exact deterministic. Exploit this in testing.
10. **Performance-by-construction, not by profiling.** Reason about the mapping analytically first. Measurements confirm predictions; they don't substitute for them.

See [`theory/`](./theory/) for deep dives on individual models.

## Tooling landscape

| Tool | Status | Role for this project |
|---|---|---|
| `mlir-aie` / IRON | Active, open | Primary authoring layer for AIE kernels. Required. |
| Exo | Active, open | Potential higher-level authoring layer above mlir-aie. Evaluate in Phase E. |
| Timeloop / Accelergy | Active, open | Pre-run performance/energy estimation. Check for AIE support. |
| MAESTRO | Active, open | Alternative analytical cost model. Check for AIE support. |
| IREE + AIR dialect | Experimental | Official MLIR path; watch but don't depend. |
| TVM / Relax | Active | Halide-lineage ML compiler; emerging AIE target. |
| Triton | GPU-only | Mental model transfer, not direct use. |
| `isl` (Integer Set Library) | Active, open | Polyhedral library; under-the-hood for advanced scheduling. |
| Gemmini + Spike | Active, open | Reference for how an open systolic project structures itself. |
| Halide (original) | Maintained | Pedagogical value; some accelerator backends. |

## Phase plan

Phases are designed so they can run in parallel where possible and each produces a durable artifact in `docs/theory/` or `docs/research/`. None of these is "do all the reading before writing any code" — they are scoped enough to run alongside implementation work.

### Phase A — Foundations: vocabulary and core ideas

- **Inputs:** Kung & Leiserson 1978, Kung 1982, Halide 2013, Exo 2022, Eyeriss 2016/17, TPU v1 2017.
- **Output:** `docs/theory/foundations.md` — precise definitions of the vocabulary we'll use throughout (systolic array, dataflow, stationarity, schedule, rewrite, tile, PE, stencil, space-time) plus the one key takeaway from each source.
- **Success criterion:** future docs can use terms from this file without re-definition, and a new contributor can bootstrap the intellectual context by reading this one file.

### Phase B — Mental models: how to think

- **Inputs:** Lee & Messerschmitt SDF 1987, Spatial 2018, Triton 2019, Lafont 1997 (for intuition only).
- **Output:** `docs/theory/mental-models.md` — the 10 framings above, expanded with concrete examples drawn from the papers.
- **Success criterion:** when we hit a design question, we can point at one of these models as the lens to use.

### Phase C — AIE reality check: what the hardware actually provides

- **Inputs:** `mlir-aie` docs end-to-end, IRON tutorials, XDNA bare-metal arxiv paper, any accessible Versal AIE architecture documentation.
- **Output:** `docs/theory/aie-reality.md` — a map from general dataflow concepts to what AIE actually provides. Must call out the gaps (what the theory assumes but the hardware doesn't give us) and the gifts (what the hardware gives us that the theory doesn't require).
- **Success criterion:** when we encounter a theoretical construct, we can say precisely how it maps (or doesn't) to IRON primitives.

### Phase D — Parakeet mapping priors: the operators we'll hit

- **Inputs:** FastConformer paper (Rekesh et al., NVIDIA), TDT paper, NeMo source for Parakeet, any published work on Conformer-family models on accelerators.
- **Output:** `docs/theory/parakeet-mapping.md` — enumeration of every operator Parakeet needs, with predicted stationarity preference, expected problems, and known-hard cases (streaming convolution state, attention over the audio time axis, TDT joint network shape and numerics).
- **Success criterion:** we have a concrete kernel list and a performance/feasibility prediction for each operator before we write any of them.

### Phase E — Tooling evaluation: hands-on

- **Inputs:** install Exo, work through IRON tutorials, check IREE's AIE path, look for any Timeloop/MAESTRO AIE models.
- **Output:** `docs/theory/tooling-evaluation.md` — concrete usability assessments with small reproducible examples.
- **Success criterion:** an explicit decision on which tools go into the build pipeline and which stay reference-only.

Phases A, B, and D can run in parallel. C depends lightly on A (shared vocabulary). E depends on A and B. No phase needs to block implementation — Phase 0 of the roadmap (`hello-matmul`) can start as soon as IRON is installed, regardless of where the research phases are.

## Related docs

- [`vision.md`](./vision.md) — the "why" of the overall project
- [`architecture.md`](./architecture.md) — the planned layer cake and code structure
- [`roadmap.md`](./roadmap.md) — the implementation phase plan
- [`aie-programming-model.md`](./aie-programming-model.md) — introduction to AIE (VLIW + dataflow + SIMD, not SIMT)
- [`testing-and-instrumentation.md`](./testing-and-instrumentation.md) — how we validate correctness and performance
- [`theory/`](./theory/) — focused theoretical notes and position papers
- [`research/`](./research/) — external research synthesis inherited from `morphist`

## How to evolve this document

- New sources go into the literature tree at the appropriate tier. Move things between tiers as priorities shift.
- New mental models get numbered and appended. Don't delete old ones without a note explaining why.
- As phases complete, link the output artifact and mark the phase as done — but keep the section. "Phase A is complete and lives in X" is valuable history.
- The tooling table should be rechecked every few months. This ecosystem moves.
- If the project scope ever expands beyond dense convolutional ASR, this entire agenda needs re-review — several Tier 4 entries might become Tier 1.
