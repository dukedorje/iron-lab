# Theory

Focused theoretical discussions, position notes, and intellectual explorations that don't belong in the main architecture or vision docs but are too substantive to drop.

## What goes here

- **Position notes.** When we've taken an explicit stance on a design question and want to preserve the reasoning so we don't relitigate it casually.
- **Intellectual explorations.** Essays on abstractions, mental models, or alternative approaches we're evaluating.
- **"Why not X" notes.** When we've considered a technology, DSL, or approach and decided against it, with the honest reasoning and the conditions under which we'd revisit.
- **Open questions.** Things we don't know yet but want to come back to, with enough context that future-us can pick up the thread.

## What does not go here

- **Implementation details** → [`../architecture.md`](../architecture.md)
- **Phase plans** → [`../roadmap.md`](../roadmap.md) and [`../research-agenda.md`](../research-agenda.md)
- **External research synthesis** → [`../research/`](../research/)
- **How-tos and tutorials** → [`../`](../) top level
- **Vendor documentation summaries** → [`../research/`](../research/)

## Entry shape

Every entry in this directory should include, near the top:

1. A **question** it's answering (one sentence)
2. A **position** — or an explicit "unresolved" with a note on what would resolve it
3. The **reasoning** — honest, with the weak points acknowledged
4. **When this would change** — specific conditions that would flip the position

The "when this would change" section is the important one. A position note without a falsification condition is just an opinion. The point of writing these down is to make it easy for future-us (or a contributor) to check whether the reasoning still applies, or whether something about the world has shifted enough to re-open the question.

## Current entries

- [`foundations.md`](./foundations.md) — the intellectual starting point: one constraint (bandwidth), three layers (algorithm / schedule / routing), the view from a tile, memory as geography, DMA as the game, and the six-step kernel design workflow
- [`gpu-fpga-aie-spectrum.md`](./gpu-fpga-aie-spectrum.md) — where AIE sits between GPUs and FPGAs, why GPU programming doesn't need the three-layer discipline, and what carries over from FPGA engineering
- [`parakeet-mapping.md`](./parakeet-mapping.md) — operator inventory validated against the actual INT8 ONNX checkpoint, with shapes, stationarity priors, SRAM budgets, implementation order, and the head-parallel vs layer-parallel analysis
- [`tooling-and-scheduling.md`](./tooling-and-scheduling.md) — how we keep the three layers separate in practice, the bottom-up DSL strategy, tool evaluations (IRON, Exo, IREE, Timeloop), and the no-simulator reality
- [`solver-aided-scheduling.md`](./solver-aided-scheduling.md) — SMT/ILP for tile assignment and operator placement, the Exo+solver synergy, three levels of application (per-operator → block placement → encoder-wide), and the Phase 2 litmus test
- [`process-calculi-and-aie.md`](./process-calculi-and-aie.md) — pi-calculus, CSP, session types, and rho-calculus applied to AIE: CSP as the runtime model, session types for FIFO protocol verification, pi-calculus for design-space reasoning, rho-calculus for the schedule meta-layer
- [`interaction-combinators-and-dataflow.md`](./interaction-combinators-and-dataflow.md) — whether interaction nets / HVM2 are a viable compilation model for AIE, and why the mental model is useful even when the implementation target isn't

## Planned entries

These are the output slots for Phase A–E of [`../research-agenda.md`](../research-agenda.md):

- `foundations.md` — vocabulary and core ideas from Kung, Halide, Exo, Eyeriss, TPU (Phase A)
- `mental-models.md` — the 10 framings expanded with examples (Phase B)
- `aie-reality.md` — the gap between general dataflow theory and what AIE hardware actually provides (Phase C)
- `parakeet-mapping.md` — operator-by-operator mapping priors (Phase D)
- `tooling-evaluation.md` — hands-on assessments of Exo, IREE AIE, Timeloop, etc. (Phase E)

Additional entries may be added as specific theoretical questions come up. There is no rule that entries must correspond to research agenda phases.
