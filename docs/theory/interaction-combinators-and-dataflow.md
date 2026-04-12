# Interaction combinators, HVM2, and whether they fit AIE dataflow

> **Question:** Should `parakeet-aie` use interaction combinators (Lafont 1997) or an HVM2-style runtime as a compilation target or execution model?
>
> **Position:** **No for implementation, yes for mental model.** The execution-model impedance mismatch is structural. Interaction nets shine at irregular, higher-order computation with dynamic graph rewriting; AI Engine hardware is optimized for regular dense tensor computation with static scheduling. Trying to map one onto the other discards the strengths of both.
>
> **When this would change:** If the project ever extends beyond dense convolutional ML into symbolic, structurally irregular, or higher-order workloads, this decision should be revisited. Also: if someone publishes a convincing demonstration of interaction-combinator-based compilation targeting a dataflow accelerator (not a GPU), that's new evidence and worth reading.

## Context

HVM2 is Victor Taelin's runtime for [interaction combinators](https://en.wikipedia.org/wiki/Interaction_nets), a minimal parallel graph-rewriting model of computation introduced by Yves Lafont in 1997. Interaction nets have several properties that make them *look* like a natural fit for dataflow hardware like AMD's AI Engine:

- **Reductions are strictly local.** Two agents meet, interact per a rewrite rule, produce new agents. No global state, no broadcast, no scheduling coordination.
- **Strong confluence.** Any reduction order produces the same result, which means parallelism is "free" in the sense that there is no ordering constraint to coordinate.
- **Graph-structured at the core.** The model is inherently a graph, and AIE tiles communicate through object FIFOs and neighbor-shared memory — also a graph.

Those surface similarities suggest an obvious question: could we compile Parakeet (or any ML model) through an interaction-combinator layer and let the combinator reductions map onto AIE tiles, getting parallelism for free?

The short answer is no, and the long answer is interesting enough to write down.

## Why it doesn't work for implementation

### 1. Regularity mismatch

Interaction nets are *designed* for irregular computation. The classical applications are lambda-calculus reduction (the optimal-reduction line of work), symbolic computation, term rewriting, and functional language runtimes with first-class closures and higher-order functions. In all of these, the computation structure is data-dependent: which agents meet next depends on what the current graph looks like, which depends on what the input was. This is exactly the irregular, pointer-chasing, runtime-unpredictable workload where explicit graph rewriting beats static scheduling.

Dense tensor ML is the opposite. A FastConformer encoder block has a fixed structure: the same convolutions, the same attention heads, the same feed-forward layers, the same tensor shapes, every time. There is no data-dependent control flow to exploit. The computation is so regular that the polyhedral model can reason about it symbolically before you've even seen the input tensors.

Using interaction nets for this is like using a skip list to store a sorted array. It works, but you paid for flexibility you're never going to use.

### 2. Execution-model mismatch

HVM2 targets GPUs with global memory and dynamic work-stealing. When two agents are ready to interact, a worker pulls them from a pool, executes the rewrite, and pushes the results back. This is classic fine-grained task parallelism: irregular, load-balanced, memory-coherent.

AIE hardware has none of that infrastructure:

- No global memory for work stealing.
- No dynamic scheduler — the VLIW bundles and DMAs are packed at compile time.
- No work-stealing queue — there's no hardware pool anywhere for pending work.
- No cache coherency protocol — you cannot safely share mutable state across tiles the way GPU workers share global memory.

The entire point of AIE's architecture is that these mechanisms are removed. That's where the power efficiency comes from. Running an interaction-combinator VM on AIE would require either:

1. **Simulating work stealing on top of static schedules.** This is the worst of both worlds — you pay the overhead of the combinator layer without getting its advantages.
2. **Precomputing all possible reduction orders at compile time.** This is only feasible if the computation is regular enough to be enumerated — at which point you're just doing static dataflow scheduling and the combinator layer is adding nothing.

Either path wastes the hardware.

### 3. Arithmetic intensity mismatch

Interaction combinator rewrites are cheap. A single rule fires in a handful of instructions — read two agent heads, apply a lookup, allocate new nodes, update pointers. HVM2 and its relatives get their performance from *volume* of parallel reductions, not from dense arithmetic per reduction.

AIE tiles are exactly the opposite. Each tile has a wide SIMD unit wanting to issue 32–64 multiplies per cycle. They're designed to be *arithmetically* dense, not *reduction-count* dense. If you map combinator reductions to tiles, each tile spends most of its time idle, waiting on the next rewrite while the vector MAC sits unused. You'd be running a million-dollar-per-wafer piece of silicon at well under 1% utilization.

### 4. What about regular subgraphs?

A reasonable objection: "OK, interaction nets are bad for the whole program, but what if we used them only for the irregular glue and kept dense tensor kernels as static blocks?"

This is not wrong, but it's also not interesting. For Parakeet specifically, there is no irregular glue. The entire computation is a pipeline of fixed-shape convolutions, fixed-shape attention, and a small joint network. Even the streaming case is regular — the cached convolution state has a fixed shape and the chunked attention has a bounded window. There's no dynamic dispatch, no higher-order function, no pointer-chasing, no data-dependent control flow. The "irregular glue" that would justify the combinator layer does not exist in our target workload.

The objection becomes interesting in a different project — say, a symbolic ML system with dynamic graph rewriting, or a runtime for a functional language with accelerated numerics. That is not this project.

## What's still useful

Despite the implementation mismatch, the *mental model* of "computation as local graph rewriting" is genuinely valuable for thinking about AIE programming. Three specific ways:

1. **Tiles as rewrite sites.** Each AIE tile can be thought of as a site where a specific rewrite rule applies: *"if tensor fragment X and tensor fragment Y arrive on my input FIFOs, I produce tensor fragment Z on my output FIFO according to my rewrite rule (matmul, conv, softmax, whatever)."* This framing is more compositional than "tile running code" because it emphasizes the contract, not the implementation. When we design the operator trait in [`../architecture.md`](../architecture.md), the rewrite-rule framing is the right one.

2. **Locality as a design constraint, not a fact to discover.** Interaction nets enforce locality by construction: no agent can reach outside its immediate interaction pair. This is a good discipline to carry into AIE kernel design. If a kernel needs data that isn't adjacent to it in the layout, you are either routing wrong or partitioning wrong. The constraint "every operator must be expressible as a function of its immediate neighbors" is a useful rule to impose even though the hardware doesn't technically enforce it.

3. **Confluence as a property to preserve, not assume.** Interaction nets are confluent because rewrites don't interfere. Synchronous dataflow systems have the same property when FIFO buffer sizes are chosen correctly, and AIE object-FIFO graphs inherit it. This gives you determinism for free — the same input produces bit-exact the same output, regardless of timing. For a static-schedule architecture like AIE, preserving confluence is the difference between reproducible performance and spooky nondeterminism. We should adopt the Lafont discipline of "confluence is a load-bearing property, not an accident" as an explicit design principle.

So: read the HVM2 paper and Lafont 1997 for the intuition. They will teach you to think about computation in terms of local rewrites and graph structure, which is how you should be thinking about AIE anyway. Don't try to build on them.

## Further reading

- Yves Lafont, "Interaction Combinators" (Information and Computation, 1997) — the foundational paper. Short and clean.
- Victor Taelin et al., "HVM2: A Parallel Evaluator for Interaction Combinators" — the modern practical system. Repository: [`github.com/HigherOrderCO/HVM2`](https://github.com/HigherOrderCO/HVM2). The sections on GPU parallelism strategy are the relevant ones.
- Lee & Messerschmitt, "Synchronous Data Flow" (Proc. IEEE, 1987) — the dataflow-scheduling theory that *is* the right fit for AIE. Compare with interaction nets as a study in how different the irregular and regular computation traditions are.
- [`../research-agenda.md`](../research-agenda.md) — where this decision fits in the broader intellectual map.

## Open questions

- **Is there prior work on compiling regular tensor programs through interaction nets specifically for dataflow hardware (not GPUs)?** If yes, we should read it. If no, that's some evidence that the mismatch is felt by other researchers too.
- **Could interaction nets be used at a higher level — say, to schedule whole operators rather than arithmetic primitives — with the operators themselves implemented conventionally?** Probably still no for parakeet-aie specifically, because operator-level scheduling in Parakeet is static and trivial, but the question is interesting for projects with dynamic operator selection or speculative execution.
- **Is there a "dataflow-native" analog of interaction combinators — a minimal local-rewrite model for regular tensor operations?** This sounds like it might exist under some name (tile algebras? Einstein-summation calculi?) and is worth searching the literature for.
