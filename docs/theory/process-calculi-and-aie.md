# Process Calculi and AIE: Pi-Calculus, CSP, Session Types, and the Meta-Layer

> **Question:** Can process calculi (pi-calculus, CSP, session types, rho-calculus) give us formal tools for reasoning about AIE tile communication, FIFO protocol correctness, and the schedule/binding meta-layer?
>
> **Position:** Yes, and more concretely than interaction combinators did. CSP is the tightest fit for AIE's runtime communication model (static channels, synchronizing processes). Session types offer the most immediately practical tool (typed FIFO protocols, compile-time deadlock/mismatch detection — solving a real gap in the AIE toolchain). Pi-calculus is useful for reasoning about the *design space* of topologies rather than any single topology. Rho-calculus's reflection maps suggestively to the schedule/binding meta-layer but doesn't yet yield concrete tools.
>
> **When this would change:** If we implement session-typed FIFO checking and it catches real bugs, upgrade CSP/session-types from "theoretical framing" to "engineering dependency." If rho-calculus-style meta-programming produces a working schedule transformation framework, upgrade from "speculative" to "load-bearing."

---

## Why process calculi, not lambda calculus

Lambda calculus is the foundation of functional programming: it models computation as function application and variable substitution. It's the right model for what happens *inside* a single tile — a pure function transforming input tensors to output tensors. That's layer 1 (algorithm) from `foundations.md`.

But the moment you have multiple tiles, lambda calculus has nothing to say about how they communicate. "Tile A sends a tensor chunk to tile B over a FIFO" is not a function application — it's a *communication* between independent concurrent processes. This is exactly the domain process calculi were invented for.

The move from lambda to pi is the move from **one tile's computation** to **the network of tiles communicating**. The shared-memory optimization (north-south neighbor SRAM access) is, as you noted, just an optimization of this — "sending" a tensor by sending the memory address rather than the bytes. The communication structure is the same; the transport mechanism is a hardware optimization.

---

## CSP: the tightest runtime fit

Hoare's Communicating Sequential Processes (1978/1985) models concurrent systems as processes that synchronize via named channels with rendezvous semantics: a sender blocks until the receiver is ready, and vice versa.

### The mapping to AIE

| CSP concept | AIE realization |
|---|---|
| Process | Tile running a kernel |
| Channel | ObjectFIFO |
| Send (`c!v`) | `fifo.prod().release(1)` — push tensor chunk to FIFO |
| Receive (`c?x`) | `fifo.cons().acquire(1)` — pull tensor chunk from FIFO |
| Parallel composition (`P ‖ Q`) | Tiles running simultaneously on the array |
| Sequential composition (`P ; Q`) | Pipeline stages within a tile's kernel loop |
| Channel alphabet (α(P)) | The set of FIFOs a tile reads from and writes to |

This is not a metaphor. It's a structural isomorphism. An AIE tile is a CSP process. An ObjectFIFO is a CSP channel. The acquire/release protocol IS synchronization via channel communication. The static topology (tiles don't move, FIFOs don't get rewired at runtime) means we're in the simplest fragment of CSP — fixed-topology, static-channel concurrent processes.

### Why CSP over pi-calculus for the runtime model

Pi-calculus extends CSP with **channel mobility** — channel names can be sent over channels, allowing the communication topology to change at runtime. This is essential for modeling systems where connections are established dynamically (mobile phone handoffs, web servers accepting new clients, etc.).

AIE's topology is **static**. Tiles don't move. FIFOs don't get rewired during inference. The channel graph is fixed at compile time and frozen into the xclbin. Pi-calculus's mobility adds expressiveness we don't need at runtime, and that extra expressiveness makes analysis harder (pi-calculus model checking is undecidable in general; CSP model checking is decidable for finite-state systems).

CSP gives us everything we need for the runtime model — parallel processes, synchronizing channels, static topology — without the complexity of mobility. Use CSP for describing what the hardware does. Reserve pi-calculus for reasoning about the design space (see below).

### The practical payoff: deadlock detection

Phase C flagged as a known rough edge: **"no deadlock detection tool — FIFO depth errors cause silent hangs."** This is exactly the problem CSP was built to solve. The CSP model checker FDR (Failures-Divergences Refinement) can:

1. Take a CSP description of the tile network (processes + channels + protocols)
2. Check whether any execution trace leads to deadlock (all processes blocked, no progress possible)
3. If deadlock exists, produce a minimal counterexample trace showing which processes blocked on which channels

For AIE: if we describe each tile's kernel loop as a CSP process and each ObjectFIFO as a CSP channel, FDR can tell us whether the FIFO depths we chose are sufficient to avoid deadlock. This is the missing verification layer that Phase C identified.

**Existing precedent:** there is direct prior work here. A [Cambridge group verified systolic algorithms in process algebra](https://resolve.cambridge.org/core/services/aop-cambridge-core/content/view/DEC17DE6427C6707A80F96D2A09873A3/9780511569838c4_p139-158_CBO.pdf/verification_of_a_systolic_algorithm_in_process_algebra.pdf), using a CSP-derived language to describe processing units and reducing the network to an equivalent sequential program for correctness proof. [LOTOS was used to describe and verify systolic arrays](https://link.springer.com/chapter/10.1007/978-3-031-28332-1_43) at the register-transfer level via model checking. This isn't speculative — it's a 30-year research thread applied to exactly our class of hardware.

---

## Session types: typed FIFO protocols

Session types (Honda, 1993; Honda/Vasconcelos/Kubo, 1998) extend channel types in process calculi with **protocol descriptions** — a session type specifies not just the data type of messages on a channel, but the sequence, direction, and multiplicity of communications.

### What this means for ObjectFIFOs

Today, an ObjectFIFO declaration says: "this FIFO carries INT8 tensors of shape (32, 256) between tile A and tile B, with depth 2." It does NOT say:
- How many times the producer writes before the consumer reads
- Whether the producer and consumer agree on the chunk count
- Whether the pipeline terminates correctly (producer sends exactly N chunks, consumer expects exactly N)
- Whether two FIFOs that share a tile's SRAM budget are ever simultaneously in use (resource conflict)

A session type for an ObjectFIFO would encode all of this:

```
// Session type for the depthwise conv input FIFO
type DWConvInput = !Chunk[32, 256, INT8] . // send one chunk
                   !Chunk[32, 256, INT8] . // send another
                   ... (×12, for 375 frames / 32 per chunk) ...
                   end                      // producer signals completion

// Dual type (consumer side, automatically derived)
type DWConvInput' = ?Chunk[32, 256, INT8] . // receive one chunk
                    ?Chunk[32, 256, INT8] . // receive another
                    ... (×12) ...
                    end
```

The session type checker verifies:
- **Protocol match:** producer and consumer agree on the number, order, and type of messages. If the producer sends 12 chunks but the consumer expects 13, the type checker rejects it at compile time.
- **Deadlock freedom:** if two tiles have a circular dependency through their FIFOs, session types can detect the cycle (via duality checking).
- **Resource safety:** if session types track SRAM allocation (each acquire consumes buffer space, each release frees it), the checker can verify that a tile never exceeds its 64 KB budget.

### Practical relevance

This is not academic — it addresses a real engineering problem. The IRON toolchain has **no static checker for FIFO protocol correctness.** If you misconfigure a FIFO depth, miscount the number of chunks, or create a circular dependency, the result is a silent hang on hardware with no diagnostic. You discover the bug by staring at a frozen NPU and guessing.

Session types could be the compile-time verification layer that IRON lacks. The implementation path:
1. Define session types for each ObjectFIFO (could be inferred from the algorithm + schedule)
2. Check duality (producer and consumer session types match)
3. Check termination (all sessions reach `end`)
4. Check resource bounds (SRAM usage within budget at every protocol state)

Joseph Cutler's Penn dissertation ["Stream Processing with Ordered Types"](https://cutler.pl/assets/dissertation.pdf) explores exactly this territory: using type systems to verify streaming protocol correctness. The ordered-type approach ensures that stream elements are consumed in order and that no element is dropped or duplicated — properties that map directly to ObjectFIFO acquire/release semantics.

---

## Pi-calculus: the design space, not the runtime

If CSP models what the hardware does (fixed topology, static channels), pi-calculus models the *space of possible topologies* we might choose. Pi-calculus's channel mobility — sending channel names over channels — corresponds to the design-time decision "connect this tile's output to that tile's input."

### Where pi-calculus fits

The schedule/binding design process from `tooling-and-scheduling.md`:

```
@schedule(depthwise_conv_1d)
def dwconv_ws_4tile():
    stationarity('weights')
    tile_dim('C', factor=256)
    parallel_over('C_outer')
```

This is, in pi-calculus terms, a **process that creates channels and spawns sub-processes:**

```
(νfifo_in)(νfifo_out)(νfifo_w0)(νfifo_w1)(νfifo_w2)(νfifo_w3)
  ( tile0[fifo_in, fifo_w0, fifo_out]
  | tile1[fifo_in, fifo_w1, fifo_out]
  | tile2[fifo_in, fifo_w2, fifo_out]
  | tile3[fifo_in, fifo_w3, fifo_out]
  | weight_loader[fifo_w0, fifo_w1, fifo_w2, fifo_w3]
  | input_streamer[fifo_in]
  | output_collector[fifo_out] )
```

The restriction operator (ν) creates private channels — FIFOs dedicated to specific tile pairs. Parallel composition (|) spawns tiles simultaneously. Each tile is parameterized by the channels it connects to.

**Changing the schedule** (from 4 tiles to 8, or from weight-stationary to output-stationary) is a **different pi-calculus term** — a different configuration of restrictions, channel bindings, and parallel processes. Schedule equivalence ("does this 4-tile schedule produce the same result as this 8-tile schedule?") becomes **pi-calculus bisimulation** — a well-studied mathematical equivalence with decidable fragments.

This is more precise than saying "these two schedules are equivalent because I checked the output." Bisimulation proves they're equivalent *for all inputs*, not just the test cases you tried.

### What's "mobile" in the design space

In pi-calculus, mobility means "send a channel name over a channel." In the AIE design space, the analog is:
- **DMA descriptor reconfiguration:** "the next inference phase uses a different DDR address for this FIFO" — the channel endpoint changes between phases
- **Weight block rotation:** "after processing weight block 0, reconfigure the DMA to stream block 1" — the data source changes, the channel structure persists
- **xclbin loading:** "send this topology description to the hardware" — the entire channel network is "sent" to the device, which instantiates it

None of these are runtime mobility (the hardware is static during inference). They're **compile-time / load-time mobility** — the design process creates and connects channels, then freezes the result. Pi-calculus models this phase naturally: the mobile operations happen during schedule construction, and the result is a static CSP system that runs on hardware.

---

## Rho-calculus: the meta-layer (speculative)

Rho-calculus (Meredith & Radestock, 2005) extends pi-calculus with **reflection**: you can *quote* a process (turning it into a name — a data value representing the process's code) and *dereference* a name (turning it back into a running process). This gives you higher-order processes: processes that manipulate process descriptions as data.

### The structural parallel to schedule/binding

The three-layer framework from `foundations.md`:

| Layer | Rho-calculus analog |
|---|---|
| Algorithm (layer 1) | A process definition: what computation each tile performs |
| Schedule (layer 2) | A **quoted process**: a data value describing a topology of tiles and channels, not yet instantiated |
| Binding (layer 3) | **Dereference**: instantiating the quoted topology onto physical hardware |

The schedule IS a quoted process in the rho-calculus sense: it's a description of a concurrent system (which tiles, which channels, which data flows) that exists as a manipulable data structure before being "run" (compiled to xclbin and loaded onto the device).

Schedule transformations (tiling, reordering, changing stationarity) are **operations on quoted processes** — functions from process descriptions to process descriptions. The fact that these operations preserve correctness (the Exo guarantee) corresponds to the rho-calculus property that dereference after a valid transformation produces a bisimilar process.

### What this might yield (honestly speculative)

If taken seriously, the rho-calculus framing could provide:

1. **A formal foundation for schedule transformations.** Each transformation (`tile_dim`, `set_stationarity`, `assign_cascade`) is an operation on quoted processes. The transformation is valid if the dereference of the result is bisimilar to the dereference of the original. This is more precise than Exo's effect analysis (which tracks reads/writes) — bisimulation captures the full behavioral equivalence including communication patterns.

2. **A language for meta-scheduling.** "Given a set of operator schedules, find a combined schedule for the full conformer block" is a higher-order operation: a function from schedules to schedules. Rho-calculus's reflection makes this expressible as a first-class program rather than an ad-hoc search.

3. **A bridge between the solver and the schedule DSL.** The solver from `solver-aided-scheduling.md` searches over schedule configurations. If schedules are quoted processes, the solver's search space is a subset of rho-calculus terms, and the solver's constraints are predicates on process structure. This makes the solver's operation formally characterizable.

**Honest assessment:** this is 2–3 research papers away from being practical. The theory is suggestive but the tooling doesn't exist. We would need to: (a) define a process calculus fragment specific to AIE, (b) implement a bisimulation checker for that fragment, (c) demonstrate it catches real bugs or finds real optimizations that simpler methods miss. That's a PhD project, not a Phase 0 task.

Worth tracking as a long-term research direction. Not worth building on until the concrete tools (CSP deadlock checking, session-typed FIFOs) have proven their value on real kernels.

---

## The practical ladder

From most to least immediately actionable:

### Tier 1: Session-typed FIFOs (build when we have 3+ operators)

Define session types for ObjectFIFOs. Check protocol match between producer and consumer. Detect deadlocks from circular FIFO dependencies. This solves the "silent hang" problem that Phase C identified as the primary debugging hazard.

Implementation: a Python checker that runs before IRON compilation. Takes the FIFO topology and per-tile protocol descriptions, verifies duality and termination. Could be ~500 lines of Python. Doesn't require any exotic dependency — session type checking is a well-understood algorithm.

### Tier 2: CSP model of the tile network (build when we have a conformer block)

Express the full conformer block as a CSP system. Use an existing model checker (FDR, or PAT from NUS, which is free) to verify deadlock freedom and liveness for the complete pipeline. This catches inter-operator deadlocks that per-FIFO session types might miss.

Implementation: generate CSP specifications from the schedule DSL, feed to FDR/PAT. More involved than Tier 1 but builds on established tools.

### Tier 3: Pi-calculus for schedule equivalence (research, Phase 3+)

Formalize schedule transformations as operations on pi-calculus terms. Use bisimulation to prove schedule equivalence. This gives the solver's schedule search a formal correctness foundation.

Implementation: probably requires a custom tool. Research-grade. Worth exploring after the practical tiers are validated.

### Tier 4: Rho-calculus meta-layer (long-term research)

Formalize the algorithm/schedule/binding separation as rho-calculus reflection. This is intellectually beautiful and might yield surprising tools, but it's at least 2–3 years from practical impact.

---

## The unified picture

Each formal model covers a different aspect of the system:

```
┌─────────────────────────────────────────────────────────────┐
│  Rho-calculus: the meta-layer                               │
│  Quoted processes = schedules                               │
│  Dereference = binding to hardware                          │
│  Reflection = inspect and transform schedule descriptions    │
├─────────────────────────────────────────────────────────────┤
│  Pi-calculus: the design space                              │
│  Channel creation (ν) = FIFO allocation                     │
│  Mobility = design-time topology choice                     │
│  Bisimulation = schedule equivalence                        │
├─────────────────────────────────────────────────────────────┤
│  CSP: the runtime model                                     │
│  Processes = tiles                                          │
│  Channels = ObjectFIFOs                                     │
│  Deadlock checking = FDR model checker                      │
├─────────────────────────────────────────────────────────────┤
│  Session types: the protocol layer                          │
│  Typed channels = FIFO protocols with shape/count contracts │
│  Duality checking = producer/consumer agreement             │
│  Resource tracking = SRAM budget verification               │
├─────────────────────────────────────────────────────────────┤
│  Lambda calculus: the tile-local computation                │
│  Pure functions = kernel algorithms                         │
│  (This is layer 1 from foundations.md — already covered)    │
└─────────────────────────────────────────────────────────────┘
```

Each layer of the formal stack corresponds to a layer of the engineering stack. Lambda for algorithms. Session types for FIFO protocols. CSP for the runtime communication model. Pi-calculus for the design space of topologies. Rho-calculus for the meta-level where schedules are manipulated as data.

We don't need all of these to build parakeet-aie. But knowing the stack exists means we can reach for the right formal tool when we need it — session types when we're debugging FIFO deadlocks, CSP when we're verifying a conformer block pipeline, bisimulation when we're proving two schedules are equivalent. Each tool is there when the engineering problem calls for it.

---

## Sources

- Hoare, "Communicating Sequential Processes" (1978/1985) — the foundational CSP text
- Milner, "Communicating and Mobile Systems: the Pi-Calculus" (1999) — the definitive pi-calculus reference
- Honda, "Types for Dyadic Interaction" (1993) — session types foundation
- Honda, Vasconcelos, Kubo, "Language Primitives and Type Discipline for Structured Communication-Based Programming" (1998) — multiparty session types
- Meredith & Radestock, "A Reflective Higher-Order Calculus" (2005) — rho-calculus
- [Verification of a systolic algorithm in process algebra](https://resolve.cambridge.org/core/services/aop-cambridge-core/content/view/DEC17DE6427C6707A80F96D2A09873A3/9780511569838c4_p139-158_CBO.pdf/verification_of_a_systolic_algorithm_in_process_algebra.pdf) — Cambridge, in *Theoretical Foundations of VLSI Design*
- [LOTOS for systolic array verification](https://link.springer.com/chapter/10.1007/978-3-031-28332-1_43) — register-transfer-level description and model checking
- [Hardware-accelerated execution of Pi-calculus reconfiguration schedules](https://www.researchgate.net/publication/220914902_Hardware-accelerated_execution_of_Pi-calculus_reconfiguration_schedules) — pi-calculus chip on FPGA
- [Automatic verification of systolic circuits](https://link.springer.com/article/10.1007/BF01212335) — formal specification and automatic checking
- Cutler, ["Stream Processing with Ordered Types"](https://cutler.pl/assets/dissertation.pdf) — Penn dissertation on type systems for streaming protocol correctness
- [Xilinx Vitis FIFO sizing and deadlock avoidance](https://xilinx.github.io/Vitis-Tutorials/2021-2/build/html/docs/Hardware_Acceleration/Feature_Tutorials/03-dataflow_debug_and_optimization/fifo_sizing_and_deadlocks.html) — the practical problem session types could formalize

## Open questions

1. **Is FDR (the CSP model checker) still maintained and freely available?** The University of Oxford developed it; licensing status has changed over the years. Alternative: PAT (Process Analysis Toolkit) from NUS, which is free.

2. **Can session types be inferred from the algorithm + schedule, or must they be written manually?** If the algorithm specifies tensor shapes and the schedule specifies chunk sizes, the session type (number of messages, message shape, protocol length) is fully determined. Inference might be straightforward.

3. **What's the right fragment of pi-calculus for AIE schedule descriptions?** Full pi-calculus is undecidable. We need a fragment that's expressive enough for our topology descriptions but decidable for bisimulation checking. The "finite-control" fragment (finitely many process definitions, no recursive channel creation) is likely sufficient and has decidable bisimulation.

4. **Has anyone combined session types with SMT solvers for accelerator verification?** The session type checks protocol correctness; the solver checks resource constraints (SRAM budget, tile count). Combining them would check both simultaneously. Not aware of existing work on this.

5. **Does the rho-calculus reflection actually buy anything over the informal `@algorithm/@schedule/@binding` decorators?** The formalization might enable proofs that the informal framework can't — but it also might just add notation without insight. This needs a concrete example to evaluate: take one schedule transformation, formalize it in rho-calculus, and see if the formalization reveals anything the informal version misses.
