# Phase A — Foundational Vocabulary and Core Ideas for Accelerator Dataflow Compilation

> **Status:** complete  
> **Scope:** Six Tier-1 papers per `docs/research-agenda.md`. Produced as input to `docs/theory/foundations.md`.  
> **Access depth:** Papers 1–2 accessed via Harvard HTK mirror (PDF binary, supplemented by Wikipedia and Semantic Scholar). Papers 3–4 accessed via CSAIL preprint and exo-lang.dev. Papers 5–6 accessed via MIT EEMS server and Google Cloud blog / Chip Letter deep-dive. All claims cross-checked against two or more sources.

---

## Paper 1 — Kung & Leiserson, "Systolic Arrays (for VLSI)" (CMU, 1978/1979)

**Published:** Sparse Matrix Proceedings 1978, pp. 256–282, SIAM 1979.  
**Canonical PDF:** https://www.eecs.harvard.edu/htk/static/files/1978-cmu-cs-report-kung-leiserson.pdf  
**Semantic Scholar:** https://www.semanticscholar.org/paper/Systolic-Arrays-for-(VLSI).-Kung-Leiserson/fbdf08fb10d92518b7c0571e1ae907de2c20ff76

### One-sentence thesis

A network of tightly coupled, rhythmically clocked processing elements that pipeline data through the array — keeping it in motion between neighbors rather than shuttling it back and forth to a central memory — achieves high throughput for regular, repetitive computations without a memory bandwidth bottleneck.

### Key ideas for `parakeet-aie`

1. **Locality is the only way to escape the memory wall.** The founding motivation is that VLSI pins are scarce relative to transistors. Every time data re-enters off-chip memory it costs bandwidth; systolic design minimizes these re-entries by keeping data in motion inside the array. AMD AIE tiles face the same asymmetry: compute is cheap, routing between tiles and to external DDR is the bottleneck.

2. **Processing elements are homogeneous and the interconnect is fixed.** Systolic correctness derives from every PE executing the same simple operation (multiply-accumulate) and from a statically determined wiring topology. There is no runtime dispatch. This maps directly onto AIE's VLIW cores arranged in a fixed 2D mesh with compile-time-routed streams.

3. **The algorithm must have regular data dependencies.** Convolution, matrix multiply, and similar "stencil" computations are systolic-friendly because data dependence is shift-invariant. Irregular dependency graphs (sparse attention, variable-length sequences) require decomposition into regular sub-problems before a systolic mapping applies.

### Vocabulary contributed

| Term | Definition as used in this paper |
|---|---|
| **systolic array** | A homogeneous network of processing elements, clocked globally, where each PE computes and passes data to its neighbors in a rhythmic, pipelined fashion with no access to off-chip memory during the computation. |
| **processing element (PE)** | The atomic compute unit of a systolic array; performs a simple fixed operation (typically multiply-accumulate) on locally held data and data received from upstream neighbors. |
| **dataflow (systolic sense)** | The pattern of data movement through the PE array, determined entirely by the wiring topology and clock — not by runtime control. |
| **locality** | The property that data is reused from a neighbor's register rather than re-fetched from memory. |

### Relevance to `parakeet-aie`: 5/5

This is the founding vocabulary. Every subsequent paper in the tier-1 list extends or refines it.

---

## Paper 2 — Kung, "Why Systolic Architectures?" (IEEE Computer, January 1982)

**Published:** IEEE Computer, vol. 15, no. 1, pp. 37–46, January 1982.  
**Harvard mirror:** https://www.eecs.harvard.edu/~htk/publication/1982-kung-why-systolic-architecture.pdf  
**IEEE Xplore:** https://ieeexplore.ieee.org/document/1653825/  
**Semantic Scholar:** https://www.semanticscholar.org/paper/Why-systolic-architectures-Kung/256bbe8e9fa3f5b72c24f1037ab734f9e7dd01c4

### One-sentence thesis

Special-purpose systolic devices should be the preferred implementation strategy for compute-intensive, regular algorithms because they simultaneously solve the I/O bottleneck (by reusing data across many PEs before returning it to memory) and deliver high throughput from simple, pipelineable hardware.

### Key ideas for `parakeet-aie`

1. **The I/O problem is more fundamental than the compute problem.** Kung's central diagnosis is that high-speed, special-purpose chips fail in practice when their external I/O interfaces cannot keep pace with their internal compute rates. A chip that multiplies at 1 TOps/s but can only feed data at 10 GB/s is I/O-bound, not compute-bound. `parakeet-aie` must size the AIE tile count, streaming widths, and DDR bandwidth together, not independently.

2. **Space-time tradeoff.** For a computation that takes T time steps on a single PE, one can trade spatial resources (more PEs) for time: k PEs can reduce latency to T/k at the cost of k× the silicon area. This is not simply "more parallelism is better" — it is a continuous curve, and the optimal point depends on I/O bandwidth, die area, and the roofline of the target problem. Each `parakeet-aie` kernel design should state explicitly where it sits on this curve.

3. **Pipelinability as a first-class design criterion.** Systolic designs are efficient because a new set of operands can enter the array every clock cycle once the pipeline is full. The key constraint is that pipeline stages must have equal latency. For `parakeet-aie`, this means kernel shapes and tile sizes must be chosen so that every AIE tile in a chain finishes one "row" of work in the same number of cycles.

### Vocabulary contributed

| Term | Definition as used in this paper |
|---|---|
| **space-time tradeoff** | The design choice of allocating more PEs (space) to reduce latency (time), at proportional hardware cost. Every mapping of a computation to a systolic array is a point on this curve. |
| **compute-bound** | A computation whose throughput is limited by arithmetic capacity, not data supply. Systolic design aims to make computations compute-bound by eliminating memory bottlenecks. |
| **I/O-bound** | A computation whose throughput is limited by the rate at which data can be supplied from off-chip memory, regardless of how fast the arithmetic units operate. The motivating failure mode that systolic architectures are designed to avoid. |
| **pipeline throughput** | The rate at which a systolic pipeline produces results once filled; ideally one result per clock cycle at steady state. |

### Relevance to `parakeet-aie`: 5/5

The space-time tradeoff and I/O-bound framing are the two analytical tools used to evaluate every tile-count and streaming-width decision in the project.

---

## Paper 3 — Ragan-Kelley et al., "Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines" (PLDI 2013)

**Published:** PLDI 2013. ACM DL: https://dl.acm.org/doi/10.1145/2491956.2462176  
**CSAIL preprint:** https://people.csail.mit.edu/jrk/halide-pldi13.pdf  
**CACM journal version (2018):** https://andrew.adams.pub/halide_cacm.pdf  
**Project site:** https://halide-lang.org/

### One-sentence thesis

Separating the functional description of an image processing pipeline (the *algorithm*) from all decisions about how to execute it (the *schedule*) makes it possible to explore the full tradeoff space among parallelism, locality, and recomputation without touching the algorithm code.

### Key ideas for `parakeet-aie`

1. **Algorithm and schedule are separately expressible, separately optimizable.** In Halide, an algorithm is a pure mathematical function over an integer domain; it says nothing about memory layout, tiling, vectorization, or ordering. The schedule says all of those things. Changing the schedule cannot change the answer; only the performance changes. For `parakeet-aie`, this means: express the Parakeet convolution and attention kernels as clean functional specifications first, then attach scheduling annotations targeting AIE tile counts and stream widths separately. Never let the two concerns mix.

2. **The three-way tradeoff: parallelism, locality, recomputation.** Halide makes explicit that these three goals are in tension: computing a stage earlier (for parallelism) means results must be stored until needed (hurting locality); computing just-in-time (for locality) may require recomputing some values multiple times (redundancy). There is no universally optimal schedule — the optimizer searches this space. `parakeet-aie` faces the same tradeoff: should a mel filterbank row be materialized in each AIE tile's local SRAM, or recomputed from raw samples on demand?

3. **Schedule transformations are composable and named.** Halide's schedule vocabulary (`split`, `reorder`, `tile`, `vectorize`, `parallel`, `compute_at`, `compute_root`, `fuse`) is the practical vocabulary for expressing what the Exo and polyhedral literature formalizes. `parakeet-aie` docs should adopt these names as the informal description language even if the formal backing comes from MLIR/AIE primitives.

### Vocabulary contributed

| Term | Definition as used in this paper |
|---|---|
| **algorithm (Halide sense)** | The pure functional definition of what is computed: a mapping from integer coordinates to values, with no mention of storage, ordering, tiling, or hardware. |
| **schedule** | The full set of decisions about how the algorithm is executed: order of evaluation, tiling, vectorization, parallelism, storage granularity, fusion of pipeline stages. A schedule does not change the computed result. |
| **iteration space** | The set of integer coordinate tuples over which an algorithm function is defined and must be evaluated. For a 2D convolution, this is the Cartesian product of output spatial dimensions, channels, and filter positions. |
| **compute_at** | A schedule directive specifying that a producer stage's values are computed (and stored) only in the scope of a specific loop variable of a consumer stage — the primary handle for controlling locality vs. recomputation. |
| **fusion** | The schedule decision to interleave the execution of two pipeline stages at a fine granularity, so that intermediate values never occupy a large buffer. Maximizes locality; may require recomputation if the producer has multiple consumers. |
| **tiling** | Splitting one or more loop dimensions into an outer "tile" loop and an inner "within-tile" loop, so that the working set fits in a fast memory (register file, local SRAM). |

### Relevance to `parakeet-aie`: 5/5

The algorithm/schedule separation is the single most important intellectual tool in this stack. Every `parakeet-aie` kernel design document should open with an algorithm section and a schedule section; mixing them is a design smell.

---

## Paper 4 — Ikarashi et al., "Exocompilation for Productive Programming of Hardware Accelerators" (PLDI 2022)

**Published:** PLDI 2022. ACM DL: https://dl.acm.org/doi/10.1145/3519939.3523446  
**SIGPLAN page:** https://pldi22.sigplan.org/details/pldi-2022-pldi/21/Exocompilation-for-Productive-Programming-of-Hardware-Accelerators  
**GitHub:** https://github.com/exo-lang/exo  
**Project site:** https://exo-lang.dev/  
**MIT thesis (extended):** https://dspace.mit.edu/bitstream/handle/1721.1/144822/Ikarashi_yuka_SM_2022_EECS_thesis.pdf

### One-sentence thesis

Exocompilation inverts the traditional compiler model: instead of baking target-specific optimizations into the compiler, it externalizes them to user-level *scheduling programs* that are verified correct by the compiler via effect analyses — making new hardware targets supportable without forking the compiler.

### Key ideas for `parakeet-aie`

1. **Schedules as first-class, verifiable programs.** In Exo, a schedule is not a hint or pragma — it is executable code that performs named transformations on a kernel's iteration space. The compiler's job is to verify that each transformation is semantically equivalent to the un-transformed version, using an effect system that tracks memory reads, writes, and aliasing. For `parakeet-aie`, this is the correct model for expressing AIE tile assignments and stream routing: write the schedule as an Exo script, and let the compiler reject incorrect ones rather than producing silently wrong code.

2. **User-defined hardware abstractions (instructions and memories).** Exo allows performance engineers to define new hardware primitives — custom SIMD instructions, scratchpad memories, DMA operations — in user-level library code, not by modifying the compiler. The compiler treats these as opaque black boxes with declared pre/post-conditions. This matches the AIE situation exactly: the tile's vector unit and the object-FIFO DMA primitive are not "standard" instructions, and any viable compilation approach must treat them as user-extensible atoms.

3. **Rewrite-based optimization with explicit composability.** Transformations in Exo compose: you can apply `tile`, then `reorder`, then `replace` (substitute a loop body with a hardware instruction call), building up a fully optimized kernel incrementally. Each step is individually verified. This is safer than a monolithic auto-scheduler and more maintainable than raw intrinsics. The `parakeet-aie` kernel library should adopt this composable-rewrite philosophy: every transformation applied to a Parakeet operator kernel should be a named, checkable step.

### Vocabulary contributed

| Term | Definition as used in this paper |
|---|---|
| **exocompilation** | The design principle of moving target-specific code generation and optimization policies from inside the compiler to user-level library code, with the compiler acting as a verifier rather than an optimizer. |
| **scheduling program** | An Exo-language script that applies a sequence of named, verified transformations to a kernel specification, producing an optimized implementation. Distinct from the kernel's algorithmic specification. |
| **rewrite / transformation** | A program-level operation that modifies the structure of a kernel (tiling, reordering, instruction substitution) while preserving its observable behavior, verified by the compiler's effect analysis. |
| **effect analysis** | A static analysis tracking which memory locations a statement reads and writes (and whether any aliasing exists), used to prove that a rewrite preserves program equivalence. |
| **instruction definition** | A user-provided declaration of a hardware operation (e.g., a vector MAC instruction) as a named procedure with preconditions and postconditions, allowing the compiler to substitute it during scheduling without understanding its internals. |

### Relevance to `parakeet-aie`: 5/5

Exo's philosophy ("compiler as verifier, programmer as optimizer") is stated almost word for word in `research-agenda.md` as the `parakeet-aie` escape-hatch philosophy. It is the correct model for managing AIE's non-standard instruction set.

---

## Paper 5 — Chen et al., "Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks" (ISCA 2016 + JSSC 2017)

**ISCA 2016:** https://ieeexplore.ieee.org/document/7551407/  
**MIT EEMS PDF:** https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf  
**NVIDIA Research listing:** https://research.nvidia.com/publication/2016-06_eyeriss-spatial-architecture-energy-efficient-dataflow-convolutional-neural

### One-sentence thesis

By classifying all possible dataflow strategies for CNN accelerators into a stationarity taxonomy (which data type stays put in each PE's register file), Eyeriss shows that no single prior strategy minimizes all three data-movement costs simultaneously, and introduces row-stationary (RS) as a strategy that adapts to layer shape and hardware resources by jointly optimizing all three.

### Key ideas for `parakeet-aie`

1. **Stationarity is the first design question for every kernel.** Before choosing tile sizes, PE counts, or streaming widths, you must decide which data occupies PE-local storage. That choice determines which data must be broadcast, which must be multicast, and which can be streamed sequentially. For Parakeet's Conv1D and grouped convolution layers, this question should be answered explicitly before any mapping is attempted.

2. **Energy, not FLOPs, is the right optimization metric for spatial architectures.** Eyeriss measures energy per inference, not cycles per inference, and finds that DRAM accesses dominate. Reading a value from DRAM costs roughly 200× more energy than reading from a register file. For `parakeet-aie` on power-capped devices, the first optimization pass should minimize DRAM traffic, not minimize cycle count.

3. **Row-stationary exploits multiple levels of the memory hierarchy simultaneously.** RS works by mapping one row of filter weights and one row of input feature-map pixels to a single PE, which performs a 1D convolution producing one row of partial sums. The full computation is then tiled hierarchically across the PE array. This multi-level reuse (register → inter-PE → SRAM → DRAM) is directly analogous to AIE's register → local SRAM → inter-tile stream → DDR hierarchy, and RS should be the default starting point for Parakeet's depthwise and grouped convolution layers.

### Vocabulary contributed

| Term | Definition as used in this paper |
|---|---|
| **stationarity** | The property that one class of data (weights, outputs, or inputs) remains fixed in PE-local storage for the duration of a computation sub-problem, while other data streams past. |
| **weight-stationary (WS)** | Filter weights are loaded once into PE register files and held there while input activations and partial sums stream through. Minimizes weight-read energy; may waste bandwidth on partial-sum movement. |
| **output-stationary (OS)** | Partial sums accumulate in PE register files; weights and input activations stream in. Minimizes partial-sum write energy; requires full weight and input bandwidth. |
| **input-stationary (IS)** | Input activations are held in PE register files while weights and outputs move. Balances weight and output bandwidth; suited to layers where the same input reuse factor is high. |
| **row-stationary (RS)** | One row of filter weights and one row of input feature-map pixels are mapped to a single PE, performing a 1D convolution whose partial sums accumulate locally before being passed to neighboring PEs. Adapts to varied layer shapes and minimizes all three data-movement types jointly. |
| **spatial mapping** | The assignment of loop indices (batch, channel, filter, spatial position) to physical PE coordinates in a 2D array. |
| **partial sum (psum)** | An intermediate accumulation result produced by one PE that must be combined (reduced) with psums from other PEs to produce a final output value. Inter-PE psum routing is a primary design constraint. |
| **data movement energy** | The dominant energy cost in spatial DNN accelerators, arising from loading and storing values across the memory hierarchy. Primary optimization target for `parakeet-aie` power budgets. |

### Relevance to `parakeet-aie`: 5/5

The stationarity taxonomy is the most compact and precise vocabulary for reasoning about how to map Parakeet's operator suite to AIE tiles. Every operator in Phase D should be annotated with its preferred stationarity.

---

## Paper 6 — Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit" (ISCA 2017)

**Published:** ISCA 2017. arXiv: https://arxiv.org/abs/1704.04760  
**Google Cloud blog:** https://cloud.google.com/blog/products/ai-machine-learning/an-in-depth-look-at-googles-first-tensor-processing-unit-tpu  
**Chip Letter deep-dive:** https://thechipletter.substack.com/p/googles-first-tpu-architecture

### One-sentence thesis

A 256×256 weight-stationary systolic array running quantized (INT8) matrix multiplications, with a large software-managed on-chip SRAM and a minimal CISC ISA, achieves 15–30× the inference throughput of contemporary CPUs and GPUs at 30–80× better energy efficiency, because it eliminates every architectural feature that trades latency for average-case throughput (caches, OOO execution, branch prediction).

### Key ideas for `parakeet-aie`

1. **Quantization and simple arithmetic unlock the area budget for compute.** The TPU chose 8-bit integer multiplications, accepting a small accuracy loss in exchange for a 256×256 array (65,536 MACs per cycle) that would be impossible with FP32. For `parakeet-aie`, the analogous choice is Parakeet's INT8/FP16 inference path: the XDNA2 tile's vector unit has fixed-width SIMD lanes, and choosing the right numeric format directly determines whether the encoder fits in a single-pass tile chain or requires multi-pass tiling.

2. **Software-managed memory removes hardware complexity and replaces it with scheduling complexity.** The TPU's unified buffer (28 MiB on-chip SRAM) is explicitly managed by software — there is no cache, no prefetcher, no hardware prediction of what data will be needed next. The programmer (or compiler) must schedule all data movement explicitly. AIE's local tile SRAMs are identical in character: no automatic caching, no coherence, just a scratchpad. `parakeet-aie` must treat data movement scheduling as a first-class concern, not an afterthought.

3. **The roofline model identifies the binding constraint before any code is written.** The TPU's arithmetic intensity ridge point lies at approximately 1350 MAC-operations per weight byte, far to the right of most neural network layers. This means most TPU-mapped workloads are memory-bandwidth-bound rather than compute-bound — a finding that directly drives the weight-stationary dataflow choice. For `parakeet-aie`, the equivalent roofline analysis should be performed for each Parakeet operator (convolution groups, linear projections, softmax) before any mapping decisions are made.

### Vocabulary contributed

| Term | Definition as used in this paper |
|---|---|
| **matrix multiply unit (MXU)** | The core systolic array in the TPU: a grid of MAC units through which weights are pre-loaded and inputs flow, producing output accumulations without intermediate memory traffic. |
| **unified buffer** | The large, explicitly software-managed on-chip SRAM that holds activations, intermediate results, and anything not in the systolic array. Analogous to AIE tile-local L1 SRAM. |
| **arithmetic intensity** | The ratio of arithmetic operations to bytes of memory traffic for a computation. Used in roofline analysis to determine whether a workload is compute-bound or memory-bandwidth-bound. |
| **roofline model** | A log-log plot of attainable performance vs. arithmetic intensity, with two asymptotes: a horizontal "compute roof" and a diagonal "memory bandwidth roof." The ridge point (their intersection) is the minimum arithmetic intensity needed to be compute-bound. |
| **guaranteed latency** | The TPU design philosophy of eliminating time-varying optimizations (caches, OOO, prefetch) so that execution time is deterministic and predictable — at the cost of peak average-case performance. Directly applicable to AIE's static-scheduling model. |
| **CISC accelerator ISA** | An instruction set in which each instruction encodes a high-level operation (e.g., "multiply two 256×256 matrices") rather than a scalar operation, reducing instruction-fetch overhead. The TPU has approximately 20 such instructions. |

### Relevance to `parakeet-aie`: 4/5

The TPU is the closest production precedent to what AIE wants to be. The key gap: TPU is monolithic (one big systolic array + one SRAM), while AIE is tiled (many small arrays + many small SRAMs + a routed interconnect). The mapping challenge for `parakeet-aie` is therefore harder in the multi-tile coordination dimension, but the same analytical tools (roofline, arithmetic intensity, stationarity choice) apply directly.

---

## Synthesized Vocabulary

The following definitions are precise enough for use throughout `parakeet-aie` documentation without re-definition. Terms are ordered from most fundamental to most derived.

---

### systolic array

A spatially arranged network of homogeneous processing elements (PEs) connected to their nearest neighbors, clocked synchronously, in which data flows rhythmically through the array — each PE computing a partial result from incoming data and passing it to its neighbor — without accessing off-chip memory during the computation. The defining properties are: (1) regularity of the PE network topology, (2) locality of communication (each PE speaks only to its neighbors), (3) synchronous, pipeline-style data movement.

*Source: Kung & Leiserson 1978; Kung 1982.*

---

### dataflow / dataflow graph

**(a) Dataflow model of computation:** A model in which a program is represented as a directed graph whose nodes are operations and whose edges are data dependencies. A node fires (executes) as soon as all its input tokens arrive; there is no program counter. In pure dataflow, the schedule of execution is determined entirely by data availability.

**(b) Dataflow graph:** The concrete directed graph representing a computation: nodes are operations (e.g., Conv1D, LayerNorm), edges are tensors flowing between them.

**(c) Dataflow (accelerator sense, Eyeriss):** The pattern by which operands move through a spatial PE array during a computation — specifically, which operands are held stationary in PE-local storage and which stream past. This is a scheduling decision layered on top of the dataflow graph.

Use sense (b) when discussing Parakeet's operator graph; use sense (c) when discussing PE mapping decisions. Avoid ambiguity.

---

### PE / tile

**PE (processing element):** The atomic compute unit of a systolic array or spatial accelerator. A PE holds a small register file (or scratchpad), performs a fixed arithmetic operation (typically multiply-accumulate), receives data from neighbor PEs or an ingress stream, and emits results to neighbor PEs or an egress stream.

**Tile:** In AIE and MLIR-AIE terminology, "tile" refers to one AIE core plus its associated local SRAM and DMA engine — approximately equivalent to one PE in the Kung/Eyeriss vocabulary, but with significantly more local storage and a programmable VLIW vector unit rather than a fixed MAC. In `parakeet-aie` docs, "tile" always means an AIE core-tile; "PE" is used in the general theoretical sense.

---

### stationarity (weight / output / input / row)

Stationarity describes which class of data is held fixed in PE-local storage for the duration of one computation sub-problem, while other data streams past. The choice determines the data-movement energy profile.

**Weight-stationary (WS):** Filter weights are loaded once into PE register files and remain there for many input samples. Minimizes weight-read energy. Best when the same weight is reused across many inputs (large batch or large spatial dimension). Risk: partial sums must be routed between PEs for reduction.

**Output-stationary (OS):** Each PE accumulates a partial sum for one output element. Weights and inputs stream in. Minimizes psum-write energy and avoids inter-PE psum routing. Natural choice when output reuse is high.

**Input-stationary (IS):** Input activations are held in PE register files while weights and outputs move. Suited to layers with high input reuse (e.g., grouped convolutions with many filters per group). Less common in CNN literature.

**Row-stationary (RS):** One row of filter weights and one row of input feature-map pixels are mapped to a single PE, which performs a 1D convolution and accumulates partial sums locally. Results flow to neighboring PEs for spatial reduction. RS adapts to diverse layer shapes and minimizes all three data-movement costs jointly. The Eyeriss default and the recommended starting point for `parakeet-aie` Conv1D kernels.

*Source: Chen et al. (Eyeriss) 2016.*

---

### schedule vs algorithm

**Algorithm:** The pure functional specification of a computation — what is computed, expressed as a mathematical function over an integer domain (e.g., `output[n, c, t] = sum over k of weights[c, k] * input[n, c, t+k]`). The algorithm says nothing about order of evaluation, memory layout, tiling, parallelism, or hardware. It is correct by construction.

**Schedule:** The set of decisions governing how the algorithm is executed: loop ordering, tiling factors, vectorization width, parallelism strategy, fusion of pipeline stages, placement of intermediate storage, and mapping of loop indices to hardware resources (e.g., "outer spatial loop → tile row index, inner loop → vector lane"). Changing the schedule changes performance but not correctness (assuming the schedule is valid).

Rule for `parakeet-aie`: Every kernel design document must contain a separate algorithm section and a schedule section. Code that mixes correctness-defining logic with performance annotations is a design smell.

*Source: Ragan-Kelley et al. (Halide) 2013.*

---

### rewrite / transformation

A program transformation that modifies the structure of a computation (its loop nest, memory access pattern, or instruction selection) while preserving observable behavior. In the Exo model, each rewrite is a named, composable operation (e.g., `tile`, `reorder`, `split`, `replace`) verified correct by the compiler's effect analysis before application. A sequence of rewrites constitutes a scheduling program.

Key property: rewrites are individually verified, not collectively hoped-for. An invalid rewrite is rejected at compile time, not discovered at runtime through incorrect output.

*Source: Ikarashi et al. (Exo) 2022.*

---

### space-time tradeoff

The design choice of allocating more PEs (space, i.e., silicon area or tile count) to reduce execution time (time, i.e., latency or inverse throughput) for a given computation, at proportional hardware cost. For a computation requiring T cycles on one PE, k identical PEs operating in parallel can reduce latency toward T/k, subject to the constraint that enough I/O bandwidth exists to feed all k PEs.

Every mapping of a computation to a systolic array is a point on the space-time curve. The optimal point is determined by: available I/O bandwidth (a harder constraint than compute), silicon area or tile-count budget, and the latency requirement of the application.

For `parakeet-aie`: the space-time tradeoff manifests as the question "how many AIE tiles should handle each Parakeet operator?" The answer is bounded above by the tile budget and the routing bandwidth, and bounded below by the latency target.

*Source: Kung 1982.*

---

### iteration space / polyhedron

**Iteration space:** The set of integer-coordinate tuples that index all evaluations of a function in an algorithm. For a nested loop `for i in [0,N): for j in [0,M):`, the iteration space is the N×M grid of (i, j) pairs. The iteration space is defined by the algorithm; the schedule determines the order in which points in this space are visited and how they are distributed across hardware resources.

**Polyhedron (polyhedral model):** When loop bounds are affine functions of outer loop variables and symbolic constants, the iteration space forms a convex polyhedron in integer space (a "Z-polyhedron"). The polyhedral model provides a mathematical framework for reasoning about legal reorderings, fusion, and tiling of such loops, using tools like the Integer Set Library (isl). Not all Parakeet operators have polyhedral iteration spaces (attention's sequence-length-dependent ops are problematic), but convolutions and linear projections are fully polyhedral.

*Source: Halide 2013 (iteration space); Feautrier / polyhedral literature (polyhedron — see Phase B).*

---

### static vs dynamic scheduling

**Static scheduling:** All data movement, synchronization, and computation order are determined at compile time, based solely on the program structure and hardware topology. There are no runtime decisions, no caches, no branch prediction, no prefetching. Execution is deterministic and bit-exact. Static scheduling eliminates whole classes of bugs (race conditions, cache thrashing) and whole classes of optimizations (out-of-order execution, speculative loads). It requires that the compiler have complete knowledge of tensor shapes and access patterns at compile time.

**Dynamic scheduling:** Some scheduling decisions are deferred to runtime based on data-dependent conditions (e.g., variable-length sequences, sparse tensors, conditional branches). Requires runtime support structures (schedulers, queues, token systems). More flexible, but harder to reason about and more expensive in hardware.

For `parakeet-aie`: AIE's object-FIFO model is a statically scheduled dataflow network (synchronous dataflow, per Lee & Messerschmitt 1987 — see Phase B). Parakeet's streaming ASR use case involves variable-length audio, which must be handled by chunking at the system boundary and presenting fixed-shape tensors to the static AIE kernel chain.

---

### pipeline vs parallelism

**Pipeline (temporal):** A sequence of stages arranged so that stage k+1 begins processing the output of stage k while stage k processes the next input. Throughput is limited by the slowest stage (the "bottleneck stage"). Latency is the sum of all stage latencies. Pipeline exploits temporal overlap of independent work on successive data items.

**Parallelism (spatial):** Multiple PEs or tile chains operate simultaneously on independent portions of the same data item (e.g., different output channels of a convolution). Throughput and latency both improve proportionally to the number of parallel units (up to the I/O bandwidth limit).

In practice, systolic arrays exploit both: data pipelines through the array (pipeline dimension) and multiple parallel rows of PEs compute simultaneously (spatial dimension). For `parakeet-aie`, the mel filterbank and convolution encoder can be pipelined across tile chains while each chain uses spatial parallelism across output channels.

*Source: Kung & Leiserson 1978; Kung 1982.*

---

## Source Index

| # | Type | Citation |
|---|---|---|
| 1 | url | https://www.eecs.harvard.edu/htk/static/files/1978-cmu-cs-report-kung-leiserson.pdf — Kung & Leiserson 1978 (PDF, binary; supplemented by Wikipedia and Semantic Scholar) |
| 2 | url | https://en.wikipedia.org/wiki/Systolic_array — Wikipedia on systolic arrays; cross-checked against paper vocabulary |
| 3 | url | https://www.semanticscholar.org/paper/Systolic-Arrays-for-(VLSI).-Kung-Leiserson/fbdf08fb10d92518b7c0571e1ae907de2c20ff76 — Semantic Scholar entry for Kung & Leiserson 1978 |
| 4 | url | https://www.eecs.harvard.edu/~htk/publication/1982-kung-why-systolic-architecture.pdf — Kung 1982 (PDF binary) |
| 5 | url | https://ieeexplore.ieee.org/document/1653825/ — Kung 1982 IEEE Xplore entry |
| 6 | url | https://www.semanticscholar.org/paper/Why-systolic-architectures-Kung/256bbe8e9fa3f5b72c24f1037ab734f9e7dd01c4 — Kung 1982 Semantic Scholar |
| 7 | url | https://people.csail.mit.edu/jrk/halide-pldi13.pdf — Halide PLDI 2013 preprint |
| 8 | url | https://dl.acm.org/doi/10.1145/2491956.2462176 — Halide PLDI 2013 ACM DL entry |
| 9 | url | https://halide-lang.org/ — Halide project site; algorithm/schedule documentation |
| 10 | url | https://decomposition.al/blog/2017/10/30/notes-on-halide-and-distributed-halide/ — detailed Halide schedule vocabulary writeup |
| 11 | url | https://dl.acm.org/doi/10.1145/3519939.3523446 — Exo PLDI 2022 ACM DL |
| 12 | url | https://pldi22.sigplan.org/details/pldi-2022-pldi/21/Exocompilation-for-Productive-Programming-of-Hardware-Accelerators — PLDI 2022 program entry with abstract |
| 13 | url | https://exo-lang.dev/ — Exo project site; scheduling philosophy and vocabulary |
| 14 | url | https://github.com/exo-lang/exo — Exo GitHub; user library and instruction definition model |
| 15 | url | https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf — Eyeriss ISCA 2016 (PDF, partially fetched via MIT EEMS) |
| 16 | url | https://ieeexplore.ieee.org/document/7551407/ — Eyeriss ISCA 2016 IEEE entry |
| 17 | url | https://starkerfirst.github.io/PaperReading/2022/12/04/Eyeriss — detailed Eyeriss paper reading note with stationarity definitions |
| 18 | url | https://arxiv.org/abs/1704.04760 — TPU ISCA 2017 arXiv abstract |
| 19 | url | https://cloud.google.com/blog/products/ai-machine-learning/an-in-depth-look-at-googles-first-tensor-processing-unit-tpu — Google Cloud TPU deep-dive blog |
| 20 | url | https://thechipletter.substack.com/p/googles-first-tpu-architecture — Chip Letter TPU architecture analysis (MXU mechanics, weight-stationary flow, roofline) |
| 21 | url | https://alastairreid.github.io/RelatedWork/papers/jouppi:isca:2017/ — TPU paper summary with architectural detail |

---

## Open Questions

1. **Kung 1982 design rules for I/O balance.** The paper reportedly enumerates specific heuristics for sizing a systolic array relative to off-chip I/O bandwidth. The binary PDF was inaccessible as text; these rules should be extracted from a scanned or text-layer version and added to the vocabulary above.

2. **Halide's formal iteration space definition.** The PLDI 2013 paper gives a precise mathematical definition of the iteration space and its interaction with `compute_at` scoping. Phase C (AIE reality check) should verify how MLIR-AIE's `object_fifo` maps to Halide's iteration space model.

3. **Exo's effect analysis formal rules.** The paper describes an effect system for proving rewrite equivalence, but the GitHub and project site do not expose the formal inference rules. Relevant for Phase E (tooling evaluation): can Exo express AIE object-FIFO transfers as instruction definitions, and do the effect analyses cover DMA aliasing?

4. **Input-stationary in Parakeet context.** IS is least analyzed in the surveyed literature. It may be relevant for Parakeet's 1D grouped convolution layers where the same input frame is multiplied by many small filter groups. Phase D should determine whether IS offers an advantage over WS for those layers on XDNA2 tile counts.

5. **Row-stationary on non-square PE arrays.** RS is derived for 2D PE arrays. AIE's tile mesh is 2D but with a fixed aspect ratio that may not match filter dimensions. The mismatch between RS's assumed PE array shape and AIE's actual tile mesh needs quantification in Phase C/D.

6. **Static scheduling boundary for streaming ASR.** The TPU and Eyeriss analyses assume fixed-batch, fixed-shape inputs. Parakeet in streaming mode presents variable-length audio. The precise rule for where variable-length chunking must happen (host CPU, AIE DMA controller, tile boundary) is not resolved by any of the surveyed papers and is a `parakeet-aie`-specific design question.
