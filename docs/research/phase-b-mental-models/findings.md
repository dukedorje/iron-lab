# Phase B — Mental Models for Programming Dataflow Accelerators

> Grounded in the Phase A foundational literature plus freely accessible project documentation and secondary sources. Each model is expanded with a precise framing, a concrete example, implications for AIE programming, and conditions where the model breaks down.

---

## 1. Computation is a dataflow graph, not a sequence of instructions

**Framing.** In a dataflow model, a program is a directed graph of operators where edges represent data dependencies and nodes represent transformations. Execution is driven by data availability, not by a program counter stepping through instructions. Lee & Messerschmitt's Synchronous Data Flow (SDF, 1987) formalized this: actors fire when tokens arrive on all input edges, produce a fixed number of tokens on output edges, and the entire schedule can be computed statically at compile time [1].

**Concrete example.** A 3-stage pipeline: mel-spectrogram → conv-subsample → conformer-block. In a sequential (von Neumann) model, you'd write a function that calls each stage in order. In a dataflow model, you wire three actors together with FIFOs. The mel actor fires when an audio chunk arrives, pushes 80-bin frames onto FIFO A; the conv actor fires when FIFO A has enough frames, pushes subsampled features onto FIFO B; the conformer actor fires when FIFO B fills. All three can be executing simultaneously on different data — mel processing chunk N+1 while conformer processes chunk N-1.

**Implications for AIE:**
- Each AIE tile IS a dataflow actor. Its object FIFOs are the edges. The tile fires when input FIFOs have data and stalls when they don't. You don't write "call conv then call attention" — you wire tiles together and data flows.
- Pipeline parallelism comes free from the graph structure, not from explicit thread management.
- The schedule (which tile fires when) is determined at compile time by FIFO depths and DMA timing, not at runtime by a scheduler.

**When this breaks down:** Workloads with data-dependent control flow (early exit, variable-length sequences, sparse attention with runtime-determined indices) don't fit pure SDF because the token production rate varies. Parakeet's fixed-shape encoder is pure SDF; the TDT decoder's variable-length output sequence is the boundary case.

---

## 2. Algorithm vs schedule are separable concerns

**Framing.** Halide (Ragan-Kelley et al., PLDI 2013) introduced the principle that the *what* of a computation (the algorithm: "output[x,y] = sum over k of A[x,k] * B[k,y]") should be written separately from the *how* (the schedule: "tile x by 32, vectorize the inner loop, compute partial sums in local memory, parallelize across tiles"). The algorithm is a pure mathematical specification with no storage, ordering, or placement decisions. The schedule transforms it into an executable program by specifying tiling, fusion, recomputation, and memory placement [2][3].

**Concrete example.** A 2D convolution with a 3×3 filter. The algorithm: `out[x,y] = sum_{dx,dy} in[x+dx, y+dy] * w[dx,dy]`. One schedule tiles x by 8 and y by 8, stores the input tile in local SRAM, and vectorizes the inner reduction — this is good for a tile with 64 KB scratchpad. A different schedule tiles x by 32 and streams the input row-by-row — better for a tile with less SRAM but more DMA bandwidth. Same algorithm, two schedules, two very different performance profiles.

**Implications for AIE:**
- When writing IRON kernels, resist the urge to bake tiling decisions into the algorithm. Write the operator definition as a pure function first, then express placement (which tiles), partitioning (how data is split across tiles), and buffering (FIFO depths, double-buffer vs single) as separate scheduling decisions.
- The `parakeet-aie` architecture doc (`docs/architecture.md`) embodies this: the Operator trait defines the algorithm, the runtime handles the schedule.
- Changing the schedule (e.g., different tiling for a different XDNA2 SKU with different tile counts) should not require touching the operator definition.

**When this breaks down:** When the algorithm itself must be reformulated for the hardware — e.g., flash attention rewrites the attention algorithm to avoid materializing the full QK^T matrix, which is not a schedule change but an algorithmic change. For Parakeet's relatively small attention heads (d_model ÷ num_heads), this is unlikely to be necessary.

---

## 3. Explicit rewrites, not magic

**Framing.** Exo (Ikarashi et al., PLDI 2022) inverts the traditional compiler: instead of the compiler choosing optimizations, the programmer writes a sequence of named transformations (split, reorder, stage_mem, replace_with_intrinsic) and the compiler's job is to verify that each transformation preserves program equivalence. If the rewrite is sound, the compiler applies it; if not, it gives an error. The programmer controls *what* happens; the compiler guarantees *correctness* [4][5].

**Concrete example.** You start with a naive matmul. You apply `divide_loop('i', 8)` to tile the outer loop. Then `reorder_loops('i_inner', 'j')` to improve locality. Then `stage_mem('A', 'A_local', accum_loop)` to load a block of A into scratchpad. Then `replace(matmul_8x8_intrinsic)` to swap the inner kernel with a hardware-specific MAC sequence. Each step is a verifiable transformation, not a mysterious compiler flag.

**Implications for AIE:**
- This is the "escape hatch" philosophy from `docs/architecture.md` made concrete: every abstraction layer should let the programmer reach through it and specify explicit transformations.
- When a kernel underperforms, the fix should be expressible as a rewrite ("add a stage_mem here", "change the tiling factor from 8 to 16") rather than "rewrite the whole thing from scratch."
- IRON doesn't have Exo's formal verification, but the mental discipline still applies: think of scheduling decisions as named, composable, individually testable transformations.

**When this breaks down:** When the search space is too large for a human to explore manually. Auto-scheduling (like TVM's Ansor) can find schedules a human wouldn't think of for unfamiliar hardware. Since AIE's hardware model is relatively simple and well-understood, manual scheduling is tractable for Parakeet's ~15 operator types — but it wouldn't scale to hundreds of model architectures.

---

## 4. Stationarity is the first question

**Framing.** For any tensor operation mapped to a spatial array, the first design question is: which data stays resident ("stationary") in each processing element across time steps, and which data streams through? The Eyeriss taxonomy (Chen et al., ISCA 2016) names four strategies: weight-stationary (WS: weights stay in PE, activations stream), output-stationary (OS: partial sums accumulate in PE, inputs stream), input-stationary (IS: input activations stay, weights stream), and row-stationary (RS: a 1D slice of all three stays, minimizing total data movement) [6][7].

**Concrete example.** Matrix multiply C = A × B on a 4×4 tile grid. In weight-stationary mode, each tile holds a 4×4 block of B permanently in local SRAM; rows of A stream left-to-right through the array; partial sums accumulate locally. DMA cost: stream A once, stream C out once, B never moves. In output-stationary mode, each tile accumulates one block of C; both A rows and B columns stream through. DMA cost: stream both A and B, but each C block is written only once. The right choice depends on the relative sizes of A, B, and C and the ratio of compute to memory bandwidth.

**Implications for AIE:**
- For Parakeet's depthwise convolutions, the weights are small (kernel_size × channels) — weight-stationary is almost certainly right: load weights once, stream audio features through.
- For attention's QK^T, neither Q nor K is naturally "small enough to be stationary" — this is the hard case. Output-stationary (accumulate the attention score in the PE) is likely the best default.
- For feed-forward layers (large weight matrices), weight-stationary if the weights fit in tile SRAM; otherwise tiled weight-stationary with periodic weight reload.

**When this breaks down:** When the data reuse pattern doesn't fit any clean stationarity category — e.g., MoE gating where the active expert set is data-dependent, or sparse attention where the access pattern isn't known at compile time. Parakeet has neither of these.

---

## 5. Space-time tradeoff

**Framing.** H.T. Kung (1982) established that for systolic computations, there is a fundamental tradeoff between space (number of PEs) and time (number of clock cycles). Using k PEs instead of 1 reduces latency by up to a factor of k, but with diminishing returns as communication overhead grows and as the problem size stops dividing evenly across PEs. The design rule: size the array relative to I/O bandwidth, not relative to peak compute — a wider array starved of data is slower than a narrower array that's always fed [8].

**Concrete example.** A 256-element vector dot product. With 1 PE: 256 cycles. With 8 PEs (each handling 32 elements): 32 cycles compute + ~8 cycles to reduce partial sums = 40 cycles. With 32 PEs (each handling 8 elements): 8 cycles compute + ~32 cycles to reduce partial sums across the longer chain = 40 cycles — no improvement. The turning point is where reduction/communication cost equals the compute savings.

**Implications for AIE:**
- XDNA2 has 32 compute tiles. For Parakeet's encoder, we probably don't want to use all 32 for one conformer block — the DMA fan-out overhead would starve the tiles. Better to pipeline 4–8 tiles per stage and overlap stages.
- The DMA-bound utilization reported in the mlir-aie programming guide (22% MAC utilization on a scalar example) is a concrete instance of this: the array is wider than the memory bandwidth can feed.
- Before deciding tile count per operator, compute the I/O-balance point: at what tile count does DMA latency equal compute latency?

**When this breaks down:** When the workload is embarrassingly parallel with no reduction (e.g., element-wise activation functions). There, more PEs always helps up to the point where the data itself doesn't divide further. Parakeet's SiLU/GeLU activations are in this category — use all available tiles.

---

## 6. Locality is performance

**Framing.** For dense tensor operations on spatial accelerators, the arithmetic (multiply-accumulate) is effectively free — it's the movement of data to the compute unit that dominates cost. A DRAM access costs roughly 200× the energy of a register read (Eyeriss, 2016 [6]). Performance optimization is therefore almost entirely about minimizing data movement: keeping data in the fastest memory tier for as long as possible, reusing it across as many computations as possible before evicting.

**Concrete example.** A 256×256 matmul. If you stream both matrices from DDR for every output element, you move 256 × 256 × 256 × 2 = 33.5 MB of data for 16.7M MACs — arithmetic intensity of 0.5 MAC/byte. If you tile to 32×32 blocks, load each block into tile SRAM, and reuse it across 8 output blocks, data movement drops 8× and arithmetic intensity rises to 4 MACs/byte. Same compute, 8× less data movement, 8× better energy efficiency.

**Implications for AIE:**
- Tile SRAM (64 KB per compute tile, 512 KB per memory tile) is the "fast tier." Every operator design should start with the question "what fits in 64 KB and how many times can I reuse it before it leaves?"
- Object FIFO ping-pong buffering (depth ≥ 2) lets you overlap DMA and compute — but only if the compute per buffer is large enough to hide the DMA latency. This is the pipeline balance calculation.
- For Parakeet's depthwise convolution, the conv weights (~kernel_size × d_model × sizeof, maybe 4–16 KB) fit easily in one tile's SRAM and are reused across the entire time axis — perfect locality.

**When this breaks down:** When the workload has inherently low arithmetic intensity (e.g., element-wise operations, embedding lookups) where each datum is used exactly once. There's no locality to exploit — you're purely bandwidth-bound. Parakeet's LayerNorm and residual additions are in this category.

---

## 7. Memory hierarchy is spatial, not vertical

**Framing.** On a GPU or CPU, memory hierarchy is vertical: registers → L1 cache → L2 cache → L3 cache → DRAM, with each level larger, slower, and automatically managed by hardware. On AIE, memory hierarchy is spatial: my tile's SRAM (1 cycle) → neighbor's SRAM (1 cycle, direct access) → memory tile SRAM (a few cycles, via stream switch) → DDR (many cycles, via shim DMA). There are no caches, no transparent prefetching, no coherency protocol. You route data between physical locations by choosing where kernels live on the grid [9].

**Concrete example.** On a GPU, you write `shared_memory[threadIdx.x] = global_memory[idx]` and the hardware figures out the caching. On AIE, you declare an ObjectFifo from tile (2,3) to tile (2,4) with depth 2, and the compiler generates DMA descriptors that physically move data between those two tiles' SRAM banks using ping-pong buffering. If you want the data to reach tile (4,3), you either route it through intermediate tiles or set up a longer DMA path through the stream switch network.

**Implications for AIE:**
- Kernel placement IS memory hierarchy design. Putting a producer and consumer on adjacent tiles gives them shared-SRAM access (fast); putting them across the array forces stream-switch routing (slower).
- For Parakeet's conformer block (attention → conv → FFN), placing these operators on adjacent tile groups minimizes inter-operator data movement.
- There's no "just allocate more memory" escape — if your working set exceeds 64 KB, you must either stream it, use a neighbor's SRAM, or go to the memory tile. Each option has different latency and programming complexity.

**When this breaks down:** When the data access pattern is irregular and you can't predict at compile time which tile will need which data. CPU/GPU caches handle this gracefully via demand paging; AIE has no such mechanism. Parakeet's regular access patterns mean this isn't a problem.

---

## 8. Static scheduling removes classes of both bugs and optimizations

**Framing.** AIE's static scheduling model (all DMA transfers and VLIW bundles determined at compile time) eliminates entire categories of runtime unpredictability: no cache misses, no branch mispredictions, no priority inversions, no GC pauses, no interrupt jitter. In exchange, it eliminates the ability to adapt at runtime: no dynamic load balancing, no speculative execution, no data-dependent branching without pre-allocating for all paths [10].

**Concrete example.** A CPU matmul library can detect at runtime that one matrix is sparse and switch to a sparse kernel. An AIE matmul kernel cannot — it will execute the dense schedule regardless of input sparsity, wasting cycles on zero multiplies. Conversely, the AIE kernel's latency is perfectly predictable: exactly N cycles every time, no variance, no tail latency.

**Implications for AIE:**
- For Parakeet's fixed-shape inference, static scheduling is pure upside: every conformer block processes the same-shaped tensor every time. No runtime adaptation is needed.
- Streaming ASR introduces one dynamic element: audio chunks may be shorter than 30 seconds. The static schedule must be parameterized for the worst-case chunk length, potentially wasting cycles on short chunks. (Or: compile multiple xclbins for different chunk lengths.)
- Testing benefits enormously: bit-exact determinism means one golden-output test per operator is sufficient, and regression tests can check cycle counts, not just correctness.

**When this breaks down:** Variable-length sequences, early stopping, mixture-of-experts with data-dependent gating, or any workload where the optimal compute strategy depends on the input content. Language model decoding (variable output length) is the classic failure case — and precisely why AMD routes LLM decode to the iGPU.

---

## 9. Confluence as a gift

**Framing.** A computation is confluent if any valid execution order produces the same result. SDF graphs are confluent by construction when FIFO buffer sizes are correctly chosen: actors fire when ready, the order doesn't matter, and the final output is deterministic [1]. Lafont's interaction combinators (1997) achieve the same property through a different mechanism: local rewrite rules that provably don't interfere [11]. On AIE, correctly wired object-FIFO graphs inherit SDF confluence: the same input produces bit-exact the same output regardless of DMA timing.

**Concrete example.** Two tiles computing partial sums of a reduction. If tile A finishes before tile B, tile A's result sits in the FIFO until tile B catches up. If B finishes first, B waits. Either way, the final sum is identical. No race condition, no non-deterministic interleaving, no need for mutexes.

**Implications for AIE:**
- Correctness testing is crisp: run once, save the output, compare forever. No flaky tests from timing-dependent races.
- Performance profiling is also deterministic: cycle counts don't vary between runs (assuming no external memory contention), so a single measurement is representative.
- This property must be *preserved* by our operator implementations — it's not automatic. If we introduce any non-FIFO synchronization (e.g., polling a shared variable), we lose confluence and gain all the debugging pain of concurrent programming.

**When this breaks down:** When the application has inherently non-deterministic inputs (e.g., two microphones arriving at slightly different times) or when you intentionally break confluence for performance (e.g., approximate computing, lossy compression in the pipeline). Parakeet's single-stream audio input is fully deterministic.

---

## 10. Performance-by-construction, not by profiling

**Framing.** Modern GPU programming follows a profile-driven optimization loop: write it, run it, look at the profiler, tweak it, repeat. You discover performance empirically because the GPU's runtime scheduler, cache hierarchy, and warp interleaving make analytical prediction intractable. AIE's static scheduling model inverts this: because every DMA transfer and compute cycle is known at compile time, you can predict performance analytically *before running anything*. Measurements should confirm your analytical model, not replace it. When prediction and measurement diverge, the bug is usually in your model, and finding it teaches you something real about the hardware [12].

**Concrete example.** For a tiled matmul on 4 tiles: compute cycles = (M × K × N) / (tiles × MACs_per_cycle). DMA cycles = (input_bytes + output_bytes) / DMA_bandwidth. Total = max(compute, DMA) if perfectly overlapped, or compute + DMA if not. You predict 400 cycles. You measure 520 cycles. The 30% gap must come from somewhere: DMA setup overhead? Bank conflict? VLIW stall? Each possibility is testable. Tools like Timeloop formalize this kind of analysis for design-space exploration, though no AIE-specific model currently exists.

**Implications for AIE:**
- Every kernel in `parakeet-aie` should ship with an analytical performance model alongside the implementation. The model predicts cycles; the test harness measures them; discrepancies are bugs in one or the other.
- The `OpStats` return value in our Operator trait (see `docs/architecture.md`) is how we capture this: every operator invocation reports its cycle count, DMA wait time, and MAC utilization.
- This discipline catches performance regressions early — not "the benchmark got 5% slower" but "the DMA wait went from 12 cycles to 45 cycles in the conv operator after Tuesday's change."

**When this breaks down:** When the hardware has significant non-determinism (cache behavior, thermal throttling, DVFS) or when the computation is irregular enough that analytical models become intractable. Neither applies to AIE running fixed-shape Parakeet inference.

---

## Sources

- [1] Lee & Messerschmitt, "Synchronous Data Flow" (Proc. IEEE, 1987). Accessed via IEEE abstract and Wikipedia: https://en.wikipedia.org/wiki/Synchronous_Data_Flow
- [2] Halide project: https://halide-lang.org/ ; Halide PLDI 2013 preprint: https://people.csail.mit.edu/jrk/halide-pldi13.pdf
- [3] Halide schedule walkthrough: https://decomposition.al/blog/2017/10/30/notes-on-halide-and-distributed-halide/
- [4] Exo project: https://exo-lang.dev/
- [5] Exo GitHub: https://github.com/exo-lang/exo
- [6] Eyeriss ISCA 2016: https://eems.mit.edu/ ; stationarity taxonomy reading: https://starkerfirst.github.io/PaperReading/2022/12/04/Eyeriss
- [7] Wikipedia: https://en.wikipedia.org/wiki/Dataflow_architecture
- [8] Kung, "Why Systolic Architectures?" (IEEE Computer, 1982). Accessed via Semantic Scholar and ETH Zurich seminar notes.
- [9] mlir-aie programming guide: https://github.com/Xilinx/mlir-aie/tree/main/programming_guide
- [10] `parakeet-aie` AIE programming model doc: `/home/dorje/work/AI/parakeet-aie/docs/aie-programming-model.md`
- [11] `parakeet-aie` interaction combinators position: `/home/dorje/work/AI/parakeet-aie/docs/theory/interaction-combinators-and-dataflow.md`
- [12] Timeloop project: https://github.com/NVlabs/timeloop ; MAESTRO: https://maestro.ece.gatech.edu/
