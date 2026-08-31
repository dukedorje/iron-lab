# Foundations: How to Think About AIE

> This document is the intellectual starting point for IRON Lab (this repo). It builds from one constraint to a complete mental model for designing AIE kernels. Everything else in the project — architecture, roadmap, operator designs — rests on the framing here.
>
> Grounded in Phase A (Kung, Halide, Exo, Eyeriss, TPU), Phase B (mental models), and Phase C (XDNA2 reality check). See `docs/research/` for the raw findings.

---

## The one constraint

Compute is abundant. Bandwidth is scarce. Everything follows from this.

An XDNA2 tile can perform 64 multiply-accumulates per cycle. It can load 512 bits (two 256-bit loads) per cycle from its local 64 KB SRAM. But to get data from DDR into that SRAM, it must traverse: shim DMA → stream switch → memory tile (512 KB staging) → tile DMA → local SRAM. That path is narrow, shared, and slow relative to the compute it feeds.

The mlir-aie programming guide demonstrates this concretely: a trivial scalar multiply achieved **22% MAC utilization** — 72 cycles of compute waited on 512 cycles of DMA. The arithmetic was free. The data movement was the entire cost.

This is Kung's 1978 insight applied to 2026 silicon: *a fast chip starved of data is a slow chip.* Every design decision in this project is, at bottom, a decision about how to keep tiles fed.

---

## The three layers

Most accelerator literature talks about two layers: what to compute (the algorithm) and how to execute it (the schedule). AIE forces a third layer into first-class status because there is no cache to hide it.

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: ALGORITHM                                         │
│  "What mathematical function does this operator compute?"   │
│                                                             │
│  Pure math. No mention of tiles, memory, ordering, or       │
│  hardware. A function from input tensors to output tensors.  │
│                                                             │
│  Example: out[t, c] = Σ_k  weights[c, k] · in[t + k, c]   │
├─────────────────────────────────────────────────────────────┤
│  Layer 2: TILE SCHEDULE                                     │
│  "Which tiles run it, what's stationary, how is work split?"│
│                                                             │
│  Stationarity choice (weights stay, activations stream).     │
│  Tiling factors (how big a chunk per tile per step).         │
│  Tile count (how many tiles, which rows/columns).            │
│  Loop ordering within each tile.                             │
│                                                             │
│  Example: weight-stationary on 4 tiles in column 3,          │
│  each tile handles 256 channels, activations stream T-wise.  │
├─────────────────────────────────────────────────────────────┤
│  Layer 3: DATA ROUTING                                      │
│  "How do bytes physically move through the array?"           │
│                                                             │
│  FIFO wiring between tiles. DMA descriptor configuration.    │
│  Ping-pong buffer depths. Cascade vs stream-switch choice.   │
│  DDR → shim → memory tile → compute tile staging.            │
│  4D strided descriptors for in-flight reshaping.             │
│                                                             │
│  Example: ObjectFifo(shim, mem_tile, depth=2, dtype=bf16)    │
│  → ObjectFifo(mem_tile, tile_3_2, depth=2) with 4D stride   │
│  extracting 32×128 weight blocks from a 1024×1024 matrix.   │
└─────────────────────────────────────────────────────────────┘
```

**Layer 1** is the domain of correctness. Change the algorithm and you change the answer. This layer should be expressible as a pure function with no hardware concepts — just tensor indices and arithmetic.

**Layer 2** is the domain of Halide and Exo. It determines *performance* without changing *correctness*. A different schedule (different tiling, different stationarity, different tile count) gives the same mathematical result at a different speed. Schedules should be expressible as named, composable, individually testable transformations.

**Layer 3** is what AIE makes explicit that GPUs hide. On a GPU, you write `shared_memory[idx] = global_memory[idx]` and the hardware handles the rest — caching, prefetching, coalescing. On AIE, you specify exactly which DMA engine moves which bytes from which address to which tile's SRAM bank at which point in the pipeline. There is no hardware between your declaration and the data movement. Get layer 3 wrong and the tiles sit idle while DMA stalls.

**The discipline:** these three layers must be separable in the code. If an operator definition (layer 1) contains FIFO wiring (layer 3), it cannot be retargeted to a different tile layout. If a DMA configuration (layer 3) embeds tiling factors (layer 2), you cannot change the schedule without rewriting the routing. The architecture doc's Operator trait / Kernel layer / Device layer separation exists to enforce this.

---

## The view from a tile

Every tile in the array sees the same world:

```
                    cascade in (from left neighbor)
                         │
          ┌──────────────┴──────────────┐
 IN ────→ │         64 KB SRAM          │ ────→ OUT
 FIFO     │                             │      FIFO
(stream)  │  ┌───────────────────────┐  │    (stream)
          │  │    stationary data    │  │
          │  │  (weights, constants) │  │
          │  │  loaded once, reused  │  │
          │  │  across all frames    │  │
          │  └───────────────────────┘  │
          │                             │
          │  ┌───────────────────────┐  │
          │  │    streaming buffer   │  │
          │  │  (ping-pong: A / B)  │  │
          │  │  DMA fills B while   │  │
          │  │  compute runs on A   │  │
          │  └───────────────────────┘  │
          │                             │
          │  VLIW core: every cycle     │
          │  load + MAC + store         │
          │  (6 slots, all parallel)    │
          │                             │
          └──────────────┬──────────────┘
                         │
                    cascade out (to right neighbor)
```

A tile has three categories of data:

1. **Stationary data.** Loaded once into SRAM (typically at kernel start or at the beginning of a layer), reused across many compute steps. Weights are the classic stationary resident. At 64 KB per tile, a depthwise conv kernel (9 taps × 1024 channels × 2 bytes = 18 KB) fits comfortably with room to spare. A dense GEMM weight block (e.g., 32×128 × 2 bytes = 8 KB) also fits. But a full FFN weight matrix (1024×4096 × 2 bytes = 8 MB) does not — it must be streamed in blocks, each block stationary for a few compute steps before being replaced.

2. **Streaming data.** Arrives on input FIFOs, is consumed by the compute kernel, and departs on output FIFOs. Activation tensors (audio frames, intermediate features) are the classic streaming data. The tile doesn't need to hold the full activation tensor — just the current chunk, sized to fit the ping-pong buffer.

3. **Transient intermediates.** Partial sums, attention scores, activation function outputs. These live briefly in SRAM or accumulators, are consumed by the next operation in the same tile, and never leave. Fusing operations (e.g., matmul → SiLU → residual add in a single tile) maximizes transient data and minimizes streaming data.

The **stationarity choice** (Layer 2) is the decision about which category each tensor falls into. The **FIFO configuration** (Layer 3) is the decision about how streaming data arrives and departs. The **SRAM budget** (64 KB, partitioned into 4 × 16 KB banks) constrains both.

---

## Memory is geography

On a CPU, memory is a vertical stack: registers → L1 → L2 → L3 → DRAM. You write code and the hardware decides what lives where, transparently, through caching.

On AIE, memory is a map. Physical locations, physical distances, explicit routes:

```
                    DDR (LPDDR5X, shared with CPU + iGPU)
                         │
                    ┌────┴────┐
                    │  Shim   │  Row 0 — the only door to the outside
                    │  DMA    │  2 channels, 4B granularity
                    └────┬────┘
                         │  4D strided descriptors
                    ┌────┴────┐
                    │ Memory  │  Row 1 — 512 KB L2 staging
                    │  Tile   │  one per column, shared by 4 compute tiles
                    └────┬────┘
                   ╱     │     ╲
          ┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐
          │Tile   │ │Tile   │ │Tile   │ │Tile   │  Rows 2–5
          │(col,2)│ │(col,3)│ │(col,4)│ │(col,5)│  64 KB L1 each
          └───┬───┘ └───┬───┘ └───┬───┘ └───┬───┘
              └────cascade────cascade────cascade──→
              (free systolic accumulation path)
```

**× 8 columns = the full XDNA2 array.**

The implications:

- **Your neighbor's SRAM is your L2.** Adjacent tiles in a column can directly access each other's memory (north/south). Placing a producer and consumer on neighboring tiles gives you the lowest-latency data transfer possible — no DMA, no stream switch, just a direct memory read.

- **The memory tile is your L3.** At 512 KB, it's 8× larger than a compute tile's SRAM. It stages data between DDR and the compute tiles. For weight streaming, the pattern is: DDR → shim DMA → memory tile (holds the next weight block) → tile DMA → compute tile (holds the current weight block). Double-buffering at the memory tile level lets DDR-to-memory-tile DMA overlap with memory-tile-to-compute-tile DMA.

- **DDR is your last resort.** Every byte from DDR traverses the shim, contends with other columns, and contends with the CPU and iGPU. The SoC-level ceiling is ~89–120 GB/s; the NPU's practical share under mixed load is estimated at 30–60 GB/s. Minimizing DDR traffic is the single highest-leverage optimization.

- **Placement is a memory hierarchy decision.** When you place operator A on tile (3,2) and operator B on tile (3,3), you've decided they share a column's memory tile and can use cascade streaming. If you place B on tile (5,2) instead, data must traverse the stream switch — higher latency, consumes routing resources. Tile placement *is* memory hierarchy design.

### The numbers

| Memory tier | Size | Access latency | Who manages it |
|---|---|---|---|
| Vector registers | 9 × 512-bit accumulators | 0 cycles (bypass) | Compiler (VLIW scheduling) |
| Tile L1 SRAM | 64 KB (4 × 16 KB banks) | 1 cycle | Programmer (explicit loads/stores) |
| Neighbor L1 | 64 KB (adjacent tile) | 1 cycle (direct access) | Programmer (neighbor read) |
| Memory tile L2 | 512 KB per column | ~few cycles (DMA) | Programmer (ObjectFifo) |
| DDR | Shared, ~30-60 GB/s effective | ~100s of cycles (DMA) | Programmer (ObjectFifo + shim) |

**Total on-chip for XDNA2 (NPU4):** 32 × 64 KB compute + 8 × 512 KB memory = **6 MB.**

---

## DMA is the game

If compute is free and bandwidth is scarce, then the DMA engine — not the VLIW core — is the performance-critical component of each tile. The art of AIE programming is the art of keeping the DMA pipeline full.

### Ping-pong buffering

The single most important mechanism. An ObjectFifo with `depth ≥ 2` tells the hardware: "allocate two buffers (A and B). While the compute kernel processes buffer A, the DMA fills buffer B with the next chunk. When compute finishes A and DMA finishes B, swap them."

```
Time →   ┃ Step 1      ┃ Step 2      ┃ Step 3      ┃
─────────╋━━━━━━━━━━━━━╋━━━━━━━━━━━━━╋━━━━━━━━━━━━━╋
Compute  ┃ process A₀  ┃ process B₀  ┃ process A₁  ┃
DMA      ┃ fill B₀     ┃ fill A₁     ┃ fill B₁     ┃
```

Without ping-pong (depth=1): compute stalls while DMA loads. Total time = compute + DMA per step.
With ping-pong (depth=2): compute and DMA overlap. Total time = max(compute, DMA) per step.

Since DMA typically dominates (the 512-vs-72-cycle ratio), ping-pong doesn't eliminate the DMA cost — but it does ensure every cycle where the DMA *isn't* stalling, the compute is running. It's the difference between 22% and potentially 40–50% utilization.

**Rule: every ObjectFifo in the project should default to depth=2 unless there's a specific reason not to.**

### 4D strided DMA descriptors

AIE DMA engines can perform a 4-dimensional strided transfer in a single descriptor: specify a base address, a block size, and up to 3 stride/wrap pairs. This means you can extract a tiled sub-matrix from a row-major weight matrix in DDR *without* a separate transpose or reshape kernel.

For Parakeet: when streaming a 32×128 weight block from a 1024×1024 matrix, you don't copy the matrix, reshape it, then copy the block. You configure one DMA descriptor that strides across the matrix and delivers the block directly to tile SRAM in the layout the compute kernel expects. This is a free hardware gather operation.

### Cascade stream

Adjacent tiles in the same row are connected by a cascade path — a dedicated link outside the stream switch network. Sending data via cascade consumes zero stream-switch routing budget and has minimal latency. This is the hardware primitive for systolic accumulation: tile A computes a partial sum, cascades it to tile B, tile B adds its partial sum and cascades to tile C, and so on.

For Parakeet's GEMM: distribute matrix rows across a row of tiles. Each tile computes a partial product and cascades the accumulation to its neighbor. The result emerges at the end of the chain. This is a TPU-style systolic array, implemented explicitly in software rather than baked into fixed hardware.

---

## The meta-layer: placing the graph

Given an operator graph (Parakeet's conformer block: LayerNorm → Attention → LayerNorm → Conv → LayerNorm → FFN → residuals), the "meta-layer" is the set of decisions that map it onto the physical tile array:

### 1. Tile assignment

Which tiles run which operators? This is constrained by:
- **SRAM budget**: does the operator's stationary data fit in the tiles' combined L1?
- **Tile count**: how many tiles does the operator need for its tiling factor?
- **Column affinity**: operators that exchange data should share a column (for memory-tile sharing and cascade access).

### 2. Stationarity per operator

For each operator, what's stationary and what streams?

| Parakeet operator | Stationary | Streaming in | Streaming out |
|---|---|---|---|
| Depthwise conv (k=9) | Weights (18 KB) | Audio frames | Conv output frames |
| Dense GEMM (QKV proj) | Weight block (tiled, 8 KB/tile) | Activation rows | Projected rows |
| FFN layer | Weight block (tiled, must reload) | Activation rows | Expanded/contracted rows |
| Softmax | Nothing (stateless) | Score row | Normalized row |
| LayerNorm | Scale + bias (4 KB) | Feature vectors | Normalized vectors |

### 3. FIFO topology

How do FIFOs wire the tiles? Patterns:
- **Linear chain**: tile A → tile B → tile C (pipeline stages)
- **Broadcast**: one producer → N consumers (weight distribution)
- **Distribute**: one tensor split across N tiles (spatial parallelism)
- **Join**: N tiles → one consumer (partial-sum reduction)
- **Cascade chain**: tile A →cascade→ tile B →cascade→ tile C (systolic accumulation, free)

### 4. FIFO depths

Each FIFO's depth determines buffering:
- **depth=1**: no overlap, stall-prone. Only use for tiny transfers.
- **depth=2**: ping-pong. The default. Overlaps one DMA with one compute.
- **depth=3+**: deeper pipelining. Useful when DMA latency is highly variable or when you want to absorb DDR contention spikes.

### 5. DMA descriptor design

For each streaming path, configure the DMA descriptor:
- Source address in DDR (or memory tile)
- Block shape (the chunk transferred per step)
- Strides (how to walk through a larger tensor to extract blocks)
- Destination in tile SRAM (which bank, what offset)

The 4D descriptor eliminates most reshape/transpose operations. Design the descriptor layout *before* the kernel code — the descriptor determines what shape the data arrives in, and the kernel must match.

### 6. The scheduling question

All of the above — tile assignment, stationarity, FIFO topology, depths, DMA descriptors — constitutes the **schedule** in the Halide sense, applied to the AIE grid. It is the full set of decisions about *how* to execute the algorithm, independent of *what* the algorithm computes.

**This schedule is the primary design artifact of the project.** Writing the algorithm (a conv, a matmul, a softmax) is relatively straightforward. Writing the schedule — deciding where each operation lives, what data is stationary, how FIFOs chain, and how DMA descriptors stride — is where the performance lives or dies.

And per the Exo philosophy: schedules should be expressible as **named, composable, verifiable transformations**, not monolithic configuration blobs. "Change the tiling factor from 32 to 64" should be a one-line change to the schedule that the toolchain can verify doesn't break anything, not a six-file refactor.

---

## Static scheduling: the contract

Everything described above is decided at compile time and frozen into the `.xclbin` binary. At runtime, there are no decisions left:

- No cache to miss. Every memory access is a direct SRAM read at a known address.
- No branch predictor to mispredict. The VLIW bundle for every cycle is predetermined.
- No scheduler to make suboptimal choices. Tile assignment and FIFO routing are fixed.
- No DMA that might be delayed by contention *within the array*. (DDR contention from the CPU/iGPU is the one remaining source of timing variation.)

**What this gives us:**
- **Determinism.** The same input produces bit-exact the same output, every time. One golden-output test per operator is sufficient.
- **Predictability.** Cycle counts are constant (modulo DDR contention). We can predict them analytically before running anything.
- **Bounded latency.** For streaming ASR, each audio chunk takes a known, fixed number of cycles. No tail latency, no jitter.
- **Debuggability.** When performance differs from prediction, the cause is findable — it's a DMA stall, a bank conflict, or a VLIW slot left empty by the compiler. Not a cache mystery.

**What this takes:**
- **No runtime adaptation.** If the audio is silence, the tiles still process it. If a matrix is sparse, the kernel still multiplies zeros.
- **No dynamic control flow.** Variable-length sequences must be handled at the system boundary: chunk the audio on the CPU, present fixed-shape tensors to the NPU.
- **Every decision is the programmer's.** No auto-scheduler, no auto-tiler, no cost model in the toolchain. You reason about the mapping analytically, write it down, and the hardware executes exactly what you specified.

This is the right trade for Parakeet. The encoder is 24 identical conformer blocks processing fixed-shape tensors. There is no data-dependent control flow in the encoder. The TDT decoder has variable-length output, but it's small enough to run on the CPU. The static scheduling contract is pure upside for this workload.

---

## From these foundations to Parakeet

Everything above converges on a concrete workflow for each Parakeet operator:

1. **Write the algorithm** (Layer 1). A pure function from input tensors to output tensors. No hardware, no tiles, no FIFOs. Test it against NeMo's CPU reference for correctness.

2. **Choose stationarity** (Layer 2). What fits in 64 KB and gets reused? For depthwise conv: weights (18 KB, reused across all 375 frames). For GEMM: a weight tile (sized to fit, reused across activation rows). For softmax: nothing — it's stateless.

3. **Choose tile count and placement** (Layer 2). How many tiles, which column? Start from the I/O balance point: at what tile count does DMA latency equal compute latency? Use fewer tiles than that. Place operators that exchange data in the same column.

4. **Design the FIFOs and DMA descriptors** (Layer 3). Wire the tiles together. Set depth=2 everywhere. Configure 4D strided descriptors to deliver weight blocks in the layout the kernel expects. Use cascade for systolic accumulation where applicable.

5. **Predict performance analytically** (before running). Compute cycles = total MACs / (tiles × MACs_per_cycle). DMA cycles = total bytes / DMA bandwidth. Expected time = max(compute, DMA) with ping-pong. Write this prediction down.

6. **Measure and compare** (after running). Run the kernel, collect OpStats (cycle count, DMA wait, MAC utilization). Compare against prediction. If they match: ship it. If they diverge: the gap is a bug in either the prediction or the implementation, and it's findable.

This workflow — algorithm → stationarity → tile count → FIFO design → analytical prediction → measurement — is the project's core design loop. Every kernel goes through it. The foundations doc exists so that anyone starting the loop has the vocabulary and mental model to navigate it.

---

## Reference: XDNA2 (NPU4 / Strix Point) concrete numbers

| Parameter | Value | Source |
|---|---|---|
| Compute tiles | 32 (4 rows × 8 columns) | kernel.org |
| Memory tiles | 8 (1 per column, 512 KB each) | kernel.org |
| Tile L1 SRAM | 64 KB (4 × 16 KB banks) | arXiv 2504.03083 |
| Total on-chip SRAM | ~6 MB | computed |
| VLIW slots | ~6 (MAC + add + shuffle + 2×load + store) | arXiv 2504.03083 |
| Vector width | 512 bits | mlir-aie section-4c |
| INT8 MACs/cycle/tile | 64 | mlir-aie section-4c |
| BF16 FMA/cycle/tile | 128 | arXiv 2504.03083 |
| Peak INT8 TOPS (32 tiles) | ~50 | AMD spec |
| Measured MAC utilization (simple case) | 22% | mlir-aie section-4c |
| DDR bandwidth (SoC ceiling) | 89–120 GB/s | LPDDR5X spec |
| DDR bandwidth (NPU est. share) | 30–60 GB/s | estimated |
| Shim DMA channels | 2 per shim tile | mlir-aie quick ref |
| DMA descriptor dimensionality | 4D strided | mlir-aie quick ref |
| Cascade stream | per-row, dedicated, free | Phase C findings |
| Confluence guarantee | yes (hardware SDF) | Phase C findings |
| FP16 native support | unconfirmed | see open questions |

---

## Open questions carried forward

1. **The streaming boundary.** Where does variable-length audio become fixed-shape tensors for the static NPU pipeline? This is the most important system-level design question not answered by any of the foundational literature. It belongs in the architecture doc as a first-class constraint.

2. **FP16 vs BF16.** Parakeet checkpoints are FP16. AIE's confirmed native types are INT8/BF16/FP32. If FP16 requires software emulation, the quantization strategy defaults to BF16. This needs hardware confirmation.

3. **DDR bandwidth under contention.** The NPU's effective DDR share when iGPU is also active is unmeasured. Matters for the "always-on low-power ASR" use case where the iGPU might be simultaneously doing display compositing.

4. **Peano code quality vs proprietary compiler.** Peano (open LLVM) is our only option. If it produces significantly worse VLIW schedules than xchessccc, some operators may need more hand-vectorization. No benchmark exists.
