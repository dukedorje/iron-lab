# Where AIE Sits: The GPU–FPGA Spectrum

> **Question:** How does AIE programming relate to GPU programming and FPGA engineering, and why does AIE require a discipline that GPUs don't?
>
> **Position:** AIE occupies a specific point on the spectrum between GPUs and FPGAs: it delivers FPGA-like determinism and power efficiency with software-like development velocity. But it only works if the programmer brings the FPGA engineer's discipline of thinking about data movement explicitly — a discipline that GPU programming actively trains you out of.
>
> **When this would change:** If AMD adds caching, auto-scheduling, or dynamic dispatch to the AIE hardware or toolchain in a future generation, the programming model shifts toward the GPU end of the spectrum and parts of this analysis no longer apply.

---

## The spectrum

The fundamental axis isn't "GPU vs FPGA vs AIE." It's **what the hardware hides from you vs what the programmer controls explicitly.**

```
        GPU                      AIE                      FPGA
  ─────────────────────────────────────────────────────────────────
  Cache hierarchy              Scratchpads (explicit)    Registers (explicit)
  Warp scheduler               Nothing hides stalls      Nothing hides stalls
  Dynamic SM dispatch          Static tile placement     Static logic placement
  SIMT (parallel for-loop)     Dataflow (wired graph)    Dataflow (wired circuit)
  Millisecond compile          Second compile            Hour compile
  Profile → optimize           Predict → measure         Timing closure analysis
  Software engineering         Software, HW thinking     Hardware design
  Flexible, unpredictable      Constrained, predictable  Arbitrary, deterministic
```

Every step from left to right removes a hardware mechanism that was hiding complexity from the programmer. Every mechanism removed saves silicon area and power — and transfers that complexity to the programmer's plate.

---

## Why GPU programming doesn't need the three-layer discipline

The `foundations.md` doc established three layers: algorithm, tile schedule, data routing. GPU programmers work with layers 1 and 2 (what to compute, how to parallelize it). Layer 3 — the physical routing of bytes through the memory hierarchy — effectively doesn't exist in GPU programming. Three hardware mechanisms eliminate it:

### 1. Caches eliminate the routing problem

When a CUDA kernel reads `global_memory[idx]`, the programmer has no idea — and doesn't need to know — whether that byte is currently in an L1 cache line, an L2 cache line, or must be fetched from HBM. The hardware decides, transparently. Data "migrates" through the cache hierarchy based on access patterns, managed by hardware tag arrays and replacement policies.

On AIE, there is no cache. When a tile reads from its 64 KB SRAM, the byte must be there — and the programmer put it there, via an explicit DMA transfer configured in an ObjectFifo. If the byte isn't there, the tile doesn't stall on a cache miss and wait for the hierarchy to fill it. The tile stalls on an empty FIFO, and the program is wrong.

**What this means in practice:** GPU programmers never write DMA descriptors. They never specify FIFO depths. They never decide which bytes live on which physical memory bank. All of that is layer 3, and caches make it invisible. The cost is non-determinism — cache misses are data-dependent and unpredictable — but for most workloads, "roughly fast enough with unpredictable variance" is an acceptable trade.

### 2. The warp scheduler hides utilization gaps

A GPU streaming multiprocessor (SM) maintains dozens of warps (groups of 32 threads) in flight simultaneously. When warp A stalls on a memory load, the hardware instantly context-switches to warp B, which is ready to execute. The ALUs never go idle as long as there's at least one warp ready to run.

This is the hardware solution to the problem that foundations.md describes as "DMA is the game." The GPU doesn't try to predict when data will arrive and schedule compute around it. Instead, it maintains a massive pool of independent work and switches between items in the pool fast enough that memory latency is hidden statistically.

On AIE, there is no warp scheduler. Each tile runs one program. If the input FIFO is empty, the tile stalls. Period. The only way to hide latency is **ping-pong buffering** — which the programmer sets up explicitly by declaring `depth=2` on the ObjectFifo. The "pool of independent work" that the GPU manages in hardware, the AIE programmer manages by hand through pipeline overlap.

**What this means in practice:** GPU programmers think about "occupancy" (how many warps are active) as a performance dial. AIE programmers think about "FIFO depth" and "DMA overlap" instead. Same underlying problem (hide memory latency), completely different mechanism (hardware context-switching vs explicit double-buffering).

### 3. Dynamic dispatch eliminates placement decisions

When a CUDA kernel launches, the runtime assigns thread blocks to SMs dynamically. The programmer doesn't choose which SM runs which block. SMs don't communicate with each other during execution — each block is independent, and the hardware distributes them across whatever SMs are available.

On AIE, the programmer explicitly assigns kernels to tiles: `tile(column=3, row=2)`. Adjacent tiles are wired together with FIFOs. The programmer decides not just *what* each tile computes but *where* it sits in the physical array and *how* it connects to its neighbors. Tile placement IS the memory hierarchy (your neighbor's SRAM is your L2), and FIFO wiring IS the communication pattern.

**What this means in practice:** GPU programmers never draw a physical layout diagram. They never think about "which SM is adjacent to which other SM" because SMs don't talk to each other within a kernel launch. The "meta-layer" from foundations.md — tile assignment, FIFO topology, cascade routing — has no GPU analog because the GPU's dynamic dispatch model eliminates the need for it.

### The GPU trade: flexibility for predictability

All three mechanisms — caches, warp scheduling, dynamic dispatch — are the same trade in different guises: **spend hardware complexity to hide data movement from the programmer, at the cost of making performance unpredictable.**

You cannot analytically predict a CUDA kernel's cycle count. The cache will miss differently depending on co-running kernels, the scheduler will interleave warps differently depending on memory system pressure, and the dispatcher will assign blocks to SMs differently depending on what else the GPU is doing. The only way to know performance is to measure it. And the next measurement might differ.

AIE makes the opposite trade: spend no hardware on hiding complexity, give the programmer complete control, and get **deterministic, predictable, analytically modelable performance** in return. The cost is that the programmer must handle layers 1, 2, AND 3 — which is strictly more work than GPU programming for the same algorithm.

This is why the three-layer discipline matters. On a GPU, layer 3 is free (the hardware handles it) and the cost of ignoring it is hidden in cache miss variance. On AIE, layer 3 is the performance-critical concern, and ignoring it means the tiles sit idle.

---

## The FPGA heritage

AIE's programming model didn't emerge from nothing. It descends directly from FPGA high-level synthesis (HLS), and understanding the lineage explains both AIE's strengths and its sharp edges.

### The direct line

- **2018**: Xilinx introduces the Versal ACAP — a chip with traditional FPGA fabric (LUTs, flip-flops) alongside an AI Engine array (VLIW vector processors in a 2D mesh). The AI Engine is positioned as "accelerator fabric for ML" — deterministic like an FPGA, but programmable in C++ rather than Verilog.
- **2022**: AMD acquires Xilinx. The AI Engine IP gets productized into consumer laptop APUs as XDNA (Phoenix Point, Ryzen 7040 series).
- **2024–2026**: XDNA2 (Strix Point, Strix Halo, Krackan) doubles the tile count and adds multi-valued semaphores. `mlir-aie` / IRON becomes the open programming toolchain.

The AI Engine was designed by FPGA people, for a chip that also contains FPGA fabric. The programming model inherits FPGA DNA.

### What carries over from FPGA engineering

**Explicit placement and routing.** In FPGA design, the engineer (or the P&R tool) decides exactly which logic block implements which function and which routing channels carry which signals. In AIE, the programmer decides which tile runs which kernel and which ObjectFIFOs carry which tensors. The mental model is identical: you're placing compute on a physical grid and routing data between placement sites.

**Cycle-level determinism.** FPGA timing analysis guarantees that a design meets its clock constraint — every path through the circuit has a bounded delay. AIE static scheduling provides the same guarantee: every VLIW bundle executes in a known number of cycles, every DMA transfer takes a known number of cycles, and the total is predictable. Both are "deterministic by construction" rather than "fast on average."

**Double-buffering / ping-pong.** This is a standard HLS pattern. You see it in every Vivado HLS tutorial: "use a BRAM to double-buffer between the producer and consumer dataflow stages." AIE's `ObjectFifo(depth=2)` is literally this idiom, expressed in Python instead of HLS pragmas.

**Dataflow as the native paradigm.** Vivado HLS has a `#pragma HLS dataflow` that tells the compiler to overlap pipeline stages. The programmer structures the code as producer → consumer → consumer, and the pragma converts it into a concurrent pipeline with FIFOs between stages. IRON's `Worker` + `ObjectFifo` model is the same thing, just with more explicit control over FIFO depths and tile placement.

**The "pragma" mindset.** HLS programmers annotate their C code with pragmas: `#pragma HLS PIPELINE`, `#pragma HLS ARRAY_PARTITION`, `#pragma HLS UNROLL`. Each pragma is a scheduling directive that changes performance without changing correctness. This is exactly the Halide algorithm/schedule separation, expressed in a different vocabulary. AIE programming extends the pragma mindset: instead of annotating one function, you're annotating a graph of functions placed on a grid.

### What doesn't carry over

**Bit-level reconfigurability.** An FPGA can implement *any* digital circuit — arbitrary logic, custom data widths, bespoke interconnect. An AIE tile is a *fixed-function* VLIW processor with a *fixed* vector width (512 bits) and *fixed* instruction set. You can't implement a 17-bit multiplier or a custom reduction tree topology. You program the tile in C++; the VLIW compiler handles instruction selection. This is a massive simplification compared to FPGA — and a massive reduction in flexibility.

**Compilation time.** FPGA synthesis + place-and-route takes minutes to hours for a non-trivial design. AIE compilation (IRON → MLIR-AIE → Peano/LLVM → per-tile ELF → xclbin) takes seconds to low minutes. This is because the "routing" in AIE is a stream-switch configuration, not a full circuit-routing problem. You can iterate on AIE kernels in a tight compile-test loop that would be impossible with FPGAs.

**Hardware design vs software engineering.** FPGA programming in Verilog/VHDL is hardware design: you think in clock edges, state machines, and wire timing. AIE programming in C++ is software engineering with hardware-aware constraints: you think in loop nests, vector intrinsics, and DMA buffer management. The abstraction level is meaningfully higher. Someone who writes CUDA can learn AIE programming in weeks; learning Verilog is a different career.

**Interconnect flexibility.** FPGA routing is arbitrary — any logic block can connect to any other via the routing fabric, at the cost of routing delay. AIE has a *fixed* 2D mesh with a *circuit-switched* stream network. You can't create arbitrary topologies; you work within the column structure, cascade chains, and stream-switch routes that the hardware provides.

---

## Where AIE sits — and why it matters for this project

AIE is the point on the spectrum where you get:

- **FPGA-like** determinism, power efficiency, and explicit data movement control
- **Software-like** development velocity, C++ programming model, and seconds-scale compilation
- **GPU-unlike** predictability, bounded latency, and analytical performance modeling

But only if you bring the discipline to match:

- From **FPGA engineering**: the habit of thinking about data routing explicitly, double-buffering everything, and predicting performance before measuring it
- From **software engineering**: the separation of concerns (algorithm / schedule / routing), composable abstractions, and test-driven development
- NOT from **GPU programming**: the expectation that the hardware will hide data movement from you, that profiling is the path to performance, or that "just launch more threads" is a valid optimization strategy

The risk for this project is that most people who will work on `parakeet-aie` — including us — come from a GPU/Python/ML background where layer 3 doesn't exist. The foundations doc and this comparison exist to make the adjustment explicit: **on AIE, you are the cache, you are the scheduler, and you are the router.** If you design a kernel without deciding how every byte reaches the tile that needs it, the kernel will be correct and catastrophically slow.

The opportunity is that once you internalize the discipline, AIE rewards it more directly than either GPUs or FPGAs. GPUs hide your good data-movement decisions behind cache noise; FPGAs bury them in hours of synthesis. AIE reflects them back immediately: you can predict 400 cycles, measure 420 cycles, and know that the 20-cycle gap is a specific DMA setup overhead you can go find. That feedback loop — predict, measure, explain the gap — is faster and more informative than anything available on the other two platforms, and it's what makes the three-layer discipline worth the effort.

---

## Further reading

- [`foundations.md`](./foundations.md) — the three-layer model (algorithm / tile schedule / data routing) and the full AIE mental framework
- [`../aie-programming-model.md`](../aie-programming-model.md) — VLIW + dataflow + SIMD mechanics at the tile level
- [`../research/phase-c-aie-reality/findings.md`](../research/phase-c-aie-reality/findings.md) — raw hardware numbers and gap analysis
- [`../research/phase-e-tooling/findings.md`](../research/phase-e-tooling/findings.md) — tooling evaluation including FPGA-heritage tools (Vivado HLS comparison)
- [`interaction-combinators-and-dataflow.md`](./interaction-combinators-and-dataflow.md) — another "why not X" analysis, for interaction nets / HVM2
