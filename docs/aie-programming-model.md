# The AI Engine Programming Model

> **Audience:** engineers coming from CUDA, OpenCL, or vector CPU programming who need to understand why AI Engine code looks so unfamiliar. If you have never touched a GPU, some of the comparisons won't land — skip to the "What a tile is" section.

## The one-sentence mental reframe

CUDA is "write a program, launch it on 10,000 threads." AI Engine is "wire up a pipeline of tiny processors and stream data through them." You are not programming a parallel computer — you are **composing a dataflow machine**. The closest analogy isn't a GPU, it's a cross between an FPGA and a DSP array.

A common misconception is "AI Engine has no SIMD." It has **lots of SIMD** — wide 512-bit vector MACs inside each tile. What it doesn't have is **SIMT** (single-instruction-multiple-thread), which is the GPU paradigm where one program drives many parallel threads in lockstep. The distinction between SIMD-inside-a-tile and SIMT-across-threads is the whole thing.

## What a tile actually is

A single AI Engine tile is a real processor. Not a "CUDA core" (which is a lane of a warp), not a "streaming multiprocessor" (which is a cluster of lanes). A tile is a whole CPU. Specifically:

- **A VLIW scalar/vector processor.** Very Long Instruction Word: every cycle the compiler issues a "bundle" that can contain simultaneously a vector MAC, a scalar ALU op, two loads, a store, and a branch — all in one instruction. The processor does not reorder anything at runtime. There is no out-of-order engine, no branch predictor, no cache. The compiler statically schedules everything.
- **A wide SIMD unit.** Each tile has a 512-bit vector MAC. In INT8 mode that is on the order of 64 multiply-accumulates per cycle per tile (AIE-ML, approximate; specifics vary by generation). In bf16 it is roughly half that. So there is absolutely SIMD — it's inside the tile, across lanes of a vector register.
- **32–64 KB of local SRAM** (varies by tile type), directly addressed. Not cached. When you read from it, it's one cycle. When you read from DDR through the DMA, it's many cycles and you scheduled that transfer yourself.
- **A pair of DMA engines** that move blocks between this tile's local memory and either (a) neighbor tiles, (b) the stream interconnect, or (c) external memory via the "shim" tiles at the edge of the array.

Now take around 20–32 of those (the exact count varies by XDNA SKU) and arrange them in a 2D grid with a streaming mesh network between them. That's the AI Engine array.

## The SIMT vs dataflow split (the real difference)

### CUDA model (SIMT)

- You write one kernel. The runtime spawns thousands of threads that execute that same kernel.
- Threads are grouped into warps of 32 that execute in lockstep (same instruction, different data — that's GPU SIMD, but at the warp level, not at the instruction level).
- Memory latency is hidden by swapping warps: when warp A stalls on a load, warp B runs. The scheduler thrashes through warps to keep the ALUs fed.
- Synchronization is implicit (warp lockstep) or coarse (`__syncthreads()`, kernel boundaries).
- Your mental model is "fast parallel for-loop with shared memory."

### AI Engine model (MPMD dataflow)

- You write *different* kernels for *different* tiles. Tile (2,3) might be doing a matmul chunk while tile (2,4) is doing layer norm while tile (2,5) is doing an activation. This is MPMD — multiple programs, multiple data.
- Tiles communicate through **object FIFOs** (streaming queues) over the mesh interconnect, or through neighbor-shared memory. When a FIFO is empty, the consumer stalls. When full, the producer stalls. That is your synchronization.
- There is no runtime scheduler hiding latency. If you want high utilization, you schedule the DMAs yourself so that data arrives at each tile exactly when it is needed. Misalignment shows up as stall bubbles in your pipeline.
- Your mental model is "a physical pipeline of processing stations where I am the choreographer."

The second model is much closer to how you would program an FPGA with HLS, or how you would wire up a systolic array, or how synchronous dataflow languages like Lustre and Simulink work. It is not "parallel C."

## Why such a tiny SRAM?

The SRAM is small per tile, but the total across the array is a few MB, and more importantly:

- **It is meant to be a streaming working set, not a cache.** The idea is not "hold your data here and reuse it" — it is "hold the chunk you are currently crunching while DMA is prefetching the next chunk and writing out the previous chunk." A tile's 32 KB of local memory is typically double-buffered so you can compute on buffer A while DMA fills buffer B. That is the whole game.
- **Caches would destroy the determinism.** The AI Engine's power advantage comes partly from having no cache coherency, no branch prediction, and no speculative execution. Every cycle is accounted for at compile time. If you stuck a cache in there, you would get variable-latency accesses and the compiler could no longer statically schedule the VLIW bundles — which means lower peak throughput and more power spent guessing.
- **The memory hierarchy is spatial, not vertical.** Instead of L1 → L2 → L3 → DRAM, you have: my tile's SRAM → a neighbor's SRAM (also 1-cycle access if you are in the same 4-tile cluster) → memory tiles (bigger pool, a few hundred KB to low MB, shared across a row, acting like a hand-managed L2) → DDR via shim tiles. You get "more memory" by sending your data to a different tile, not by falling through cache levels.

## Why so power efficient?

Roughly: because an AI Engine tile is mostly compute and memory. There is no:

- branch predictor (compiler schedules statically)
- out-of-order dispatcher (VLIW does explicit parallel issue)
- cache hierarchy (no tag arrays, no coherency protocol, no replacement policy state)
- warp scheduler (no context switching)
- register file for thousands of in-flight threads (just on the order of 32 vector registers for the one tile program)
- speculative execution
- instruction-level dynamic scheduling

A GPU spends a large fraction of its die area and power on the machinery that hides latency from programmers. AI Engine does not have that machinery. The programmer — or, more realistically, the compiler plus a human expert — does the scheduling work at build time, and the hardware just executes. For workloads where the dataflow is static and predictable (convolutions, GEMMs, fixed-shape transformer layers) this trade is a huge win. For workloads where you cannot predict the access pattern (graph algorithms, sparse ops with data-dependent indices, arbitrary control flow) the trade is terrible, which is why NPUs struggle with anything that is not a well-behaved tensor program.

## What writing an AI Engine program feels like

Through `mlir-aie` / IRON (the open Python-frontend toolchain) you end up writing something like:

1. **Place kernel `matmul_tile`** on tiles (2,1), (2,2), (2,3), (2,4), each handling a quarter of the K dimension.
2. **Create object FIFOs** to stream A-tiles from the left edge (shim) through each matmul tile.
3. **Stream B-tiles vertically** so they meet A-tiles at the right position in each cycle.
4. After (2,4), **pipe results into tile (3,4)** which runs `softmax_tile`.
5. **Tile (3,5) runs `requantize`** and DMAs results back out through the shim.
6. Then you write the actual per-tile kernels in a C-ish dialect that compiles to VLIW bundles.

The whole thing has two layers: a **spatial / structural** layer (where kernels live, how data flows, what the pipeline looks like) and a **per-tile** layer (the actual compute code that runs on one processor). The spatial layer is the one CUDA does not have at all. In CUDA, kernel placement is the runtime's problem. In AI Engine, it is yours, and it is most of the work.

## Why ML workloads map well (when they do)

Matmul is secretly a dataflow problem. If you unroll it, it's "stream A down, stream B across, accumulate partial sums at the intersections, pipe results out the bottom." A systolic array. The AI Engine is literally a programmable systolic array — you can wire up that dataflow pattern on the tile grid and get near-peak efficiency because nothing is wasted.

Convolutions are even better: the natural "slide a window across an image and accumulate" pattern is pipeline-perfect. Image rows stream in one side, filter windows live resident in tile memory, output pixels stream out the other side. This is why classical CNN inference on an NPU is comically efficient compared to the same workload on a GPU.

Attention is harder. The softmax row-reduction and the QK^T outer product do not pipeline as cleanly — you need to gather, reduce, exponentiate, normalize, redistribute. Still doable, but you are fighting the architecture a little, and the fused-attention kernels in proprietary runtimes are where the hand-tuning lives.

**Autoregressive LLM decode is the worst case.** Batch-1 GEMV means each tile is processing a sliver of a tiny matrix — the pipeline never fills up. You end up with most of the tile grid idle waiting for DMA because the working set per step is small and the arithmetic intensity is low. Decode is bandwidth-bound, not compute-bound, and all that SIMD muscle sits unused. This is also why AMD's reference stack punts decode to the iGPU — the GPU's hardware latency hiding handles tiny sequential workloads gracefully while the AI Engine's statically scheduled pipeline just cannot make use of them.

Parakeet's FastConformer, on the other hand, is almost entirely fixed-shape convolutions streaming over a fixed-length audio window. That's the maximum-happy-AIE case: dataflow matches the hardware almost literally, no autoregression, no KV cache, no irregular control flow. **This is the reason we picked Parakeet.** An LLM decode never gets there, no matter how good your kernels are. Parakeet arguably starts there.

## Summary table

| Feature | CUDA / GPU | AI Engine |
|---|---|---|
| Parallelism model | SIMT — thousands of threads in lockstep warps | MPMD dataflow — distinct per-tile programs connected by streams |
| SIMD | Yes, across warp lanes | Yes, inside each tile's vector MAC (512-bit) |
| Latency hiding | Warp scheduler, OoO, cache | None — compiler schedules statically |
| Memory | Hierarchical, cached, implicit | Tile-local SRAM, explicit DMA, no cache |
| Instruction issue | Dynamic, per-thread | VLIW bundle, per-cycle, static |
| Synchronization | `__syncthreads`, implicit warp | FIFO back-pressure, explicit locks |
| Sweet spot | Anything parallel | Pipelined fixed-shape tensor ops |
| Worst case | Tight serial chains | Tiny-batch autoregressive decode |
| Programming languages | CUDA C++, PTX, OpenCL, etc. | `mlir-aie` / IRON Python, raw MLIR |
| Abstraction level today | Very mature — PyTorch compiles to it | Young — roughly "C compiler" stage, no auto-scheduler |

## Further reading

- [mlir-aie](https://github.com/Xilinx/mlir-aie) — the open-source toolchain, including tutorials under `programming_examples/`
- [The AMD Versal AI Engine architecture paper](https://docs.amd.com/r/en-US/am009-versal-ai-engine) — primary AMD documentation
- [Bare-metal AIE programming (arXiv 2504.03083)](https://arxiv.org/abs/2504.03083) — academic treatment of the tile programming model for gen1 hardware
- The H1 and H7 findings in `docs/research/` — specifically the "why LLM decode collapses" analysis, which is also implicitly the "why Parakeet doesn't collapse" analysis

## A final note on the state of the ecosystem

If this all feels like it's one level too low, you're right. The AI Engine compiler ecosystem is at roughly the "C compiler" stage: one step above assembly, with a few conveniences (IRON is the C-like layer), but still fundamentally asking the programmer to think about physical placement and DMA choreography. There is no equivalent of C++ (a language that abstracts placement without giving it up) and there is definitely no equivalent of PyTorch-compile → good AIE code.

The right abstractions for this hardware do not yet exist. That's a frustration and also an opportunity. The approach this project takes is: **write one specific model well, by hand, with good instrumentation, and notice what abstractions you end up wanting.** That is how good abstractions have historically been found — bottom-up from concrete use cases. C was found from writing operating systems. LLVM was found from writing compilers. PyTorch was found from writing models. We are not special, and the same method should work here.
