# Phase C: AMD AI Engine Hardware Reality Check
## What XDNA2 Actually Provides vs. What Dataflow Theory Assumes

**Investigation date**: 2026-04-11
**Sources consulted**: 7 (arXiv 2504.03083 HTML, kernel.org amdnpu docs, mlir-aie programming guide sections 1/2/4c, mlir-aie GitHub README, AMD IRON MICRO-2024 tutorial ref, emergentmind/Wikipedia XDNA summaries)

---

## Summary

This document maps general dataflow compilation theory to what AMD XDNA2 AI Engine hardware actually provides for LLM/ASR inference workloads. The headline finding: AIE is an **extremely capable but unforgiving** spatial dataflow substrate. It delivers on the core dataflow promise — statically scheduled, deterministic, scratchpad-only compute tiles connected by explicit DMA channels — but strips away almost every compiler-facing convenience that modern ML compilation frameworks assume. Auto-scheduling, cost modeling, polyhedral transforms, and Halide-style schedule languages are all either absent or nascent. What you get instead is raw, predictable, high-throughput silicon with a close-to-metal programming model that rewards experts and punishes anyone expecting PyTorch-level automation.

---

## Section 1: Tile Count and Topology for XDNA2

### Numbers (with attribution)

| SKU | NPU gen | Compute tile topology | Total compute tiles | Memory tiles | L2 total |
|---|---|---|---|---|---|
| Phoenix / Hawk Point (XDNA1) | NPU1 | 4 rows × 5 cols = **20** compute tiles | 20 | 5 (one per column) | 2,560 KB |
| **Strix Point (Ryzen AI 300)** | NPU4 (XDNA2) | 4 rows × 8 cols = **32** compute tiles | 32 | 8 (one per column) | 4,096 KB |
| **Strix Halo (Ryzen AI Max)** | NPU5 (XDNA2) | Not independently confirmed; likely same 4×8 as NPU4 | ~32 | ~8 | ~4,096 KB |
| **Krackan Point** | NPU6 (XDNA2) | Shares NPU4 firmware blobs; same topology assumed | ~32 | ~8 | ~4,096 KB |

**Sources**: Kernel.org amdnpu docs state "4x8 topology, i.e., 4 rows of compute tiles arranged into 8 columns" for Strix Point and "total of 4096 KB of L2 memory" [1]. The arXiv bare-metal paper (2504.03083) focuses on a 4×4 compute partition of a Phoenix 4×5 array, giving the 4×5 figure for XDNA1 [2]. Strix Halo and Krackan tile counts are inferred from firmware blob sharing (synthesis.md [3]) — not independently confirmed from a primary hardware spec.

### Column structure (per column)

Each column from bottom to top:
- **Row 0**: Shim tile — PCIe/DDR interface; no local compute; hosts the DMA engines that talk to external memory
- **Row 1**: Memory tile — 512 KB L2 SRAM scratchpad; acts as staging buffer between DDR and compute tiles
- **Rows 2–5**: Compute tiles — VLIW+SIMD processors with local 64 KB L1 SRAM each

The shim tile is the NPU's only "port to the outside world." All host→NPU and NPU→DDR traffic flows through shim DMA engines. Compute tiles cannot address DDR directly.

### NoC topology

Tiles in a column are connected by a **cascade stream** — a dedicated unidirectional chain running row-by-row through same-column tiles, enabling neighbor-to-neighbor partial-sum accumulation without consuming stream switch bandwidth. Adjacent tiles in a column can also read each other's L1 SRAM directly (north/south neighbor access within a column). Cross-column communication uses the **stream switch network**: a circuit-switched fabric with statically configured routes. The NoC is not a full crossbar — routes must be declared at compile time, and concurrent stream count per switch is bounded.

AMD describes it as a "switched interconnect network" [2]. One secondary source (emergentmind/Ingonyama) calls it a "512-bit ring network" but this phrase is not confirmed in first-party docs and may describe the cascade stream width rather than the full interconnect topology.

---

## Section 2: Per-Tile Compute Capability

### VLIW architecture

Per the arXiv bare-metal paper [2], each AI Engine core is a **VLIW processor** with multiple parallel issue slots:
- One slot: matrix multiply / vector MAC
- One slot: vector addition
- One slot: vector shuffle / shift (permutation)
- Two slots: load from local SRAM
- One slot: store to local SRAM

This is a ~6-slot VLIW. The compiler (Peano/LLVM or xchessccc) must statically schedule all slots. The paper states: "instructions have fixed latencies. The hardware has minimal stalling infrastructure, and the compiler must schedule instructions to avoid hazards." [2]

### Vector unit

From mlir-aie section-4c [4]:
- **Vector register width**: 512 bits
- **Two parallel 256-bit load units** per cycle
- **9× 512-bit accumulator registers**

Supported datatypes and lane counts per 512-bit vector register:

| Datatype | Lanes per register |
|---|---|
| int4_t | 128 |
| int8_t | 64 |
| int16_t | 32 |
| int32_t | 16 |
| bfloat16 | 32 (implied from MAC throughput) |
| float32 | 16 (accumulator/output type) |

**Note on FP16**: FP16 does not appear in the section-4c datatype table [4]. The documented types are INT4/INT8/INT16/INT32 and BF16/FP32. Whether FP16 is hardware-supported and omitted from that table, or genuinely absent, requires confirmation from the AIE2 API docs (not fetched here — see Open Questions).

### MAC throughput

Per section-4c [4]:
- **64 MACs/cycle** for INT16×INT16 (matrix mode)
- **32 MACs/cycle** for INT16×INT16 (element-wise, accumulator lane constraint)
- **128 FMA ops/cycle** for BF16→FP32 per core [2]

### Peak TOPS per tile and system

The arXiv paper gives "256 GFLOP/s per core (bfloat16)" and "4 TFLOP/s total for a 4×4 compute partition" [2]. Scaling to 32 tiles (NPU4):

- 32 tiles × 256 GFLOP/s = **~8 TFLOP/s theoretical BF16**
- AMD claims "50 TOPS" for NPU4 — this is INT8, where throughput is ~2× BF16: `32 × 512 bits / 8-bit × ~1.3 GHz ≈ 50 TOPS` INT8

These are theoretical peaks at 100% utilization. The section-4c example achieved **22% MAC utilization** on a simple scalar multiply, bottlenecked by DMA bandwidth [4].

---

## Section 3: Per-Tile Memory

### Compute tile L1 SRAM

- **64 KB per compute tile**, banked into **four 16 KB banks** for parallel access [2]
- Compute cores access **only their own local L1 SRAM** for operands — no cache, no virtual memory, no hardware prefetch
- Adjacent tiles in a column can access each other's SRAM directly (north/south neighbor) but this is limited-width, not a crossbar
- No cache coherence protocol — all data movement is programmer-controlled

For Parakeet ASR: encoder attention weight matrices easily exceed 64 KB. Every layer requires multiple DMA rounds to stream weights through tile memory (weight streaming is mandatory).

### Memory tile L2 SRAM

- **512 KB per memory tile** [2]
- One memory tile per column, shared by the 4 compute tiles in that column
- Acts as a staging buffer: DDR → shim DMA → memory tile → compute tile L1
- Memory tiles have their own DMA engines for internal-array movement

### Total on-chip SRAM (NPU4 / Strix Point)

- Compute L1: 32 tiles × 64 KB = **2,048 KB**
- Memory L2: 8 tiles × 512 KB = **4,096 KB**
- **Total: ~6 MB on-chip SRAM**

The kernel.org figure "4096 KB L2" [1] covers memory tiles only. The synthesis.md background cited "4 MB (possibly 12 MB)" [3]; the 12 MB figure is not confirmed by any primary source here. Use **6 MB** as the working bound.

---

## Section 4: Data Movement — DMAs, Object FIFOs, Shim, DDR Bandwidth

### DMA architecture

From the arXiv paper [2]: "each core includes DMAs for copy data to and from the interconnect and local core memories, and acquire and release hardware semaphore locks."

From the mlir-aie quick reference [5]:
- **2 DMA channels** at the shim tile for host synchronization (channel 0 or 1)
- DMA transfers are **4B-aligned** minimum granularity
- DMA descriptors support **4-dimensional strided transfers** — a single descriptor can extract a tiled sub-matrix from a larger DDR buffer with arbitrary row/column strides, without a separate reshape kernel

The per-compute-tile and per-memory-tile DMA channel counts are not explicitly stated in any source consulted (see Open Questions).

### Object FIFO semantics

Object FIFOs are the primary IRON data movement abstraction [6]:

1. Declaring a FIFO between two tiles **automatically configures** DMA channels, stream switch routes, and lock sequences
2. `depth >= 2` enables hardware **ping-pong DMA** (compute runs on buffer A while DMA fills buffer B)
3. Supported patterns: broadcast (1 producer → N consumers), distribute (split tensor across tiles), join (merge partial results), reuse (same buffer read N times)
4. Producer/consumer access model:
   ```python
   fifo = ObjectFifo(producer_tile, consumer_tile, depth=2, dtype=np.int16)
   # Producer:
   buf = fifo.prod().acquire(1)[0]
   fifo.prod().release(1)
   # Consumer:
   buf = fifo.cons().acquire(1)[0]
   fifo.cons().release(1)
   ```
5. XDNA2 uses **semaphore-based locks** (multi-valued) rather than the binary locks of XDNA1, enabling finer pipeline staggering [6]

### Shim tile role

The shim tile is the **only** path between the NPU array and host DDR. It hosts DMA engines that accept buffer descriptors from the runtime and route data to/from the memory tiles. Compute tiles cannot reach DDR without shim mediation.

### DDR bandwidth as seen from a tile

The SoC-level LPDDR5X ceiling is approximately **89–120 GB/s** (LPDDR5X ~7,500 MT/s × 4 channels × 8B), shared with CPU and iGPU. No primary source states the NPU's dedicated share. The section-4c DMA bottleneck example implies the NPU's practical DDR bandwidth is narrow relative to compute capacity — the 512-cycle DMA vs. 72-cycle compute ratio [4] suggests a practical effective bandwidth of well under the theoretical ceiling for a single-tile workload. A realistic working estimate for sustained NPU-accessible bandwidth under mixed load is **30–60 GB/s** — not a confirmed number, but consistent with the observed utilization ratios.

---

## Section 5: Programming Model as Exposed by IRON

### What you actually write

**1. Tile declaration (high-level unplaced form)**
```python
worker = Worker(core_fn=my_kernel, fn_args=[fifo_in, fifo_out],
                placement=AnyComputeTile, while_true=True)
```
Or explicitly placed:
```python
ComputeTile = tile(column=2, row=2)
```
Tile coordinates may be remapped at runtime by the scheduler — "the actual tile coordinates run on the device may deviate from the ones declared here" [5].

**2. Data movement wiring**
```python
fifo_in  = ObjectFifo(shim_tile, compute_tile, depth=2, dtype=np.int16)
fifo_out = ObjectFifo(compute_tile, shim_tile, depth=2, dtype=np.int16)
```
One declaration configures DMA channels, stream switch routes, and lock sequences automatically.

**3. Kernel in C++ (compiled separately)**
```cpp
#include <aie_api/aie.hpp>
void my_kernel(int16_t* in, int16_t* out, int n) {
    aie::vector<int16_t, 32> v = aie::load_v<32>(in);
    auto acc = aie::mul(v, scale_factor);
    aie::store_v(out, acc.template to_vector<int16_t>(0));
}
```
Compiled by **Peano (open-source LLVM)** or **xchessccc (AMD proprietary)**. For XDNA2/AIE-ML, Peano is sufficient — xchessccc/Vitis installation can be skipped [7].

**4. Runtime sequence (host control)**
```python
rt = Runtime()
with rt.sequence(input_type, output_type) as (inp, out):
    rt.start(worker)
    rt.fill(inp, input_buffer)
    rt.drain(out, output_buffer, wait=True)
```

**5. Compilation pipeline**
```
Python IRON script → MLIR-AIE dialect IR → aie-opt lowering passes →
LLVM AIE backend (Peano) → per-tile ELF binaries + DMA config →
xclbin container → loaded via XRT → /dev/accel/accel0
```

The output is a **static binary** (`final.xclbin`). The dataflow graph, DMA routes, and tile placement are frozen at compile time. The `@iron.jit()` decorator adds cached recompilation on design changes [6], but inference itself uses the static binary with no JIT overhead.

---

## Section 6: Gap Analysis

### 6.1 Halide-style schedule language (tile, fuse, unroll, split, parallelize)

**Status: Workaround required.**

No Halide scheduler exists. The programmer manually tiles by sizing Object FIFO buffers and kernel loop bounds to match 64 KB L1. `unroll` and `vectorize` are done via `AIE_PREPARE_FOR_PIPELINING` pragma and explicit `aie::vector<T,N>` declarations. `parallelize` maps to distributing work across tiles with explicit per-tile FIFO wiring — no automatic parallelization. The high-level `Worker` abstraction hides some boilerplate but does not provide a declarative schedule language.

### 6.2 Polyhedral / affine loop transformations

**Status: Partially provided at IR level; not exposed to the user.**

MLIR-AIE uses MLIR's affine dialect internally. The `aie-opt` passes can apply affine transformations to loop nests before VLIW scheduling. However, polyhedral analysis operates on the IR generated from your C++ kernel — it does not automatically tile or fuse across kernel boundaries. There is no polyhedral auto-scheduler in the open-source `mlir-aie` flow. Affine passes help with loop cleanup; the tiling decision itself is the programmer's responsibility.

### 6.3 Auto-scheduling / auto-placement

**Status: Absent in open toolchain; partial in proprietary path (Linux-unavailable).**

IRON has no auto-scheduler. The programmer explicitly decides: which tile gets which kernel, how many tiles to use, how deep to make FIFOs, which column/row to place each worker. The runtime scheduler may remap tile coordinates for concurrent contexts [1] but does not choose kernel placement.

AMD's VitisAI (ONNX-based graph compiler) has some automation but is not available on Linux as of April 2026 [3].

### 6.4 Cost modeling / analytical performance prediction

**Status: Absent from open toolchain; estimable by hand.**

No built-in cost model. The section-4c guide demonstrates manual estimation: count vector operations × lane width, divide by clock, compare against DMA transfer time. The 22% MAC utilization example [4] shows that compute-bound estimates are systematically wrong — real throughput is DMA-dominated. No roofline tool, no performance simulator, no auto-tuner is in the public `mlir-aie` repo.

### 6.5 Static dataflow analysis

**Status: Provided implicitly; not exposed as a query interface.**

Because all data movement is explicitly declared (Object FIFOs, DMA assignments, stream switch routes), the full dataflow graph is statically known at compile time. The `aie-opt` pipeline validates DMA channel consistency and FIFO producer/consumer wiring. However, there is no query API for "is this graph deadlock-free?" or "what is the steady-state production rate?" — those questions must be answered by programmer analysis. Static dataflow analysis as a compiler service (à la StreamIt's rate-monotonic scheduling) is not provided.

### 6.6 Confluence / determinism guarantees

**Status: Provided by construction — a hardware guarantee.**

AIE is a **synchronous dataflow** substrate. With correct FIFO depths and no deadlock, execution is deterministic and reproducible. The VLIW schedule is fixed; there is no speculative execution, no cache variability, no DMA ordering non-determinism within a compiled design. Lock-based synchronization (hardware semaphores) ensures deterministic producer-consumer ordering.

This is the **strongest theoretical guarantee AIE delivers** — matching what synchronous dataflow theory promises, and exceeding what GPU/CPU runtimes can offer. For real-time streaming ASR (Parakeet TDT frame-by-frame), bounded deterministic latency is directly valuable.

---

## Section 7: Gifts — What AIE Provides Beyond Dataflow Theory's Requirements

**Gift 1: Hardware-enforced double buffering via FIFO depth**
Object FIFOs with `depth >= 2` automatically implement ping-pong DMA at the hardware level — DMA fills buffer B while compute runs on buffer A. General dataflow theory requires only that a FIFO exists; AIE makes this pipelining free once the depth parameter is set.

**Gift 2: 4D strided DMA descriptors**
A single DMA descriptor can extract a tiled sub-matrix from a larger DDR buffer with arbitrary row/column strides, eliminating the need for a separate reshape/transpose kernel. For Parakeet's attention weight tiling (extracting Q/K/V sub-blocks from a full projection matrix), this is directly useful.

**Gift 3: Cascade stream for free neighbor communication**
The cascade stream provides dedicated per-row neighbor communication outside the stream switch. Adjacent same-row tiles can exchange partial sums via cascade without consuming DMA channel budget — enabling systolic-array-style matrix accumulation across a row of tiles at no routing cost.

**Gift 4: Semaphore-based fine-grained synchronization (XDNA2)**
XDNA2's multi-valued semaphores allow producers to signal after N elements rather than a full buffer, enabling finer pipeline staggering than XDNA1's binary locks [6].

**Gift 5: Deterministic, cache-free, fixed-latency memory access**
No caches means every memory access has fixed, predictable latency. For frame-by-frame streaming ASR, processing time is bounded and reproducible — a property that GPU inference cannot provide without heroic software engineering.

**Gift 6: Static compilation = zero runtime overhead on the critical path**
The xclbin is loaded once. Inference dispatch is lightweight command-queue writes. No JIT compilation, no garbage collection, no kernel-launch overhead on the critical path.

---

## Section 8: Known Limitations and Rough Edges

**8.1 Proprietary kernel compiler (xchessccc)**
The legacy AIE compiler is proprietary. Peano (open-source LLVM) is now preferred for XDNA2/AIE-ML [7], but Peano has fewer optimization passes. Kernels that compile efficiently with xchessccc may require more hand-vectorization with Peano. No benchmark comparing code quality for XDNA2 targets was found (see Open Questions).

**8.2 Tile coordinate remapping breaks explicit placement assumptions**
The runtime scheduler may reassign declared tile coordinates during multi-context workloads [5]. A programmer who optimizes data layout for column 3 may find their kernel running in column 7. Explicit `tile(col, row)` placement can anchor a kernel but may reduce NPU sharing with other processes.

**8.3 FP16 native support unconfirmed**
FP16 does not appear in the section-4c datatype table [4]. If a kernel needs native FP16 (common in transformer attention softmax), it may need to be cast to BF16 or handled via software emulation.

**8.4 DMA bandwidth is the dominant bottleneck**
The section-4c example achieved 22% MAC utilization — 512 DMA cycles per 72 compute cycles — on a trivial scalar multiply [4]. For LLM/ASR weight streaming, this ratio will be worse. Effective utilization for Parakeet on a small tile budget may be well under 30% of peak TOPS. This is an architectural consequence of having no cache and narrow per-column DDR paths, not a software bug.

**8.5 mlir-aie toolchain stability**
As of April 2026, the repo has 2,633+ commits with active development [7]. Known rough edges:
- Nightly wheels may break; pinning to a release version (e.g., v1.1.3) is safer
- SecureBoot must be disabled for driver installation
- CMake 3.30+ required (above base-repo versions in some distros)
- Python version support: 3.10–3.14 (specific releases may have issues)
- `@iron.jit()` caching reliability under kernel code changes is not well-documented

**8.6 No deadlock detection tooling**
Despite the static dataflow graph being fully known at compile time, `mlir-aie` includes no deadlock checker. Incorrect FIFO depths or producer/consumer rate mismatches cause silent hangs — particularly dangerous for a multi-stage pipeline like Parakeet (mel preprocessing → encoder → decoder).

**8.7 Strix Halo / Krackan microarchitectural specs not confirmed**
Exact tile topology for NPU5 and NPU6 is not stated in any primary source consulted. AMD marketing lists "50 TOPS" for all three XDNA2 variants (consistent with same tile array), but the per-tile SRAM and DMA counts for NPU5/NPU6 have not been independently confirmed.

---

## Synthesis: Implications for Parakeet-AIE

1. **Weight streaming is mandatory.** At 64 KB L1 per tile, no Parakeet layer fits on-chip. The 4D DMA descriptors are the key mechanism for efficiency.

2. **Target INT8 or BF16.** FP32 gives only 16 MACs/cycle vs. 64 (INT16) or 128 (BF16). Quantize before NPU targeting. INT4 (128 lanes/cycle) maximizes throughput but requires accuracy validation.

3. **Expect 20–30% effective utilization.** The DMA-to-compute imbalance is severe. Plan for `depth=2` FIFOs minimum on every data path to overlap compute with DMA prefetch of the next weight tile.

4. **The cascade stream is the systolic array primitive.** For RNNT linear projections, distribute matrix rows across same-row tiles and accumulate via cascade stream — analogous to a TPU systolic array, but explicitly programmed.

5. **Static compilation is a feature.** Fixed-latency, cache-free execution is exactly right for streaming ASR. The xclbin is compiled once per model.

6. **Silent hangs are the primary debugging hazard.** Test every pipeline stage with small synthetic inputs before integration. Add trace event logging (`aie_api/utils/profiling.hpp`) before debugging production hangs.

7. **No auto-scheduler means the bulk of implementation effort is manual tiling.** Every Parakeet encoder layer needs a manually designed tile mapping, FIFO depth calculation, and DMA descriptor configuration.

---

## Sources

- [1] **url**: https://docs.kernel.org/accel/amdxdna/amdnpu.html — "4x8 topology, i.e., 4 rows of compute tiles arranged into 8 columns" for Strix Point; "total of 4096 KB of L2 memory"; 16 concurrent workload contexts
- [2] **url**: https://arxiv.org/html/2504.03083v1 — "64 KB per compute core L1 memory"; "512 KB per memory tile"; "128 FMA ops/cycle for BF16→FP32"; "256 GFLOP/s per core"; "4×5 topology for Phoenix"; VLIW slot breakdown; bare-metal programming description; "instructions have fixed latencies"
- [3] **file**: `/home/dorje/work/AI/parakeet-aie/docs/research/npu-xdna2-archlinux-fastflowlm/synthesis.md` — NPU4/5/6 PCI IDs and firmware-sharing evidence; SRAM estimates; performance benchmarks; VitisAI Linux status
- [4] **url**: https://raw.githubusercontent.com/Xilinx/mlir-aie/main/programming_guide/section-4/section-4c/README.md — "512-bit vector registers"; INT4(128)/INT8(64)/INT16(32)/INT32(16) lane table; "64 MACs/cycle INT16 matrix mode"; "22% MAC utilization" DMA-bound example; `AIE_PREPARE_FOR_PIPELINING` pragma; "4X performance improvement" from pipelining pragmas
- [5] **url**: https://raw.githubusercontent.com/Xilinx/mlir-aie/main/programming_guide/quick_reference.md — "2 DMA channels for host sync"; 4D DMA transfer support; "4B granularity"; tile coordinate remapping caveat; Object FIFO depth and port syntax
- [6] **url**: https://deepwiki.com/Xilinx/mlir-aie/7.1-getting-started-with-iron — `@iron.jit()` caching pattern; ObjectFifo Python DSL; Worker/Runtime sequence API; XDNA2 "semaphore-based locks" vs XDNA1 binary locks; `acquire(n)` / `release(n)` semantics
- [7] **url**: https://github.com/Xilinx/mlir-aie — "Peano (LLVM-based) preferred for XDNA/AIE-ML; Vitis installation skippable"; 2,633 commits; supported targets (Ryzen AI NPU, Versal); CMake 3.30+, Python 3.10–3.14, SecureBoot-off constraints

---

## Open Questions

1. **Exact tile topology for NPU5 (Strix Halo) and NPU6 (Krackan)**: not confirmed from any primary spec. Inference from firmware blob sharing may be wrong if AMD changed the tile count between NPU4 and NPU5.

2. **DDR bandwidth allocated to the NPU vs. CPU+iGPU**: no primary source gives the NPU's share of LPDDR5X bandwidth under mixed inference load. The 89–120 GB/s SoC ceiling is established; NPU contention with iGPU during concurrent inference is unmeasured.

3. **FP16 hardware support**: section-4c lists INT4/8/16/32 and BF16/FP32 but not FP16. Needs confirmation from AIE2 API docs at https://www.xilinx.com/htmldocs/xilinx2023_2/aiengine_api/aie_api/doc/group__group__basic__types.html (not fetched here due to timeout risk).

4. **Cascade stream width**: described as "256-bit" in one secondary source. The arXiv paper did not give an explicit cascade width. The "512-bit ring network" claim from an Ingonyama post may conflate cascade stream with the internal tile interconnect.

5. **DMA channel count per compute tile and memory tile**: the quick reference gives 2 channels for shim-to-host, but per-compute-tile and per-memory-tile DMA channel counts are not stated clearly in any source consulted. This affects how many concurrent FIFO streams can be serviced per tile.

6. **Peano vs. xchessccc throughput gap on XDNA2 targets**: no benchmark comparing generated code quality was found. If Peano produces significantly worse vector schedules, the proprietary compiler path may be required for production kernels.

7. **`amdxdna` in-tree driver vs. DKMS on kernel 6.19**: unresolved in synthesis.md and still unresolved here. Affects whether Parakeet-AIE build CI can rely on the in-tree driver without the DKMS fallback.
