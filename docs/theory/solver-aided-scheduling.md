# Solver-Aided Scheduling: SMT/ILP for AIE Tile Assignment

> **Question:** Can SMT or SAT solvers help us find good tile schedules, FIFO topologies, and operator placements — given that we have correctness-preserving transformations and a hardware constraint model?
>
> **Position:** Yes, and the fit is natural. Once schedules are represented as compositions of named transformations (the Exo model from `tooling-and-scheduling.md`), the search for a good schedule is a combinatorial optimization problem over a constraint-satisfiable space. SMT/ILP solvers are the exact tool for this class of problem. The approach enters at Phase 2 (after we have measured cost models from real kernels), not Phase 0.
>
> **When this would change:** If the search space turns out to be small enough that manual enumeration suffices for all Parakeet operators (possible — there are only ~15 operator types), the solver investment may not pay off. Conversely, if we extend beyond Parakeet to other models, the solver becomes essential because manual enumeration stops scaling.

---

## The setup

From `foundations.md`, layer 2 (tile schedule) consists of decisions:
- Stationarity choice per tensor
- Tiling factors per dimension
- Tile count and column assignment
- FIFO depths
- Cascade vs stream-switch choice
- Operator fusion decisions

From `tooling-and-scheduling.md`, these decisions will eventually be expressed as named, composable, correctness-preserving transformations.

The key property: **each transformation is legal or illegal (hard constraints), and each legal combination has a cost (the analytical performance model).** Finding the best legal combination is constraint optimization — the native domain of SMT and ILP solvers.

---

## What gets encoded

### Hard constraints (must satisfy — solver returns UNSAT if violated)

```
# Tile budget
Σ tiles_used(operator) ≤ 32                    # NPU4 has 32 compute tiles

# SRAM budget per tile
stationary_bytes(tile) + ping_pong_bytes(tile) ≤ 65536    # 64 KB L1

# Tiling must divide evenly
C % tile_factor_C == 0                         # channels divide cleanly
T % pipeline_chunk == 0                        # frames divide cleanly

# Cascade constraints
cascade(tile_a, tile_b) → same_row(tile_a, tile_b)  # cascade is row-local

# Column capacity
tiles_in_column(col) ≤ 4                       # 4 compute rows per column

# FIFO depth
fifo_depth(f) ≥ 2                              # ping-pong minimum
fifo_depth(f) × buffer_size(f) ≤ remaining_sram(tile)  # depth costs SRAM

# DMA channels
concurrent_fifos(shim_col) ≤ 2                 # 2 DMA channels per shim
```

### Soft objective (optimize — solver minimizes)

```
# Per-tile execution time (with ping-pong overlap)
compute_cycles(tile) = total_MACs(tile) / MACs_per_cycle
dma_cycles(tile) = total_bytes_moved(tile) / effective_dma_bandwidth
tile_time(tile) = max(compute_cycles, dma_cycles)    # overlapped

# Pipeline stage time (parallel tiles within a stage)
stage_time(stage) = max(tile_time(t) for t in stage.tiles)

# Total operator time
operator_time = Σ stage_time(s) for s in pipeline_stages   # sequential stages
               + max(stage_time(s) for s in parallel_stages) # parallel stages

# Objective
minimize(operator_time)
# — or for multi-objective: minimize(operator_time, total_dma_bytes)
```

The cost model parameters (MACs_per_cycle, effective_dma_bandwidth) come from measurements on real hardware during Phase 0–1. The solver optimizes over the model; it doesn't create the model.

---

## Three levels of solver application

### Level 1: Per-operator tiling (Phase 2)

**Input:** One operator (e.g., depthwise conv 1D), its algorithm shape (T=375, C=1024, K=9), and a measured cost model.

**Decision variables:**
- `tile_factor_C` ∈ {64, 128, 256, 512, 1024} — channels per tile group
- `pipeline_chunk` ∈ {16, 32, 64, 128, 375} — frames per ping-pong step
- `fifo_depth` ∈ {2, 3, 4}
- `stationarity` ∈ {weight, input, output}

**Search space:** ~5 × 5 × 3 × 3 = 225 configurations. Trivially solvable.

**What the solver adds over manual enumeration:** optimality proof. "This is the best tiling within the space" is a stronger claim than "this tiling worked well when I tried it." Also: UNSAT proofs for infeasible configurations ("you cannot fit FFN weights on 4 tiles with depth-3 FIFOs — here's the violated constraint").

**Tool:** Z3 (Python API) or even brute-force enumeration at this scale.

```python
from z3 import *

tile_factor = Int('tile_factor')
chunk = Int('chunk')
depth = Int('depth')

s = Optimize()

# Hard constraints
s.add(Or(*[tile_factor == v for v in [64, 128, 256, 512, 1024]]))
s.add(1024 % tile_factor == 0)
s.add(Or(*[chunk == v for v in [16, 32, 64, 128, 375]]))
s.add(375 % chunk == 0)
s.add(depth >= 2, depth <= 4)

n_tiles = 1024 / tile_factor
weight_bytes = tile_factor * 9          # depthwise conv weights
buffer_bytes = chunk * tile_factor      # one ping-pong buffer
sram_used = weight_bytes + depth * buffer_bytes

s.add(sram_used <= 65536)               # fits in tile SRAM
s.add(n_tiles <= 32)                    # fits in tile array

# Cost model (calibrate from measurements)
MACS_PER_CYCLE = 64
DMA_BW = 4  # bytes/cycle (measured, not theoretical)

compute = chunk * 9 * tile_factor / MACS_PER_CYCLE
dma = chunk * tile_factor * 2 / DMA_BW   # in + out
tile_time = If(compute > dma, compute, dma)  # max(compute, dma)
total = (375 / chunk) * tile_time / n_tiles  # amortized across tiles

s.minimize(total)
print(s.check())
print(s.model())
```

This runs in milliseconds and returns the Pareto-optimal tiling.

### Level 2: Conformer block placement (Phase 3)

**Input:** 7 operators (LayerNorm, Q/K/V projection, QK^T, softmax, Attn×V, output projection, depthwise conv, pointwise conv ×2, FFN ×2, residual adds), each with a solved tile count from Level 1.

**Decision variables:**
- `column_assignment(operator)` — which columns
- `row_assignment(operator)` — which rows within those columns
- `inter_operator_fifo_routing` — stream-switch or cascade

**Constraints:**
- No column oversubscription (≤4 compute tiles per column)
- Data-exchanging operators prefer same-column placement (minimize stream-switch hops)
- Cascade is only available within a row
- Time-multiplexed operators (that share tiles across phases) can't overlap

**Objective:** Minimize total inter-operator data movement (bytes × hops).

**Search space:** Moderate — 8 columns, 4 rows, 7 operator groups. Enumerating all column assignments is 8^7 ≈ 2M, which is tractable for a solver but tedious by hand.

**Tool:** OR-Tools constraint programming or Z3. The placement problem is structurally identical to VLSI standard-cell placement, for which solver techniques are well-established. Our instance is tiny (32 tiles) compared to real VLSI (millions of gates).

### Level 3: Full encoder scheduling (Phase 4+)

**Input:** 24 identical conformer blocks, each with a solved placement from Level 2. The new decision: weight reload ordering.

**Problem:** All 24 blocks share the same weight matrices conceptually, but at INT8 the full encoder is ~600 MB of weights. Only ~6 MB fits on-chip at once. The solver decides:
- Which layers' weights are resident at any given time
- When to prefetch the next layer's weights via DMA
- Whether to pipeline layer N's compute with layer N+1's weight load

This is a **scheduling + memory management** problem — similar to register allocation in compilers but at the DMA/SRAM level. ILP is the standard approach.

**Tool:** Gurobi or OR-Tools ILP. The decision variables are binary (is layer L's weight block B resident at time step T?), the constraints are SRAM capacity per time step, and the objective is to minimize total time including DMA stalls.

---

## The Exo + solver synergy

From `tooling-and-scheduling.md`: Exo verifies that individual transformations preserve correctness. A solver explores combinations of transformations that satisfy hardware constraints and optimize performance. Together:

```
┌──────────────────┐     ┌─────────────────┐     ┌──────────────────┐
│   Programmer     │     │     Solver      │     │      Exo         │
│                  │     │                  │     │                  │
│ Defines the      │────→│ Searches the     │────→│ Verifies each    │
│ search space:    │     │ space for an     │     │ transformation   │
│ which transforms │     │ optimal combo    │     │ preserves        │
│ to consider,     │     │ satisfying all   │     │ program          │
│ what constraints │     │ constraints      │     │ equivalence      │
│ matter           │     │                  │     │                  │
└──────────────────┘     └─────────────────┘     └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Code generator  │
                    │                  │
                    │ Emits IRON from  │
                    │ the solved       │
                    │ schedule         │
                    └──────────────────┘
```

The programmer controls the space. The solver exhausts it. Exo certifies the result. The code generator emits IRON. No magic — every step is explicit, auditable, and reproducible.

This is "explicit rewrites, not magic" taken to its logical conclusion: the solver is exhaustively explicit. It doesn't make hidden decisions — it searches every option you gave it and proves which one is best.

---

## Precedent

This approach has established precedent in adjacent domains:

**CGRA mapping literature.** AIE is architecturally a CGRA (coarse-grained reconfigurable array). The CGRA community has 20 years of experience encoding placement + routing + scheduling constraints into ILP/SAT:
- Modulo scheduling on CGRAs uses ILP for initiation interval optimization
- DRESC compiler uses simulated annealing + ILP for CGRA mapping
- MEMEPool (ETH Zurich) uses constraint programming for multi-core scratchpad allocation

**Halide auto-scheduler research.** The original Halide auto-scheduler (Mullapudi et al., 2016) used beam search. Adams et al. (2019) replaced it with a learned cost model + beam search. Research prototypes used ILP for tile-size selection before the learned model was ready. Our path mirrors this: manual → solver → possibly learned model later.

**Timeloop.** Internally uses ILP to find optimal dataflow mappings given an architecture description and a workload. The Timeloop team has published on the connection between DNN mapping and integer optimization. Their work demonstrates that the problem is well-posed for solvers at accelerator scale.

**FlexFlow.** Jia et al. (2019) uses MCMC + ILP for distributed DNN parallelism strategy — the same "partition operators across compute resources" problem at datacenter scale. Our instance is much smaller (32 tiles vs thousands of GPUs) and more constrained (static schedule vs dynamic), which makes it easier for solvers.

---

## What we don't need a solver for

**Stationarity intuition.** "Depthwise conv weights are 9 KB, so they're obviously weight-stationary" doesn't need a solver. The solver adds value when the choice is non-obvious — e.g., attention projections where weight matrices are 1 MB and the stationarity depends on the tiling factor.

**Algorithm design.** The solver operates within layer 2 (schedule). It cannot suggest "use flash attention instead of standard attention" — that's a layer 1 (algorithm) change that requires human insight.

**Cost model creation.** The solver optimizes over a cost model. The cost model must come from somewhere — either analytical reasoning (compute_cycles = MACs / throughput) or from measurements on real hardware. The solver is downstream of the model, not a replacement for it.

**Debugging.** When a kernel runs 3× slower than predicted, the solver can't tell you why. You need DMA trace logs, cycle counters, and VLIW stall analysis. The solver helps you find good schedules; instrumentation helps you understand bad ones.

---

## Build plan

| Phase | Solver work | Depends on |
|---|---|---|
| 0–1 | **None.** Build intuition, measure hardware, develop cost model. | — |
| 2 | **Z3 prototype for per-operator tiling.** Encode depthwise conv + GEMM constraints. Validate solver output against hand-tuned schedules. Does the solver find something better? | Measured cost model from Phase 0–1 |
| 3 | **OR-Tools for block placement.** Encode 7-operator conformer block placement on the 8×4 grid. Compare solver placement vs manual placement (from `parakeet-mapping.md` head-parallel recommendation). | Solved per-operator schedules from Phase 2 |
| 4+ | **ILP for weight reload scheduling.** Optimize the 24-layer weight prefetch/evict sequence. This is the problem where solver value is highest — manual scheduling of 24 layers' weight movements is error-prone and hard to prove optimal. | Working full-encoder pipeline |

### The Phase 2 litmus test

The first solver prototype should answer one concrete question:

> *For the dense GEMM operator (375×1024 × 1024×1024, INT8, weight-stationary), what is the optimal tiling factor given our measured DMA bandwidth and compute throughput?*

If the solver finds a tiling we wouldn't have tried, it's earned its keep. If it confirms our hand-chosen tiling is optimal, that's also valuable — it's a proof, not a guess. If the solver overhead (encoding constraints, running Z3) takes longer than trying 5 tilings by hand, we know the search space is small enough that the solver isn't needed yet.

---

## Tools

| Tool | License | Python API | Best for | Install |
|---|---|---|---|---|
| **Z3** | MIT | `pip install z3-solver` | General SMT, first prototype | Easy |
| **OR-Tools** | Apache 2.0 | `pip install ortools` | Constraint programming, placement | Easy |
| **Gurobi** | Academic free / commercial | `pip install gurobipy` | Large ILP (Phase 4 weight scheduling) | Requires license |
| **CVC5** | BSD | Python bindings available | Alternative SMT, bitvector theory | Moderate |
| **Rosette** | BSD | Racket (not Python) | Program synthesis — if we want the solver to synthesize schedule code directly | Different ecosystem |

**Start with Z3.** It's MIT-licensed, has the best Python API, handles all constraint types we need (integer arithmetic, boolean, optimization), and is the standard tool in PL/verification research. If we hit scaling limits (unlikely at 32-tile problem size), upgrade to OR-Tools or Gurobi.

---

## Further reading

- [`tooling-and-scheduling.md`](./tooling-and-scheduling.md) — the three-layer separation and bottom-up DSL plan that the solver operates within
- [`foundations.md`](./foundations.md) — the performance-by-construction mental model (predict → measure → explain gap) that the solver formalizes
- [`parakeet-mapping.md`](./parakeet-mapping.md) — the concrete operator shapes and SRAM budgets that become solver constraints
- Parashar et al., "Timeloop" (ISPASS 2019) — ILP-based mapping for accelerator architectures
- Adams et al., "Learning to Optimize Halide" (SIGGRAPH 2019) — learned cost model replacing ILP for schedule search
- CGRA modulo scheduling literature — ILP/SAT for placement + routing on coarse-grained arrays (directly analogous to AIE)
