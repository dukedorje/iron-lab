# Tooling and Scheduling: How We Keep the Layers Separate

> **Question:** How do we represent the algorithm, tile schedule, and data routing as separate, composable artifacts — given that no existing tool provides this separation for AIE?
>
> **Position:** Build it bottom-up. Write IRON directly for the first 3 kernels, extract the repeated patterns into a schedule DSL, then formalize the three-layer separation once we know what it actually needs to express. Don't import a framework; grow one from concrete use cases.
>
> **When this would change:** If Exo gains an AIE backend, or if `iree-amd-aie` matures to handle attention/conv/layernorm, either could become our scheduling layer and we should adopt rather than compete.

---

## The problem

The foundations doc established three layers:

1. **Algorithm** — what to compute (pure math)
2. **Tile schedule** — stationarity, tiling, tile count, parallelism strategy
3. **Data routing** — FIFOs, DMA descriptors, ping-pong depths, cascade wiring

We want these separated so that changing the topology (retarget from 4 tiles to 8, move from column 3 to column 5, change FIFO depth from 2 to 3) doesn't require touching the algorithm, and changing the algorithm (swap polynomial exp() for LUT exp()) doesn't require rewiring the FIFOs.

**IRON does not provide this separation.** In an IRON script, the C++ kernel (layer 1), the tile placement (layer 2), and the ObjectFifo wiring (layer 3) live in the same Python file, entangled. Changing the tile count means rewriting the FIFO topology. Changing the stationarity means rewriting the kernel's buffer access pattern.

This is the "C compiler stage" — you can express anything, but there's no structure to prevent the layers from tangling.

---

## What the existing tools provide

### IRON (layer 3 — wiring)

ObjectFifo declarations, 4D strided DMA descriptors, Worker placement, cascade stream configuration. This is the "routing language." It's good at what it does — explicit, deterministic, hardware-faithful. It's just not decoupled from anything above it.

**We will use IRON.** It's the only open path to AIE hardware. The question is what we put *above* it.

### Peano / LLVM (within a tile — VLIW scheduling)

C++ kernel code compiles to per-tile ELF binaries via LLVM. Handles VLIW bundle packing, register allocation, vector intrinsics. This is the "tile-local compiler." It handles the inner loop; we handle the outer graph.

**We will use Peano.** No choice needed — it's the open compiler for AIE2P.

### Exo (layer 2 — scheduling as a program)

The right philosophy, the wrong target. Exo expresses algorithms as pure procedures and schedules as composable rewrite sequences, with the compiler verifying each rewrite preserves equivalence. Exo 2 (ASPLOS 2025) adds user-defined scheduling primitives — you could in principle define AIE-specific rewrites (tile a loop onto N columns, insert ping-pong buffering, replace an inner loop with a cascade accumulation) as Exo library extensions.

**But: Exo has no AIE backend.** Documented targets are x86 (AVX-512, AMX) and Arm (NEON, SVE). An AIE backend would require defining every `aie::vector` intrinsic, modeling the SRAM/DMA hierarchy as Exo memory definitions, and expressing ObjectFifo semantics as memory operations. Substantial work.

**Status: watch, don't depend.** The Exo team (exo@mit.edu) should be contacted to gauge interest in AIE as a community target. A 15-minute conversation could reveal whether someone's already working on this.

### IREE + `iree-amd-aie` (layers 1–3 — end-to-end compilation)

Google's MLIR-based ML compiler with an AMD NPU plugin from nod.ai (now AMD). Attempts the full path: model graph → tiled operators → MLIR-AIE dialect → xclbin. Would be the ideal solution if it worked for our operators.

**Current state:** matmul only. No convolution, no attention, no layernorm. 96 open issues, no formal releases, architecture docs self-described as "out of date." The CI shows matmul is still being stabilized (issue #449: accumulating matmul).

**Status: watch closely (high priority).** This is the only project attempting what we ultimately want. Re-evaluate every 6 months. If it reaches attention + conv coverage, it could become our scheduling backend and we'd be wise to adopt it rather than maintain our own.

### TVM, MAESTRO, Timeloop

- **TVM:** no AIE2 support. Ignore for kernel targeting.
- **MAESTRO:** dormant, MATLAB-based. Ignore.
- **Timeloop:** no AIE architecture model, but the YAML format could in principle describe AIE's tile mesh. A future design-space exploration tool, not a build dependency. Would require someone to write the AIE2P architecture model.

### Gemmini (structural reference)

Not a tool we'd use, but its three-tier software stack (raw instruction macros → C operator library → ONNX-Runtime integration) is a clean template for how `parakeet-aie` should mature. We're at tier 1 (IRON intrinsics). We need tiers 2 and 3.

---

## The representation we need to build

Since no tool provides the three-layer separation for AIE, we build it ourselves — but bottom-up from working kernels, not top-down from a design document.

### What the three layers look like as code

**Layer 1: Algorithm — a pure tensor function**

```python
@algorithm
def depthwise_conv_1d(input: Tensor[T, C], weights: Tensor[C, K]) -> Tensor[T, C]:
    """Pure math. No tiles, no FIFOs, no hardware."""
    for t in range(T):
        for c in range(C):
            out[t, c] = sum(weights[c, k] * input[t + k, c] for k in range(K))
    return out
```

Testable against NumPy on CPU. Defines correctness. Never changes unless the mathematical operation changes.

**Layer 2: Schedule — topology-independent mapping strategy**

```python
@schedule(depthwise_conv_1d)
def dwconv_ws_4tile():
    """Scheduling decisions. No specific tile coordinates or FIFO objects."""
    stationarity('weights')           # weights resident, input streams
    tile_dim('C', factor=256)         # 256 channels per tile group
    parallel_over('C_outer')          # tile groups run in parallel
    pipeline_over('T', chunk=32)      # 32 frames per ping-pong step
    # Result: 4 tile groups, each handling 256 channels
```

Changing `factor=256` to `factor=128` doubles the tile count without touching the algorithm. Changing `stationarity('weights')` to `stationarity('input')` flips the data movement pattern without touching the algorithm. Each transformation is named and independently testable.

**Layer 3: Binding — physical tile/FIFO/DMA assignment**

```python
@binding(dwconv_ws_4tile, target='xdna2_npu4')
def dwconv_npu4():
    """Physical wiring. Generates IRON code."""
    assign_tiles('C_outer[0]', column=0, rows=[2,3,4,5])
    assign_tiles('C_outer[1]', column=1, rows=[2,3,4,5])
    assign_tiles('C_outer[2]', column=2, rows=[2,3,4,5])
    assign_tiles('C_outer[3]', column=3, rows=[2,3,4,5])
    fifo_depth(input=2, output=2)     # ping-pong everywhere
    weight_load('resident')           # load once at kernel start
    dma_descriptor(weights, strategy='contiguous')
    dma_descriptor(input, strategy='4d_strided', chunk=[32, 256])
```

This generates the actual IRON Python script that compiles to xclbin. Retargeting to a different NPU variant means writing a new binding, not a new schedule or algorithm.

### What this buys us

| Change | What you modify | What you don't touch |
|---|---|---|
| Fix a math bug in conv | Algorithm only | Schedule, binding |
| Retarget from 4 tiles to 8 | Schedule (change tile factor) | Algorithm, binding template |
| Move from columns 0–3 to columns 4–7 | Binding only | Algorithm, schedule |
| Change FIFO depth from 2 to 3 | Binding only | Algorithm, schedule |
| Switch from weight-stationary to output-stationary | Schedule only | Algorithm, binding template |
| Port to a future NPU with 64 tiles | Binding + schedule (new tile factor) | Algorithm |

---

## The build plan: bottom-up, not top-down

### Phase 0–1: Write IRON directly (now)

One Python file per operator. All three layers fused. This is fine for the first 2–3 kernels because:

- We're learning what IRON can and can't express
- We're discovering what scheduling decisions actually matter (theoretical priors ≠ practical reality)
- Premature abstraction would freeze decisions we haven't earned the right to make yet

**Deliverable:** working depthwise conv, LayerNorm, and dense GEMM as monolithic IRON scripts, each with a CPU reference test.

### Phase 2: Extract patterns (after ~3 kernels)

By now we'll have written three IRON scripts. They'll share structure:

```python
# This pattern will repeat in every operator:
tiles = [tile(col, row) for col in range(N_COLS) for row in COMPUTE_ROWS]
mem_tiles = [tile(col, 1) for col in range(N_COLS)]
input_fifo = ObjectFifo(shim, mem_tiles[0], depth=2, ...)
weight_fifos = [ObjectFifo(mem_tiles[c], tiles[c], depth=2, ...) for c in range(N_COLS)]
output_fifo = ObjectFifo(tiles[-1], shim, depth=2, ...)
workers = [Worker(kernel_fn, args=[...], placement=t) for t in tiles]
```

Factor this out into helper functions:

```python
def make_weight_stationary_pipeline(kernel_fn, n_tile_groups, channels_per_group, ...):
    """Generates IRON for a weight-stationary operator across N tile groups."""
    ...
```

**Deliverable:** a `parakeet_aie.schedule` Python module that generates IRON from operator parameters. Not a DSL yet — just extracted helpers. The three layers are separate in practice even if not in formal representation.

### Phase 3: Formalize (after the conformer block works)

Now we know what scheduling primitives matter because we've used them:

- `stationarity(tensor_name)` — which data is resident
- `tile_dim(dim, factor)` — how to partition across tile groups
- `parallel_over(dim)` — which partitions run simultaneously
- `pipeline_over(dim, chunk)` — ping-pong chunk size
- `cascade_reduce(dim)` — use cascade stream for partial-sum accumulation
- `fuse(op_a, op_b)` — run two operators on the same tile, eliminate intermediate FIFO

Formalize these as the `@algorithm` / `@schedule` / `@binding` decorators sketched above. Each schedule is a Python object that can be composed, serialized, diffed, and tested independently.

**Deliverable:** the formal three-layer separation, tested on all existing operators, with a clean API for adding new operators. This is the point where we'd evaluate whether to express it in Exo (if they have AIE support by then) or keep it as our own DSL.

---

## The MLIR connection

Long-term, the three layers map to MLIR dialects:

| Layer | MLIR dialect | Role |
|---|---|---|
| Algorithm | `linalg` (named ops) | What to compute |
| Schedule | `affine` + custom scheduling attributes | How to tile, order, partition |
| Binding | `aie` dialect (tile, objectfifo, dma) | Physical wiring |

The `iree-amd-aie` project is building exactly this lowering chain: linalg → affine → aie. If it matures to cover our operators, we should adopt their IR rather than maintaining a parallel one. Our hand-built schedule DSL would become a frontend that emits IREE-compatible MLIR instead of raw IRON.

This is the "exit strategy" for our scheduling layer: useful now, replaceable later if the ecosystem catches up.

---

## The no-simulator reality

Phase E confirmed: **no public cycle-accurate AIE simulator exists.** This means:

- We cannot validate schedules without real hardware
- Analytical models (predict cycles from MAC count + DMA bytes) are our only pre-hardware performance tool
- The `OpStats` contract from the architecture doc (every operator returns measured cycles, DMA wait, MAC utilization) is not just nice-to-have — it's the only way to close the predict-measure loop

This reinforces the bottom-up approach. A top-down scheduling framework would want a cost model to guide decisions. We don't have one and can't build one without hardware measurements. So we measure first, build intuition, and let the cost model emerge from data.

---

## Decision summary

| Question | Decision | Revisit when? |
|---|---|---|
| What do we use to target AIE? | **IRON** (direct) | If iree-amd-aie covers our ops |
| How do we keep layers separate? | **Bottom-up DSL** grown from working kernels | Phase 3, after conformer block works |
| Do we use Exo? | **Not yet.** Contact the team; evaluate for Phase 3 | If AIE backend emerges |
| Do we use IREE? | **Not yet.** Watch closely | When attention + conv + layernorm work |
| How do we model performance? | **Analytical + measurement.** No simulator exists | If a public AIE sim appears |
| What about TVM / MAESTRO? | **Ignore** for AIE targeting | Never (for this project) |
| How do we structure the code? | **Gemmini's three-tier model** as a reference | When building tier 2 (operator library) |

---

## Immediate action items

1. **Install mlir-aie on Arch Linux.** The single biggest unknown. Pre-built wheels target Ubuntu; Arch compatibility is unconfirmed. This is the first thing to test before any kernel work.

2. **Run an IRON tutorial example on real hardware.** Confirm the full path: Python IRON → xclbin → XRT → `/dev/accel/accel0` → correct output. Use the mlir-aie programming guide's vector-add example.

3. **Email Exo team** (exo@mit.edu). Ask: has anyone considered AIE as a target? Is there internal work we should know about? Would you welcome a community AIE backend contribution? Low cost, potentially high signal.

4. **Monitor `iree-amd-aie` issue tracker** for conv/attention/layernorm progress. Set a calendar reminder to re-evaluate in 6 months.

5. **Monitor `mlir-aie` issue #2937** (i8 op failures on AIE2P). This directly affects our INT8 Parakeet kernels. If it's not fixed by the time we reach Phase 1, we need a workaround.

---

## Further reading

- [`foundations.md`](./foundations.md) — the three-layer framework this document operationalizes
- [`parakeet-mapping.md`](./parakeet-mapping.md) — the specific operators and shapes we're scheduling
- [`gpu-fpga-aie-spectrum.md`](./gpu-fpga-aie-spectrum.md) — why this scheduling problem doesn't exist on GPUs
- [`../architecture.md`](../architecture.md) — the Operator trait and layer cake that the schedule DSL will eventually generate code for
- [`../research/phase-e-tooling/findings.md`](../research/phase-e-tooling/findings.md) — raw tool evaluations with version numbers and issue references
