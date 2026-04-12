# Architecture

> **Status:** design sketch. No code exists yet. This document describes the *intended* layering, not a current implementation. Treat it as a strong prior, not a commitment.

## The layer cake

```
┌─────────────────────────────────────────────────────────┐
│  Host API                                               │   Rust / C ABI
│  "transcribe this audio buffer, give me text"           │
├─────────────────────────────────────────────────────────┤
│  Model Runtime                                          │   Rust
│  weight loading, pipeline scheduling, streaming state   │
├─────────────────────────────────────────────────────────┤
│  Operator Layer                                         │   Rust traits + Python IRON
│  conv, attention, layer norm, activations, joint net    │
├─────────────────────────────────────────────────────────┤
│  Kernel Layer                                           │   mlir-aie / IRON
│  per-tile VLIW code + DMA/stream graphs                 │
├─────────────────────────────────────────────────────────┤
│  Device Layer                                           │   Rust + XRT
│  xclbin loading, buffer allocation, execution, sync     │
├─────────────────────────────────────────────────────────┤
│  XRT + amdxdna + hardware                               │   <-- in-tree Linux
└─────────────────────────────────────────────────────────┘
```

Each layer has an **explicit escape hatch** to the layer below. Concretely:

- A user of the **Host API** who needs to pin a specific model variant or override the scheduling strategy can construct a `ModelRuntime` directly and bypass the helper.
- A user of the **Model Runtime** who needs to swap one kernel implementation can register a custom `Operator` impl.
- A user of the **Operator Layer** who needs to hand-write a fused kernel that doesn't fit a standard op can drop to the **Kernel Layer** and emit raw IRON code.
- A user of the **Kernel Layer** who needs to do something IRON doesn't express can drop to raw `mlir-aie` dialects.
- A user of the **Device Layer** who needs to issue XRT calls directly can get at the underlying `xrt::device` handle.

This is the Rust `unsafe { ... }` / `std::hint::unreachable_unchecked` model of abstraction. Every layer is a convenience, not a gate.

## Why this particular split

**Host API / Model Runtime** separation exists because the Host API is the thing `morphist` imports, and we want it to be able to drift without churning the lower layers. The Host API is small on purpose: maybe 5–10 functions.

**Model Runtime / Operator Layer** separation exists because the runtime cares about *scheduling and state* (which block runs where, what stays resident in tile memory across calls, how streaming state is carried) while operators care about *pure compute* (given this input tensor, produce this output tensor). Mixing the two is how you get entangled codebases.

**Operator Layer / Kernel Layer** separation exists because operators are often composed of several kernels (an attention op = Q·K^T kernel + softmax kernel + attention·V kernel + fusion glue), and we want the operator-level composition to be legible without dragging the whole AIE dataflow graph into every call site.

**Kernel Layer / Device Layer** separation exists because the kernel layer produces `.xclbin` artifacts at build time, while the device layer loads and runs them at runtime. Those are different concerns and should live in different code.

## Language and tooling choices

### Rust for the host / runtime / device layers

- `morphist` is already Rust; interop is free.
- Systems-level: manual memory management, explicit lifetimes, no GC pauses — matters for a low-latency ASR path.
- XRT has C++ bindings; Rust FFI is straightforward. There are existing community crates (`xrt-sys`, `xrt`) we can evaluate or replace.
- Cargo workspace gives us clean crate boundaries: `parakeet-aie-device`, `parakeet-aie-ops`, `parakeet-aie-model`, `parakeet-aie-host`.

### Python (via IRON) for the kernel-authoring layer

- The `mlir-aie` project's entire public frontend is Python. Fighting this would be unproductive.
- IRON is a DSL that emits MLIR; it is not a runtime language. Python here is a compile-time code generator, not a runtime dependency.
- Build step: `python kernels/build.py --target xdna2 --out build/kernels/` produces `.xclbin` artifacts that the Rust runtime loads as opaque blobs.
- The Rust side never imports Python. The Python side never imports Rust. They communicate through files.

### Reference implementations in Python

- Ground truth for correctness testing comes from the NeMo CPU reference (`nemo_toolkit` or `parakeet-mlx` for Apple silicon cross-check).
- These live in `reference/` and are treated as test fixtures, not runtime code.

## Proposed directory layout

```
parakeet-aie/
├── README.md
├── LICENSE                         (Apache 2.0)
├── Cargo.toml                      (workspace — added in Phase 0)
├── pyproject.toml                  (IRON deps — added in Phase 0)
│
├── docs/                           (you are here)
│   ├── vision.md
│   ├── architecture.md
│   ├── aie-programming-model.md
│   ├── roadmap.md
│   ├── testing-and-instrumentation.md
│   └── research/                   (inherited from morphist)
│
├── kernels/                        (Python — IRON kernel authoring)
│   ├── README.md
│   ├── build.py                    (entrypoint: compile all kernels)
│   ├── common/                     (shared IRON utilities)
│   ├── matmul/                     (first kernel — Phase 0)
│   ├── conv/                       (depthwise, pointwise — Phase 1)
│   ├── attention/                  (Phase 2)
│   ├── layernorm/                  (Phase 1)
│   ├── activations/                (Phase 1)
│   └── tests/                      (Python-side: test compilation, generate goldens)
│
├── crates/                         (Rust — host-side runtime)
│   ├── parakeet-aie-device/        (XRT wrapper, buffer mgmt, xclbin loader)
│   ├── parakeet-aie-ops/           (Operator trait + concrete impls)
│   ├── parakeet-aie-model/         (Parakeet graph, weight loading, scheduling)
│   ├── parakeet-aie-host/          (Public API consumed by morphist)
│   └── parakeet-aie-cli/           (`parakeet-aie transcribe audio.wav`)
│
├── reference/                      (Python — ground truth)
│   ├── nemo_reference.py           (NeMo CPU inference for correctness)
│   ├── numpy_kernels/              (hand-rolled NumPy of each op, for layer equivalence)
│   └── fixtures/                   (known inputs, known outputs)
│
├── tools/
│   ├── bench/                      (Rust — microbench harness)
│   ├── profile/                    (Python + Rust — cycle-count / DMA-trace readers)
│   ├── compare/                    (equivalence checker: NPU output vs reference)
│   └── firmware-check.sh           (diagnostic from the H4 research)
│
├── tests/
│   ├── golden_audio/               (LibriSpeech samples + expected transcripts)
│   ├── correctness/                (Rust — layer-by-layer equivalence against reference)
│   ├── regression/                 (perf floors — fail the build if we regress)
│   └── integration/                (end-to-end transcribe tests)
│
└── examples/
    ├── hello-matmul/               (Phase 0 hello world)
    ├── hello-conv/                 (Phase 1 hello world)
    └── hello-conformer/            (Phase 2 hello world)
```

## Interface sketches

> These are illustrative. Real interfaces will be found through implementation.

### Host API (what `morphist` imports)

```rust
// crates/parakeet-aie-host/src/lib.rs
pub struct Parakeet { /* opaque */ }

impl Parakeet {
    /// Load a Parakeet checkpoint and compile/upload to the NPU.
    pub fn load(model: ModelId, device: Device) -> Result<Self, LoadError>;

    /// Offline transcription of a complete audio buffer (mono f32, 16 kHz).
    pub fn transcribe(&mut self, audio: &[f32]) -> Result<Transcript, InferError>;

    /// Streaming transcription: feed audio chunks, get partial hypotheses.
    pub fn stream(&mut self) -> StreamingSession;
}

pub enum ModelId {
    ParakeetTdt06Bv2,
    // Add variants as kernels support them
}

pub struct Transcript {
    pub text: String,
    pub tokens: Vec<Token>,     // with timestamps if TDT duration head is used
    pub stats: InferStats,       // latency, NPU cycles, DMA wait — always present
}
```

Key design decisions:
- `transcribe` always returns stats. Instrumentation is part of the contract, not an opt-in.
- No implicit global state — every `Parakeet` owns its device context.
- `stream()` returns a separate session object so streaming state is explicit, not hidden.

### Operator trait (internal)

```rust
// crates/parakeet-aie-ops/src/lib.rs
pub trait Operator {
    type Input;
    type Output;

    /// Compile-time: returns the xclbin path + metadata for this op.
    fn artifact() -> KernelArtifact;

    /// Runtime: dispatch on the device with the given inputs.
    fn run(
        &self,
        device: &mut DeviceContext,
        input: Self::Input,
    ) -> Result<(Self::Output, OpStats), OpError>;
}
```

Every operator returns `OpStats`. Every operator. No exceptions. This is how we keep instrumentation honest at every layer — if an operator is slow, you know *which* operator.

### Kernel Layer (Python side, illustrative)

```python
# kernels/matmul/mm_8x8.py
from aie.iron import ObjectFifo, Program, Kernel
from aie.iron.placers import SequentialPlacer

def mm_8x8():
    prog = Program("mm_8x8")
    # Declare tiles, fifos, kernels...
    # Compose the dataflow graph.
    # Return the program object that build.py will compile.
    return prog
```

The Python side is a **compile-time tool**, not a runtime. It produces `.xclbin` files that the Rust runtime loads blindly.

## Escape hatches (the important part)

For each layer, document the exact escape path:

| Layer | Normal interface | Escape hatch |
|---|---|---|
| Host API | `Parakeet::transcribe(audio)` | Construct `ModelRuntime` directly, pass custom operator set |
| Model Runtime | `ModelRuntime::new(checkpoint)` | Override `Scheduler` trait to control kernel dispatch order |
| Operators | `impl Operator for MyOp` | Bypass `Operator` entirely; use raw `DeviceContext::execute(kernel_id, inputs)` |
| Kernels | IRON Python DSL | Drop to raw `aie.dialects` MLIR and emit your own bundles |
| Device | `DeviceContext` wrapper | Access `context.raw_xrt_device()` for direct XRT calls |

**If you write a layer that makes any of these escape hatches impossible or awkward, your layer is wrong.** Fix the layer, not the user.

## Open architectural questions

These are things we'll need to figure out and should not be committed yet:

1. **Quantization format.** Parakeet checkpoints are fp32/fp16. AI Engine wants int8 or bf16. Do we quantize at load time (host side) or as a preprocessing build step? Does the compiler do it? Does accuracy hold?
2. **Weight layout.** Tiles want data arranged for their specific DMA patterns. Is weight layout per-model-per-target, and do we generate it from the checkpoint or ship it alongside?
3. **Streaming state ownership.** For chunked streaming ASR, the cached conv context and attention state need to live somewhere across calls. Host memory, pinned? Tile-resident? Some mix?
4. **Multi-tenancy.** Can another process use the NPU while ours is loaded? What does XRT's scheduling model actually do when two `xclbin`s contend?
5. **Version skew.** The `amdxdna` ioctl interface is still evolving. How do we pin to a known-good kernel/firmware combo without pinning users' whole systems?
6. **Streaming vs offline compile targets.** The offline graph wants maximum throughput; the streaming graph wants minimum latency and state persistence. Is that one build target with runtime switching, or two separate xclbins?

We don't need answers now. We need to notice them as we hit them and write them down.
