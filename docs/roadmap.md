# Roadmap

> **Framing:** this is a backburner project. The roadmap is a sequence of milestones, each of which is valuable on its own. Stalling after any given phase leaves something useful behind. Nothing here is on a calendar — this is an arc, not a schedule.

## Phase 0 — Bootstrap

**Goal:** the build environment exists, the hardware works, we can run trivial code end-to-end.

- [ ] Verify the target machine's NPU: run the diagnostic from `docs/research/npu-xdna2-archlinux-fastflowlm/hypotheses/h4-firmware-gate/findings.md` and confirm `dmesg` shows a clean `amdxdna` probe
- [ ] Install `mlir-aie` / IRON toolchain (track both source-build and any Arch packaging)
- [ ] Install XRT userspace (`xrt` + `xrt-plugin-amdxdna` from `[extra]`)
- [ ] Get `mlir-aie` examples compiling and running on the target machine (not our code yet — their examples)
- [ ] `hello-matmul`: a two-tile pipeline doing one small GEMM, streamed through DMA, validated bit-exact against a NumPy reference. This is the "does anything we wrote work at all" checkpoint.
- [ ] Set up Cargo workspace (`crates/`), `pyproject.toml` for kernels, basic build scripts
- [ ] Wire up instrumentation harness for `hello-matmul`: cycle counts, DMA traces, end-to-end latency — all reported automatically on each test run
- [ ] Write the `docs/lessons-learned.md` that captures what was weird or unexpected

**Done when:** `hello-matmul` runs on the real NPU, produces correct output, and the instrumentation shows you *where* the cycles went. If you can't answer "why is this op taking X cycles?" with data, Phase 0 is not done.

## Phase 1 — Kernel Primitives

**Goal:** the building blocks Parakeet needs, in isolation, with tests and benchmarks.

- [ ] **Pointwise (1×1) conv** — the simplest; just a GEMM with reshape
- [ ] **Depthwise separable conv** — the architectural heart of FastConformer
- [ ] **LayerNorm** — the trickiest of the "easy" ones (reduction + normalization)
- [ ] **Activations**: SiLU / Swish, and whatever else FastConformer uses (check the NeMo checkpoint)
- [ ] **Softmax** — numerically stable, batch of rows, vectorized
- [ ] **Matmul** — general GEMM kernel with configurable M/N/K; reuse `hello-matmul` as a starting point

For each kernel:
- Python unit test that runs the compiled kernel on device, compares bit-exact to NumPy ground truth (for int8/integer ops) or within tolerance (for float ops)
- Microbenchmark reporting: achieved tile utilization, sustained bandwidth, cycles per output element
- A short design note in `kernels/<name>/README.md` explaining the dataflow choice (why this tile layout, why this DMA pattern)

**Done when:** the primitive library covers every op a FastConformer block needs, every kernel has a correctness test and a benchmark, and the kernel README explains the reasoning.

## Phase 2 — One FastConformer Block

**Goal:** a single conformer block — attention + feed-forward + convolution + layer norms — running end-to-end on the NPU, matching CPU reference within tolerance.

- [ ] Choose the block from `parakeet-tdt-0.6b-v2` (probably block 0 or an arbitrary middle block)
- [ ] Compose the kernels from Phase 1 into the full block dataflow
- [ ] Implement the `Operator` trait wiring so the block is a single callable unit from Rust
- [ ] CPU reference path in `reference/` that runs the same block in NumPy, producing golden tensors
- [ ] Equivalence test: NPU block output vs reference, all layers, for a fixed set of input tensors
- [ ] Latency / throughput benchmark against the CPU reference
- [ ] First real performance investigation: where are the stalls?

**Done when:** one block runs correctly on the NPU and you have a written post-mortem of the perf investigation. The perf number doesn't have to be good — it has to be *understood*.

## Phase 3 — Full Encoder

**Goal:** all N FastConformer blocks stacked, forming the full Parakeet encoder, with DMA scheduling optimized for throughput.

- [ ] Replicate / parameterize the single block into N blocks
- [ ] Figure out what stays tile-resident between blocks (weights? intermediate activations?) — this is the key perf decision
- [ ] Implement weight layout transform as a build-time step (in `kernels/build.py` or a separate tool)
- [ ] Load the full set of encoder weights from the HuggingFace checkpoint
- [ ] End-to-end encoder forward pass: mel spectrogram → encoder output representation
- [ ] Correctness: encoder output matches NeMo reference within tolerance on test fixtures
- [ ] Throughput benchmark: how fast can we encode a 30-second audio chunk?

**Done when:** the full encoder runs, matches reference output, and we have a sustainable throughput number. "Sustainable" = runs ten times in a row without degradation or leaks.

## Phase 4 — TDT Decoder + End-to-End

**Goal:** audio in, text out, on the NPU.

- [ ] TDT joint network kernel — tiny compared to the encoder, may or may not need to live on the NPU
- [ ] CTC / TDT greedy decoding loop
- [ ] Tokenizer (CPU side — no reason to put it on the device)
- [ ] End-to-end pipeline: `transcribe(audio) -> String`
- [ ] Correctness on LibriSpeech dev-clean: WER within X% of NeMo reference (pick an honest tolerance)
- [ ] First external user sanity check: record a voice memo, run it through, read the transcript, believe it

**Done when:** you can transcribe real audio and the output is what you said.

## Phase 5 — Integration

**Goal:** `morphist` (or any Rust host app) can depend on this as a backend.

- [ ] Stable Rust crate API (`parakeet-aie-host` / `parakeet-aie`)
- [ ] Streaming session object: feed audio chunks, get partial hypotheses
- [ ] Cached convolutional state across streaming calls (the thing that makes FastConformer streaming-native)
- [ ] Sensible error types that surface device failures, firmware mismatches, and weight-load issues with actionable messages
- [ ] `morphist`-side adapter implementing the `AsrBackend` trait
- [ ] First real use: dogfood it in `morphist`

**Done when:** the Parakeet NPU path is the default ASR backend in `morphist` on supported hardware, falling back to CPU cleanly otherwise.

## Phase 6 — Hardening

**Goal:** the thing is as good as it's going to get.

- [ ] Quantization: take the fp16 checkpoint down to int8 or bf16 without unacceptable WER loss
- [ ] Accuracy validation on LibriSpeech test-clean and test-other (publish the numbers, don't hide them)
- [ ] Power measurement once Linux 7.1's NPU power ioctl is available
- [ ] Published benchmark: tokens/sec, watts, WER, matched against (a) CPU reference, (b) iGPU Vulkan whisper.cpp, (c) FastFlowLM Whisper if anyone can run it on the same hardware
- [ ] Failure mode hardening: what happens when the NPU is busy? Suspends? Firmware mismatch? Weight file corrupt?
- [ ] Documentation pass: make the codebase legible to a new contributor
- [ ] License / third-party audit: every dependency is open, every weight provenance is clear

**Done when:** there is a number you can publish and a codebase someone else could learn from.

## Exit criteria for the whole project

At any point we can call it "done" if:

1. `morphist` has a working NPU ASR backend
2. The accuracy and power numbers are honest and published
3. The kernel library and model runtime are usable as a reference for someone writing their next AI Engine project
4. Nobody is depending on a proprietary binary in the hot path

That's the whole thing. Everything else is icing.

## Anti-goals

Things we will *not* do, no matter how tempting:

- **Generalize before the second use case.** No "let's make this work for any encoder architecture" refactors until there's a second architecture asking for it.
- **Build a compiler.** We use `mlir-aie` as-is. If it has gaps, we file upstream bugs and work around them — we do not fork the compiler.
- **Compete with FastFlowLM on LLMs.** Not our problem. Different workload, different optimization target.
- **Ship unvalidated numbers.** If we can't reproduce it, we don't publish it.
- **Take dependencies on closed binaries.** Even tempting shortcuts like "use their pre-compiled attention kernel" — no. The whole point is an auditable stack.

## How to work on this

- Work in whatever phase is most interesting / least blocked at the moment
- Every PR should move one phase forward by at least one checkbox
- If you discover a new question that deserves to be researched, put it in `docs/research/` as a new subdirectory and follow the morphist-tools ultraresearch pattern
- When you hit an AIE-compiler bug, file it upstream and link it from the code that worked around it — don't silently memorize workarounds
