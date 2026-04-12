# Vision

## The short version

We want an **open-source Parakeet runtime for AMD AI Engine NPUs** that is honest about how NPUs actually work, is built bottom-up from well-instrumented kernels, and is good enough to eventually power always-on, low-power ASR in local-first applications without depending on proprietary blobs.

## The frustration that started this

In April 2026, if you want to run an LLM on an AMD Ryzen AI NPU under Linux, there is exactly one working path: [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM). It's a real project, actively maintained, and it works. But:

1. Its NPU-accelerated kernels are proprietary closed binaries.
2. Its model zoo is curated — you cannot add arbitrary models.
3. There is no public SDK for compiling new models to the NPU.
4. AMD's own Linux runtime stack (`RyzenAI-SW`) is broken in ways the public issue tracker makes clear: the VitisAI Execution Provider on Linux segfaults, has missing wheels, and has an unanswered issue open since 2024.

So the state of NPU compute on AMD Linux is: **one closed runtime with a curated zoo, nothing else.** The hardware is real, the kernel driver is in-tree in Linux 6.14+, the firmware ships in `linux-firmware-other`, and the Xilinx/AMD compiler toolchain (`mlir-aie`, IRON) is open and available. Everything needed to build an alternative exists. Nobody has.

This wouldn't bother us if it weren't for a second frustration: **none of the existing runtimes support Parakeet**, even though Parakeet is arguably the best NPU ASR target in existence.

## Why Parakeet is the right target

NVIDIA's Parakeet family — particularly `parakeet-tdt-0.6b-v2` — has a set of properties that line up with AI Engine hardware in a way that LLMs simply do not:

| Property | What it means for NPU fit |
|---|---|
| **~600M parameters** | Small enough to fit in DRAM with headroom; no memory gymnastics required |
| **FastConformer encoder** | Convolution-heavy — and convolutions are the canonical workload for which the AI Engine tile array was designed |
| **TDT decoder (joint network)** | No autoregressive KV cache. Decode is a tiny fixed-shape joint network, not a growing transformer context |
| **Fixed-shape inputs** | 80-bin mel spectrogram, predictable chunk lengths — perfect for static AIE scheduling |
| **Streaming native** | FastConformer supports cached convolutional state for real-time ASR — the UX we actually want |
| **No language model** | Pure acoustic model, no vocab gymnastics |

The H7 research attached to this project (see `docs/research/`) spelled out why LLM decode on AI Engine hits a wall: the KV cache dwarfs on-chip SRAM, autoregressive decode produces tiny per-step working sets that starve the pipeline, and AMD's reference stack actually punts decode off the NPU onto the iGPU. **None of those failures apply to Parakeet.** The encoder is a stack of fixed-shape conformer blocks and the decoder is stateless per frame. The worst-case LLM failure mode is the best-case ASR fit.

## Why now

Three conditions that weren't simultaneously true until recently:

1. **The kernel driver (`amdxdna`) is mainline.** Since Linux 6.14, users on stock Arch (or any modern distro) get the driver for free. Firmware ships in `linux-firmware-other`. No patching, no DKMS, no fork.
2. **The compiler toolchain is open.** `mlir-aie` exposes the AI Engine programming model through an MLIR dialect and a Python frontend (IRON). You can author tile kernels, compose spatial dataflow graphs, and emit `.xclbin` files without a Xilinx login.
3. **The existence proof is public.** FastFlowLM running Llama-3.2 1B at 66 tok/s on the same hardware is ~3 orders of magnitude harder than what Parakeet needs. If they can do it, Parakeet is feasible.

## What we believe about abstractions

The AI Engine compiler ecosystem is roughly at the **"C compiler" stage**: one step above assembly, but people are still thinking in terms of explicit tile placement and DMA choreography. IRON is a thin ergonomic layer over raw MLIR, not a "write PyTorch, get good AIE code" auto-scheduler. No such thing exists.

Rather than try to invent the missing abstractions from first principles, we're going to **write one specific model well, by hand, with good instrumentation, and discover the right abstractions by noticing what we end up doing repeatedly.** This is how all good abstractions have historically been found: bottom-up from concrete use cases, not top-down from design diagrams. It's how C was found from writing operating systems, how LLVM was found from writing compilers, how PyTorch was found from writing models. We are not special.

Two principles follow from this:

1. **Every abstraction must have a documented escape hatch to the layer below.** This is the Rust `unsafe` philosophy applied to kernel programming. If an operator abstraction prevents you from hand-writing a particular tile sequence for performance, the abstraction is wrong. We'd rather have a leaky abstraction that lets you drop down than a clean one that costs you 40% throughput.
2. **Instrumentation is not optional.** The AI Engine is deterministic and statically scheduled, which means when a kernel underperforms, it underperforms for knowable reasons — stall bubbles in the VLIW bundles, DMA waits, bank conflicts, alignment issues. But you only discover those reasons if you built in the instrumentation to see them from day one. We don't believe in "write it first, optimize later" for hardware kernels. You write it with the profiler wired up or you spend six months guessing.

## What success looks like

Because this is a backburner project with realistic constraints, the goal isn't "ship a production ASR runtime in Q3." The goal is a series of concrete milestones, each of which is valuable on its own:

- **Month 1–2 equivalent**: `hello-matmul` running on real hardware. A two-tile pipeline that streams a small GEMM across DMA, validated bit-exact against a NumPy reference, with cycle-count and DMA-trace instrumentation attached.
- **Phase 1**: A kernel library of the primitive ops Parakeet needs (depthwise conv, pointwise conv, LayerNorm, GeLU, attention micro-kernels). Each op has unit tests, microbenchmarks, and a utilization report.
- **Phase 2**: One full FastConformer block running end-to-end on the NPU, compared for correctness and perf against a CPU NeMo reference.
- **Phase 3**: Full encoder. All conformer blocks chained, DMA scheduling optimized for throughput.
- **Phase 4**: TDT decoder + joint network. End-to-end audio-to-text pipeline on the NPU, matching NeMo's transcription on a test set.
- **Phase 5**: Integration surface — a Rust crate that `morphist` (or any Tauri/Rust host application) can link against to get NPU Parakeet inference through a simple API.
- **Phase 6**: Hardening — quantization, power measurement once Linux 7.1 lands, streaming/chunked mode, accuracy validation on LibriSpeech test-clean.

If the project stalls after Phase 2, it still produced the first open-source FastConformer-block implementation on AI Engine, which is a real thing nobody else has done. If it reaches Phase 5, it's a usable backend. If it reaches Phase 6, it's a real alternative to the proprietary stack.

## What we're explicitly not trying to do

- **Not competing with FastFlowLM on LLMs.** LLMs are a bad architectural fit for this hardware (see the research). Trying to write a general LLM runtime would be year-plus of work for a ~3× worse user experience than "run on the iGPU via Vulkan."
- **Not building a general ML compiler.** The abstractions we discover will be specific to fixed-shape convolutional acoustic models. Trying to generalize prematurely is how compiler projects die.
- **Not claiming production readiness until end-to-end accuracy and power are independently measured.** Vendor benchmarks are not evidence.
- **Not depending on FastFlowLM, AMD RyzenAI-SW, or any other closed stack in the hot path.** Inspiration and prior art are fine; runtime dependencies are not.

## Audience and stakeholders

This project serves three audiences in decreasing order of priority:

1. **Ourselves**, as the eventual runtime for `morphist`'s local ASR tier. If nobody else uses it, it still earns its keep.
2. **Anyone trying to learn AI Engine programming** by reading a real codebase. There aren't many of those. A well-instrumented, well-documented runtime for one real model is more pedagogically useful than a library of toy examples.
3. **People who want open-source, auditable, local-first NPU inference on Linux.** This is a small audience today, a larger one in a few years as NPUs proliferate and the "my audio doesn't leave this machine" story becomes a default expectation.

## The long view

If we're right that Parakeet fits AI Engine unusually well, and we're right that the abstractions in the ecosystem are underdeveloped, then the useful output of this project isn't just "Parakeet runs on my NPU." It's a demonstration that you can build a maintainable, performant, open runtime for one model with a small amount of infrastructure that doesn't require buying into a proprietary binary stack. That demonstration — if it works — is what other people can copy for the next model, and the next one, until the ecosystem has something resembling an open standard. That's the long shot. The short shot is just that Parakeet works on the NPU and we use it.
