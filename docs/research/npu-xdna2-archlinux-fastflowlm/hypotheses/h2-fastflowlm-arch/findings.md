# H2 — FastFlowLM is a thin wrapper over AMD's Ryzen AI ONNX Runtime (VitisAI EP), only running pre-compiled AMD-quantized ONNX models

## Summary

**Hypothesis REFUTED.** FastFlowLM is NOT a thin wrapper over AMD's VitisAI ONNX Execution Provider. It is a purpose-built, independent LLM runtime using low-level IRON+AIE-MLIR kernels to program AMD XDNA2 NPU tiles directly, bypassing the official VitisAI EP entirely. It does not consume pre-compiled AMD-quantized ONNX models; instead it uses HuggingFace-style checkpoint identifiers and handles model compilation/download internally. Critically for morphist integration, FastFlowLM **does expose an OpenAI-compatible HTTP API**, making it directly usable as a backend.

## Evidence

### Project Status and Maturity

- **Repo**: `https://github.com/FastFlowLM/FastFlowLM` — independent organization, not AMD-affiliated
- **Last commit**: April 2, 2026 — v0.9.38 release. Actively maintained, NOT abandonware.
- **Stars**: 1,100+, 70 forks
- **License**: Dual — MIT for orchestration/CLI; **proprietary closed binaries for NPU-accelerated kernels**, free for companies under $10M annual revenue
- **Maturity**: Community project with active release cadence. Not enterprise production-grade due to closed-binary kernels, but viable for integration.

### Architecture: Independent Stack, Not a VitisAI Wrapper

The GitHub README explicitly states the runtime uses **"low-level kernels optimized using the powerful IRON+AIE-MLIR"**. IRON (`github.com/Xilinx/mlir-aie`) is an AMD/Xilinx open-source MLIR-based compiler toolchain for programming AI Engine tiles at low level — the same underlying hardware substrate as VitisAI, but accessed **directly** rather than through the VitisAI Execution Provider or ONNX Runtime.

Evidence from the Docker build repository:
- Build deps: CMake, Ninja, Rust toolchain, Boost, FFmpeg, FFTW3 — **no ONNX Runtime, no VitisAI Python wheel anywhere**
- XRT built from source (`amd/xdna-driver`)
- Hardware access via `/dev/accel/accel0` device node directly
- AMD's official `onnxruntime_providers_ryzenai.so` is explicitly noted as **missing/broken on Linux**; FastFlowLM works around this entirely

Lemonade SDK integration confirms FastFlowLM is invoked as a **subprocess** (`flm serve`) with HTTP proxying — self-contained binary, not a Python ONNX Runtime session wrapper.

### Model Format: Not Pre-compiled AMD ONNX

FastFlowLM uses **HuggingFace-style checkpoint identifiers**:
- `flm pull gemma3:4b`, `flm pull llama3.2:1b`, `flm pull gpt-oss-20b`
- Quantization format: **Q4_1** (4-bit with bias), GGUF-lineage, **not** AMD's AWQ INT4 ONNX format

### Confirmed Models (with benchmarks)

| Model | Tokens/sec | Source |
|---|---|---|
| Llama 3.2 1B (Q4_1) | 66 tok/s | fastflowlm.com |
| Llama 3.2 3B | 28 tok/s | fastflowlm.com |
| GPT-OSS-20B | 18–19 tok/s | fastflowlm.com + Framework forum user John_Scott1 |
| Gemma3 4B Vision | ~2s/image | fastflowlm.com |
| Qwen3-4B-Thinking-2507 | n/r | GitHub README |
| DeepSeek-R1 | n/r | fastflowlm.com |
| OpenAI Whisper (tiny/small/base) | n/r | fastflowlm.com |
| LFM2 1.2B | n/r | Lemonade SDK docs |

All run at under 2W combined CPU+NPU per official site.

### OpenAI-Compatible API

FastFlowLM provides **CLI, REST, and OpenAI-compatible API** via `flm serve`. Directly usable as a morphist backend without translation shim.

### AMD RyzenAI-SW: Not a Viable Linux Path

- Latest public release: **RAI 1.7.1** (March 27, 2024) — over two years old
- AMD: "RyzenAI SW 1.4 does not allow running models on Linux just yet" (compile-only on Linux, run on Windows)
- May 2025: AMD announced "preview Linux runtime stack" on Early Access Secure Site (requires application)
- VitisAI EP on Linux fails with: missing `voe` Python wheel, C++ ABI segfaults, config parser crashes
- Issue #341 (amd/RyzenAI-SW) open with no official AMD resolution

### FastFlowLM vs RyzenAI-SW Comparison

| Dimension | FastFlowLM | AMD RyzenAI-SW |
|---|---|---|
| Linux support | Yes (production) | No (Early Access only) |
| Model format | HF checkpoints / Q4_1 | Pre-compiled ONNX (INT4 AWQ) |
| Runtime | Custom IRON+AIE-MLIR kernels | VitisAI EP + ONNX Runtime |
| API | OpenAI-compatible HTTP | None (library integration) |
| Quantization | Internal (on-pull) | Olive/Quark (external) |
| Actively maintained for Linux | Yes | No |

FastFlowLM does NOT import or depend on any RyzenAI-SW Python packages.

## Confidence

**Level: high**

Three independent sources converge: (1) FastFlowLM README explicitly names IRON+AIE-MLIR; (2) Docker build repo shows no ONNX Runtime or VitisAI deps, only XRT + direct device access; (3) AMD RyzenAI-SW issue tracker confirms VitisAI EP is non-functional on Linux yet FastFlowLM demonstrably works.

## Sources

- [1] https://github.com/FastFlowLM/FastFlowLM — v0.9.38, 1.1k stars, dual-license
- [2] https://github.com/hpenedones/fastflowlm-docker — no ONNX Runtime dependency
- [3] https://deepwiki.com/lemonade-sdk/lemonade/6.3-fastflowlm-backend
- [4] https://fastflowlm.com/ — model list, benchmarks, <2W power
- [5] https://github.com/amd/RyzenAI-SW/issues/341 — VitisAI EP broken on Linux
- [6] https://github.com/amd/RyzenAI-SW/issues/178 — RyzenAI 1.4 Linux not supported
- [7] https://community.frame.work/t/guide-use-npu-xdna2-with-arch-linux-and-fastflowlm/80879
- [8] https://github.com/Xilinx/mlir-aie — IRON compiler toolchain
- [9] https://github.com/amd/RyzenAI-SW/releases — RAI 1.7.1, March 27 2024

## Open Questions

1. Whether `flm pull` downloads pre-compiled NPU binaries from a FastFlowLM server or compiles on-device. (14–16 MB runtime suggests pre-compiled download.)
2. Arbitrary HuggingFace model support vs curated registry only.
3. Closed kernel binary supply-chain trust question for production deployment.
4. Status of AMD's Early Access Linux runtime by April 2026 — unknown.
5. XDNA1 (Phoenix/Hawk Point, Ryzen 7000) is UNSUPPORTED by FastFlowLM — XDNA2 only.
6. Streaming SSE / model name mapping / auth compatibility with morphist adapter — not verified.

## Sub-Hypotheses

- **h2a-fastflowlm-model-pipeline**: `flm pull` downloads pre-compiled binaries from a FastFlowLM-operated artifact registry (inferred from 14–16 MB runtime size, not confirmed).
- **h2b-amd-linux-early-access**: AMD's Early Access Linux VitisAI runtime may have matured between May 2025 and April 2026; gated behind registration wall.
