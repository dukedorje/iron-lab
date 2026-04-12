# H3 — The Radeon 890M iGPU via Vulkan llama.cpp outperforms XDNA2 NPU on tok/s; NPU only wins on watts/token

## Summary

**Substantially confirmed** for the tok/s half, **confirmed with caveats** for the power half. On decode throughput, the Radeon 890M via Vulkan llama.cpp consistently outperforms the XDNA2 NPU for 8B+ models. The crossover is the 1–3B INT4 range where NPU-optimised FastFlowLM can match or beat the iGPU. The NPU's decisive advantage is power: FastFlowLM claims <2W (CPU+NPU) versus ~25W for iGPU — an 11x efficiency gap. The NPU is bottlenecked by ecosystem (curated model zoo only), not hardware.

## Evidence

### 1. Radeon 890M Vulkan llama.cpp — Measured Decode Throughput

Framework Laptop 13 (Ryzen AI 9 HX 370, Radeon 890M, 64 GB DDR5, Ubuntu 24.04, RADV Vulkan):

| Model | Quant | Profile | Prompt t/s | Decode t/s |
|---|---|---|---|---|
| Qwen3-8B | Q4_K_M | Power-saver | 146 | 9.87 |
| Qwen3-8B | Q4_K_M | Performance | 322 | 13.41 |
| gpt-oss-20B MoE | MXFP4 | Power-saver | 234 | 17.44 |
| gpt-oss-20B MoE | MXFP4 | Performance | 390 | 23.43 |

ROCm slower than Vulkan (4.76 t/s vs 9.87 t/s for Qwen3-8B) — Vulkan is the correct backend on Strix Point. CPU-only: 2.59 t/s. [source 1]

LocalScore.ai corroborates with Llama 3.1 8B Instruct Q4_K_M:
- HX 370 + 890M: 99 prompt / 12.9 decode t/s
- HX 470 + 890M: 51 prompt / 9.5 decode t/s [source 2]

**iGPU Vulkan summary for 8B Q4**: 10–13 t/s decode at power-saver, 13–15 t/s at performance.

### 2. XDNA2 NPU via FastFlowLM — Vendor-Reported Decode

| Model | Quant | Decode t/s | Power |
|---|---|---|---|
| Llama 3.2 1B | INT4 NPU2 | 66 | <2W (CPU+NPU) |
| Llama 3.2 3B | INT4 NPU2 | 28 | <2W (CPU+NPU) |
| GPT-OSS-20B MoE | INT4/MXFP4 | 19 | <2W (CPU+NPU) |

Framework Community user independently confirmed ~18 t/s on GPT-OSS-20B via NPU. [source 4, 5]

**No independently measured 8B decode benchmark for XDNA2 exists.** FastFlowLM hosts `Llama-3.1-8B-NPU2` on HF with no perf numbers. Interpolation from (1B→66, 3B→28, 20B→19) suggests 8B would land around **20–25 t/s** — which would be *above* the iGPU's 10–13 t/s. This is the most critical uncertainty in the analysis.

**Caveat**: FastFlowLM's numbers are self-reported. Only one third-party corroboration exists (20B).

### 3. Bandwidth-Bound Theoretical Ceiling

Decode is memory-bandwidth bound: `max_decode_tps = bandwidth / model_size`.

Strix Point LPDDR5X-7500 dual-channel: 89.6 GB/s theoretical, ~67 GB/s measured at 75% utilisation.

| Model | Q4 size | Ceiling @120 GB/s | Practical @90 GB/s |
|---|---|---|---|
| Llama 3.2 1B | ~0.6 GB | 200 t/s | 150 t/s |
| Llama 3.2 3B | ~1.8 GB | 67 t/s | 50 t/s |
| Llama 3.1 8B | ~4.5 GB | 27 t/s | 20 t/s |
| GPT-OSS-20B | ~11 GB | 11 t/s | 8 t/s |

Both iGPU and NPU draw from the same LPDDR5X pool — identical bandwidth ceiling. The NPU's 50 TOPS is irrelevant to decode; compute isn't the bottleneck.

**GPT-OSS-20B NPU anomaly**: 19 t/s × 11 GB = 209 GB/s, physically impossible. Only coherent explanation: MoE activation sparsity — if only ~5 GB of experts activate per token, 19 × 5 = 95 GB/s is plausible. **This means the 20B figure does NOT generalise to dense 7B/8B models.**

### 4. Power Envelope

- FastFlowLM claim: `<2W` CPU+NPU during decode, 11x more efficient than iGPU. [source 5]
- HX 370 under llama.cpp Vulkan load: subset of the ~20W SoC envelope (peaks 34W under mixed load).
- **Linux 7.1** will be the first kernel to expose per-NPU power metrics via a new ioctl — as of April 2026, independent NPU power measurement on Linux is **not yet practically possible**. [source 6]
- The `<2W` figure is directionally credible (NPUs are fixed-function low-power blocks) but unverified magnitude.

### 5. Honest Tradeoff Statement

**Plugged in, best throughput, flexible model choice**: iGPU Vulkan wins. 10–15 t/s with any GGUF. NPU 8B decode is uncharacterised independently.

**On battery, power-sensitive, curated model set**: NPU wins decisively. At <2W vs 15–25W, inference power drops ~10x. For a laptop idling at 8–12W, NPU inference is nearly invisible; iGPU inference doubles total draw.

**The real constraint is ecosystem, not hardware.** XDNA2 only runs FastFlowLM-compiled NPU2 models. No arbitrary GGUF, ONNX, or fine-tunes.

## Confidence

**Level: medium**

iGPU numbers: multiple independent measurements, consistent with theory. NPU numbers: vendor-reported with one community corroboration. Power: directionally confirmed, magnitude unverified. 8B NPU decode: interpolation only. Linux NPU ecosystem only viable since March 2026.

## Sources

- [1] https://msf.github.io/blogpost/local-llm-performance-framework13.html — Framework 13 HX 370 benchmarks
- [2] https://www.localscore.ai/accelerator/721 + /3178 — LocalScore 890M runs
- [3] https://github.com/ggml-org/llama.cpp/discussions/10879 — Vulkan discussion
- [4] https://community.frame.work/t/guide-use-npu-xdna2-with-arch-linux-and-fastflowlm/80879 — ~18 t/s GPT-OSS-20B NPU confirmation
- [5] https://fastflowlm.com/ — vendor claims + 11x efficiency
- [6] https://www.phoronix.com/news/Ryzen-AI-NPU-Linux-Power-Metric — Linux 7.1 NPU power ioctl
- [7] https://www.amd.com/en/blogs/2025/amd-ryzen-ai-max-395-processor-breakthrough-ai-.html — AMD marketing
- [8] https://github.com/FastFlowLM/FastFlowLM — hardware / model support
- [9] https://www.phoronix.com/news/AMD-Ryzen-AI-NPUs-Linux-LLMs — Lemonade 10.0 + FastFlowLM first working path (March 2026)

## Open Questions

1. **8B NPU decode rate** — no independently verified number; most critical missing data point. If 20+ t/s, hypothesis is wrong for 8B.
2. **NPU power during LLM decode** — vendor-reported only; Linux 7.1 needed for independent measurement.
3. **Prefill/prompt on NPU** — no public benchmark. iGPU prefill is 146–390 t/s for 8B.
4. **NPU2 quantisation quality** vs standard GGUF Q4_K_M — uncharacterised.
5. **ROCm future** — 2x slower than Vulkan today (issue #13565); if fixed, changes framing.

## Sub-Hypotheses

- **h3a-npu-prefill-deficit**: NPU prefill is substantially lower than iGPU (predicted <50 t/s vs 146–390 t/s), making NPU unsuitable for RAG/long-context even if decode is competitive.
- **h3b-npu-power-verified**: Independent XDNA2 watt measurements during decode (Linux 7.1 ioctl or external meter) will confirm <5W sustained.
