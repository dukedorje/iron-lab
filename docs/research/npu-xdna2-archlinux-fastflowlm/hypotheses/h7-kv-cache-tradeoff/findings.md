# H7 — XDNA2 LLM inference is bandwidth-bound in decode; KV cache doesn't fit in fast tiers and long-context throughput collapses

## Summary

**Partially correct but importantly mis-framed.** XDNA2 on-chip SRAM (4–12 MB total) is indeed far too small to hold any practical KV cache. However, **AMD explicitly routes decode to the iGPU, not the NPU** — so the "collapse" the hypothesis predicts does not occur on the NPU because the NPU is not used for decode at all. Furthermore, the KV cache degradation curve for 8B GQA models is shallow (1K→8K adds only ~5%), not a cliff. The real constraint is the 17–20 tok/s ceiling imposed by total LPDDR5X bandwidth shared across all compute units.

## Evidence

### 1. XDNA2 On-Chip Memory Architecture

- **XDNA gen1 (Phoenix)**: 64 KB local per tile; 512 KB per memory tile; total L2 = 2,560 KB (2.5 MB)
- **XDNA2 (Strix Point)**: confirmed L2 = **4,096 KB (4 MB)**. AMD: "1.6× more on-chip memory" vs gen1
- One source (emergentmind, citing AMD marketing) claims a separate 4 MB weight SRAM + 8 MB tile I/O buffer (~12 MB total) — not corroborated by primary AMD docs

**On-chip SRAM budget: 4 MB confirmed, possibly up to 12 MB. Orders of magnitude below any practical KV cache.**

### 2. KV Cache Size Math

Llama-3 8B GQA: 32 layers, 8 KV heads, 128 head_dim. Formula: `KV_bytes = 2 × layers × kv_heads × head_dim × seq_len × bytes/elem`

| Context | FP16 KV (MB) | Q4 KV (MB) | Fits in 4 MB? | Fits in 12 MB? |
|--------:|-------------:|-----------:|:-:|:-:|
|   1,024 |        128.0 |       32.0 | NO | NO |
|   2,048 |        256.0 |       64.0 | NO | NO |
|   4,096 |        512.0 |      128.0 | NO | NO |
|   8,192 |      1,024.0 |      256.0 | NO | NO |
|  32,768 |      4,096.0 |    1,024.0 | NO | NO |

**KV cache does not fit in XDNA2 SRAM at any practical context length.** Per-token footprint: 0.125 MB/token FP16, 0.03125 MB/token Q4.

### 3. AMD's Architectural Response: Decode Goes to iGPU, Not NPU

**This is the most important finding.** AMD explicitly partitions the workload:

> "The AMD NPU, delivering over 50 TOPS, is optimized for compute-intensive tasks, making it particularly effective for prompt processing during the **prefill phase**. Meanwhile, the iGPU offers the highest available bandwidth, making it well-suited for bandwidth-sensitive operations such as the **decode phase**."
> — AMD developer blog, 2025

hardware-corner.net corroborates on actual Ryzen AI 9 HX 370 hardware and explains the rationale: minimize Time To First Token using the NPU's 50+ TOPS for prompt processing, then hand off to the iGPU (wider DRAM interface) for bandwidth-bound decode.

**The NPU does not run decode in AMD's reference hybrid implementation.** The SRAM-vs-KV-cache mismatch is real; AMD's response is to not use the NPU for decode.

### 4. Measured Prefill vs Decode

DeepSeek-R1-Distill-Llama-8B INT4 on Ryzen AI 9 HX 370:

| Context | TTFT | Decode (t/s) | Derived prefill rate |
|---:|---:|---:|---:|
| 2,048 | 5.01 s | 17.6 | ~409 tok/s |
| 128 | 0.94 s | 20.7 | ~136 tok/s |

- **Prefill on NPU**: 136–409 tok/s (higher for longer prompts due to better NPU utilization)
- **Decode on iGPU**: 17–21 tok/s at 1–2K context — iGPU BW ceiling, not NPU limitation

Prefill >> decode asymmetry confirmed, exactly as hypothesis predicted — but NPU is the prefill unit, not decode.

### 5. KV Cache Degradation Curve (iGPU, LPDDR5X-8000, Llama-3 8B Q4)

| Context | KV Q4 (MB) | Total mem | BW-limited t/s | Δ vs 1K |
|--------:|-----------:|----------:|---------------:|--------:|
|   1,024 |       32.0 |   4.68 GB |       13.9 t/s | baseline |
|   2,048 |       64.0 |   4.71 GB |       13.8 t/s |   -0.7% |
|   4,096 |      128.0 |   4.78 GB |       13.6 t/s |   -2.0% |
|   8,192 |      256.0 |   4.90 GB |       13.3 t/s |   -4.5% |
|  32,768 |    1,024.0 |   5.65 GB |       11.5 t/s |  -17.1% |

**"Throughput collapse" does NOT occur for 8B GQA models.** GQA uses 8 KV heads vs 32 for MHA — KV cache is 4× smaller than naive math suggests. KV adds ~2% overhead at 4K, ~17% at 32K — a gradual slope, not a cliff.

The hypothesis would be more accurate for MHA models (4× larger KV cache per token) or FP16 (4× larger again).

### 6. Full Fusion 4K Limit: Static Compilation, Not Raw SRAM Overflow

AMD's RyzenAI stack distinguishes:
- **Full Fusion**: "best inference performance," max 4,096 total tokens
- **Token Fusion**: long context up to 16K

The 4,096 limit is **not** because KV cache fits in NPU SRAM at 4K (128 MB Q4 vs 4–12 MB SRAM). It is a **static ONNX compilation constraint** — the graph is compiled with fixed KV buffer shapes for maximal NPU dataflow scheduling. Token Fusion streams KV dynamically from DRAM at the cost of less aggressive optimization.

FastFlowLM claims contexts up to 256K. At that scale the 8B Q4 KV cache alone is ~8 GB — larger than the weights. No tok/s numbers published at large context.

## Confidence

**Level: medium-high**

Architectural facts (SRAM, prefill/decode split, KV math for GQA, 17–20 t/s decode) each corroborated by 2–3 independent sources. Degradation curve is analytically derived, not empirically measured at varying context — confidence medium. XDNA2 SRAM total has source-level ambiguity (4 vs 12 MB).

## Sources

- [1] https://en.wikipedia.org/wiki/AMD_XDNA
- [2] https://docs.kernel.org/accel/amdxdna/amdnpu.html — Strix Point L2 = 4096 KB
- [3] https://arxiv.org/html/2504.03083v1 — bare-metal XDNA gen1 paper
- [4] https://www.amd.com/en/developer/resources/technical-articles/2025/hybrid-npu-igpu-optimized-agent-on-amd-ryzen-ai-powered-pc-.html — explicit prefill/decode split
- [5] https://www.hardware-corner.net/amd-targets-faster-local-llms/ — DeepSeek-R1-8B TTFT/decode benchmark
- [6] https://www.emergentmind.com/topics/xdna2-ai-engine-aie — 4 MB weight + 8 MB buffer claim
- [7] https://lmcache.ai/kv_cache_calculator.html — KV formula
- [8] https://fastflowlm.com/ — FastFlowLM measurements, 256K context claim
- [9] https://ryzenai.docs.amd.com/en/latest/hybrid_oga.html — Full Fusion vs Token Fusion
- [10] https://www.amd.com/en/developer/resources/technical-articles/2025/rag-with-hybrid-llm-on-amd-ryzen-ai-processors.html — hybrid RAG article

## Open Questions

1. Does O(n) attention compute cost cause steeper real-world degradation than bandwidth model predicts at 32K+?
2. Effective iGPU BW allocation when NPU prefill is active simultaneously (contention)?
3. FastFlowLM 256K context — no published tok/s numbers at large context.
4. NPU-only decode tok/s — AMD routes to iGPU, so no benchmark exists.
5. Does Token Fusion (up to 16K) run decode on iGPU or NPU with DRAM-streaming KV?

## Sub-Hypotheses

- **h7a-igpu-bw-partition**: Effective iGPU bandwidth during simultaneous NPU prefill is degraded by contention; needs hw perf counter profiling.
- **h7b-attention-compute-cost**: For context > 16K, O(n) attention on iGPU becomes binding rather than bandwidth; needs 16K–256K benchmarks (none published).
