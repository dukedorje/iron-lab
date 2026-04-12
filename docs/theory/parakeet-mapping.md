# Parakeet Mapping: Operators, Shapes, and AIE Strategy

> The concrete operator inventory for `nvidia/parakeet-tdt-0.6b-v2` mapped to XDNA2 hardware. All shapes validated against the actual INT8 ONNX checkpoint at `~/.local/share/ai.morphist.desktop/models/parakeet-tdt-0.6b-v2-int8/`.
>
> This document applies the three-layer framework from [`foundations.md`](./foundations.md): for each operator, we specify the algorithm (layer 1), the stationarity and tiling priors (layer 2), and the DMA/FIFO implications (layer 3).

---

## The model is INT8. This changes everything.

The single most important fact from model validation: **the shipped ONNX checkpoint is already quantized to INT8 (UINT8 for weights, dynamic quantization for activations).** NVIDIA did the calibration. We don't need to choose a quantization strategy or worry about WER regression from quantization — that decision is made.

Consequences:

1. **All SRAM budget calculations use 1 byte/element**, not 2 (FP16) or 4 (FP32). This approximately doubles what fits in tile SRAM compared to Phase D's original FP16 estimates.
2. **INT8 is AIE's sweet spot**: 64 MACs/cycle per tile. We're running the hardware at its widest SIMD configuration.
3. **FFN weight streaming is halved**: 4 MB per matrix at INT8 vs 8 MB at FP16. Still requires streaming, but viable with partial memory-tile allocation.
4. **The activation quantization boundary is a design concern**: the ONNX graph has 223 DynamicQuantizeLinear nodes. On AIE, we fuse this — keep data in INT8 through the tile pipeline, quantize/dequantize only at operator boundaries.

---

## Confirmed architecture

Validated from ONNX model inspection (encoder-model.int8.onnx, decoder_joint-model.int8.onnx, nemo128.onnx, config.json, vocab.txt):

| Parameter | Value | Source |
|---|---|---|
| d_model | **1024** | Encoder output shape |
| n_layers | **24** | Derived: 120 LayerNorms ÷ 5/block; 96 Sigmoids ÷ 4/block |
| n_heads | **8** | From base config (head_dim = 128) |
| head_dim | **128** | d_model / n_heads |
| FFN hidden | **4096** | Weight shapes [4096, 1024] |
| conv_kernel_size | **9** | From base config |
| ff_expansion_factor | **4** | 4096 / 1024 |
| feat_in | **128** mel bins | config.json + input shape |
| subsampling_factor | **8** | config.json |
| vocab | **1025** BPE tokens | vocab.txt (1025 lines including `<unk>`) |
| TDT durations | **5** classes [0,1,2,3,4] | Decoder output dim 1030 = 1025 + 5 |
| Weight precision | **INT8 (UINT8)** | ONNX initializer dtypes |
| Decoder type | **2-layer LSTM**, hidden=640 | LSTM weight shapes [1, 640, 2560] |
| Joint network | encoder→640, decoder→640, output→1030 | Decoder ONNX initializers |

### Input shape pipeline

| Stage | Shape | Bytes (INT8) | Notes |
|---|---|---|---|
| Raw audio (30s, 16kHz) | (480000,) | 480 KB (f32) | CPU-side |
| Mel spectrogram | (1, 128, 3000) | 384 KB (f32) | CPU-side (nemo128.onnx, 34 nodes, STFT) |
| After 8× subsampling | (1, 1024, 375) | 384 KB | Transposed to (1, 375, 1024) for conformer |
| Conformer input | **(1, 375, 1024)** | **375 KB** | Fixed for all 24 layers |

**T=375** is the sequence length through the entire encoder. Attention score matrix: 8 heads × 375² × 1 byte = **1.1 MB at INT8**. Fits comfortably in memory tiles.

---

## Operator inventory

Each operator is annotated with the three-layer view: what it computes (algorithm), what stays and what streams (schedule), and what the DMA implications are (routing).

### Tier 0: CPU-side (not on NPU)

| Operator | Why CPU | Size |
|---|---|---|
| Mel spectrogram (nemo128.onnx) | STFT is irregular, 34 ONNX nodes, 140 KB model | Trivial |
| TDT decoder (decoder_joint-model.int8.onnx) | 2-layer LSTM, 9 MB, variable-length output | Small |
| Greedy decode | Control-flow-heavy, variable-length | Trivial |

These stay on CPU regardless. The decoder is 1.4% of total model weight.

### Tier 1: The showcase operator — Depthwise Conv 1D

This is the first kernel to implement and the best demonstration of AIE's architectural fit.

**Algorithm:** For each of 1024 channels independently, slide a 9-tap filter across T=375 frames.
```
out[t, c] = Σ_{k=0..8} weights[c, k] × in[t + k, c]
```

**Schedule:**
- **Stationarity: weight-stationary.** Weights = 9 × 1024 × 1 byte = **9 KB at INT8**. Fits in a single tile's 64 KB SRAM with 55 KB to spare.
- **Tile count: 1–4 tiles.** At 1 tile: all 1024 channels, stream 375 frames. At 4 tiles: 256 channels each, 4× throughput.
- **This is pure pipeline dataflow.** Audio frames stream in one side, conv output streams out the other. No reduction, no cross-tile communication, no weight reload.

**Routing:**
- Single ObjectFifo in → tile → ObjectFifo out, depth=2.
- Weights loaded once at kernel start, resident for entire inference.
- DMA is minimal — input/output only, no weight streaming.

**Why it's first:** validates the entire toolchain (IRON → compile → xclbin → run → verify) on the simplest possible real operator. Success here means the NPU works, the DMA works, and the ping-pong pipeline works. Everything harder builds on this.

| Property | Value |
|---|---|
| Weights | 9 KB (INT8) — fits in 1 tile |
| Input per frame | 1024 bytes |
| Output per frame | 1024 bytes |
| MACs per frame | 9 × 1024 = 9,216 |
| Total MACs (375 frames) | 3.5M |
| ONNX ops | ConvInteger (groups=1024) |
| AIE difficulty | **Easy** |

### Tier 2: The critical kernel — Dense GEMM

~70% of encoder compute. Used by Q/K/V projections, output projection, pointwise conv, and FFN.

**Algorithm:** Matrix multiply C = A × B where A is activations and B is weights.

**Two shape families:**

| Variant | A shape | B shape | B size (INT8) | Fits in tiles? |
|---|---|---|---|---|
| Attention projections (Q,K,V,O) | (375, 1024) | (1024, 1024) | **1 MB** | Yes — 16 tiles × 64 KB, or stream from memory tiles |
| FFN expand | (375, 1024) | (1024, 4096) | **4 MB** | Tight — equals total memory tile capacity |
| FFN contract | (375, 4096) | (4096, 1024) | **4 MB** | Same |
| Pointwise conv | (375, 1024) | (1024, 1024) | **1 MB** | Same as attention projections |

**Schedule:**
- **Stationarity: weight-stationary** for all variants. Load a weight tile into SRAM, stream activation rows through.
- **Tiling strategy for 1 MB attention weights:** partition into blocks of (128, 128) = 16 KB each. Each tile holds one block, processes all 375 activation rows against it. 64 blocks total → assign to tiles in rounds.
- **Tiling strategy for 4 MB FFN weights:** same blocking, but 256 blocks. Must reload weight blocks from DDR via memory tiles. This is where DMA double-buffering is critical.
- **Cascade accumulation:** tiles in the same row accumulate partial products via cascade stream (free). A row of 4 tiles computing partial products of a 4-way K-dimension split cascades to produce the final result at the chain end.

**Routing:**
- Input activations: broadcast from shim to all participating tiles via ObjectFifo (distribute pattern).
- Weight blocks: stream from DDR → memory tile → compute tiles, depth=2 for ping-pong.
- Output: collect from tile chain via join pattern or cascade terminal.
- For FFN: the DMA descriptor uses 4D strided addressing to extract weight blocks from the full matrix without reshape.

| Property | Value (attention variant) | Value (FFN variant) |
|---|---|---|
| Weight matrix | 1 MB | 4 MB |
| MACs total | 375 × 1024 × 1024 = 393M | 375 × 1024 × 4096 = 1.57B |
| Tiles (estimated) | 8–16 | 16–32 |
| DMA-bound? | Moderate | Yes — the bottleneck operator |
| ONNX ops | MatMulInteger | MatMulInteger |
| AIE difficulty | **Medium** | **Medium-Hard** |

### Tier 3: The exp() challenge — Softmax + SiLU

Both require sigmoid/exp approximation on INT8/BF16 hardware with no native transcendental instruction.

**Softmax algorithm:** For each row of attention scores:
```
out[i] = exp(in[i] - max(in)) / Σ_j exp(in[j] - max(in))
```

**SiLU algorithm:** Element-wise:
```
out[i] = in[i] × sigmoid(in[i]) = in[i] × (1 / (1 + exp(-in[i])))
```

**The shared problem:** exp() on AIE. Three approaches:

| Approach | Accuracy | Cycles/element | SRAM cost | Risk |
|---|---|---|---|---|
| Polynomial (4th-order minimax) | Good for |x| < 8 | ~8–12 cycles | None (registers only) | Overflow outside range |
| LUT (256-entry, 8-bit index) | Exact at grid points | ~3–4 cycles | 256 bytes per table | Interpolation error between entries |
| Hybrid (coarse LUT + linear interp) | Very good | ~5–7 cycles | 64–128 bytes | Modest complexity |

**Recommendation:** start with polynomial approximation (simplest, no SRAM allocation, good enough for INT8 precision where the input range is bounded anyway). Upgrade to hybrid LUT if accuracy testing shows WER regression.

**Schedule:** both are element-wise — no stationarity decision needed. Can fuse with the preceding operator (matmul → SiLU, or QK^T → softmax) to avoid materializing intermediates.

**MVP deferral:** both can run on CPU for the 2-kernel MVP. Move to NPU after GEMM and depthwise conv are solid.

| Property | Softmax | SiLU |
|---|---|---|
| Shape | (8, 375, 375) | (1, 375, 1024) or (1, 375, 4096) |
| Occurrences per block | 1 | 2–4 |
| ONNX ops | Separate exp/div/max | Sigmoid (×96 total in encoder) |
| AIE difficulty | **Medium** (exp approx) | **Medium** (same exp, but fusable) |

### Tier 4: Bandwidth-bound operators

**LayerNorm:** 120 instances in the encoder (5 per block × 24). Per-frame reduction over 1024 dims: compute mean, variance, normalize. Bandwidth-bound (reads 1024 bytes, writes 1024 bytes, does ~3K operations). Scale/bias parameters: 2 × 1024 × 1 byte = 2 KB — trivially fits in tile SRAM.

**Residual add:** Element-wise addition. Zero arithmetic intensity. Fuse with preceding operator in all cases — never a standalone kernel.

---

## The head-parallel vs layer-parallel question

For the attention block (Q/K/V projections → QK^T → softmax → Attn×V → output projection), we need a tile mapping strategy. Two candidates:

### Head-parallel: 8 heads across 8 tile groups

```
┌────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┐
│ Head 0 │ Head 1 │ Head 2 │ Head 3 │ Head 4 │ Head 5 │ Head 6 │ Head 7 │
│ Col 0  │ Col 1  │ Col 2  │ Col 3  │ Col 4  │ Col 5  │ Col 6  │ Col 7  │
│ 4 tiles│ 4 tiles│ 4 tiles│ 4 tiles│ 4 tiles│ 4 tiles│ 4 tiles│ 4 tiles│
└────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘
```

Each column (4 compute tiles + 1 memory tile) handles one head. All 8 heads run simultaneously.

**Pros:**
- Maps cleanly to the 8-column physical array (8 heads = 8 columns).
- Each head's data stays within one column — memory tile serves as local weight cache, cascade connects the 4 compute tiles.
- Maximum parallelism: all 32 tiles active during QK^T and Attn×V.
- Conceptually simple: each column is an independent mini-pipeline.

**Cons:**
- Q/K/V projections operate on full d_model=1024, not per-head. Must compute projections first (full-width GEMM), then distribute head slices to columns. The distribute step is a DMA fan-out.
- Each column only has 4 tiles × 64 KB = 256 KB compute SRAM + 512 KB memory tile for one head's data. Per-head QK^T score matrix = 375 × 375 × 1 byte = 140 KB. Fits, but tight with weight blocks also resident.
- Output projection (merge heads back to d_model=1024) requires a join across all 8 columns — DMA fan-in.

### Layer-parallel: pipeline attention stages through a tile chain

```
┌──────┐   ┌──────┐   ┌──────┐   ┌──────┐   ┌──────┐   ┌──────┐
│  Q   │──→│  K   │──→│ QK^T │──→│ soft │──→│ A×V  │──→│  O   │
│ proj │   │ proj │   │      │   │ max  │   │      │   │ proj │
│8tiles│   │8tiles│   │8tiles│   │4tiles│   │8tiles│   │4tiles│
└──────┘   └──────┘   └──────┘   └──────┘   └──────┘   └──────┘
```

Stages run in pipeline: when Q-proj finishes frame batch N, K-proj starts on batch N while Q-proj starts batch N+1.

**Pros:**
- Each stage has a dedicated tile group — no reuse contention.
- Pipeline throughput: once filled, one frame batch exits per stage-latency.
- Naturally handles the full-width Q/K/V projections without a distribute step.

**Cons:**
- Only one stage is "active" at any moment during the fill/drain phases. Utilization drops during pipeline startup and teardown.
- Requires more tiles total (~40 tiles for the pipeline, but we only have 32). Must either reduce per-stage tile count or time-multiplex stages.
- Harder to reason about FIFO depths between stages — each intermediate tensor must be buffered.

### Recommendation: head-parallel for v1

Head-parallel is simpler, maps to the physical array naturally, and achieves full tile utilization during the attention compute (QK^T, Attn×V). The DMA fan-out/fan-in for distribute/join is a layer-3 concern that can be optimized without changing the algorithm or schedule.

The layer-parallel approach is more sophisticated and potentially higher-throughput at steady state, but it requires more tiles than we have and is harder to debug. Revisit for v2 after head-parallel is working and profiled.

**Open question:** can we hybrid? Run Q/K/V projections on all 32 tiles (full-width GEMM), then switch to head-parallel for QK^T/softmax/Attn×V, then back to all-32 for output projection. This requires loading different xclbin configurations per stage, or a single xclbin with tile-reconfiguration between phases. Whether AIE supports intra-inference reconfiguration without a full xclbin reload is an open toolchain question.

---

## Implementation order

Revised from Phase D findings based on validated architecture and the "debug the toolchain first" principle:

| Phase | Kernel | Why now | Depends on |
|---|---|---|---|
| **0** | **Depthwise conv 1D** | Validates toolchain. Single-tile, weight-stationary, 9 KB weights. The "hello world" that's a real operator. | Nothing — first kernel |
| **0b** | **LayerNorm** | Validates DMA pipeline for bandwidth-bound ops. Simple reduction. | Phase 0 toolchain |
| **1** | **Dense GEMM (1024×1024)** | The critical kernel (70% of compute). Multi-tile, weight-stationary, cascade accumulation. Attention projection variant first. | Phase 0 infrastructure |
| **1b** | **Dense GEMM (FFN variant, 1024×4096)** | Weight streaming from DDR. The DMA-stress-test kernel. | Phase 1 GEMM |
| **2** | **Sigmoid / SiLU** | The exp() approximation spike. Standalone research, then fuse with GEMM. | Phase 1 GEMM (to fuse into) |
| **2b** | **Softmax** | Reuses sigmoid work. Enables full attention block. | Phase 2 sigmoid |
| **3** | **Full conformer block** | Wire all operators together: LayerNorm → Attention → LayerNorm → Conv → LayerNorm → FFN. First end-to-end block. | Phases 0–2b |
| **4** | **Full encoder (24 blocks)** | Chain 24 blocks. Optimize weight reload scheduling across layers. | Phase 3 |
| **5** | **Integration** | Rust crate, morphist API surface, streaming support. | Phase 4 |

### The 2-kernel MVP

After Phase 1: Dense GEMM + Depthwise Conv 1D on NPU, everything else on CPU. This demonstrates the NPU handling ~75% of encoder compute while deferring exp() approximation. Enough to measure real performance and validate the foundations.

---

## SRAM budget cheat sheet (INT8)

For quick reference when designing tile schedules:

| Data | Size at INT8 | Fits in 1 tile (64 KB)? | Fits in 1 memory tile (512 KB)? |
|---|---|---|---|
| Depthwise conv weights (k=9) | 9 KB | Yes (14% of budget) | Yes |
| LayerNorm scale + bias | 2 KB | Yes | Yes |
| Attention weight block (128×128) | 16 KB | Yes (25%) | Yes |
| Full attention weights (1024×1024) | 1 MB | No (16 tiles needed) | 2 memory tiles |
| FFN weight matrix (1024×4096) | 4 MB | No | All 8 memory tiles |
| One activation frame (1, 1024) | 1 KB | Yes | Yes |
| All activation frames (375, 1024) | 375 KB | No (6 tiles) | Yes |
| One head's QK^T scores (375×375) | 140 KB | No (3 tiles) | Yes |
| All heads' QK^T scores (8×375×375) | 1.1 MB | No | 2–3 memory tiles |
| Ping-pong buffer pair (32 KB each) | 64 KB | Exactly 1 tile | Yes |

---

## Model file locations

```
~/.local/share/ai.morphist.desktop/models/parakeet-tdt-0.6b-v2-int8/
├── config.json                  (97 B — model_type, features_size, subsampling_factor)
├── encoder-model.int8.onnx      (652 MB — the encoder, 5654 ONNX nodes, INT8 weights)
├── decoder_joint-model.int8.onnx (9 MB — 2-layer LSTM + joint network, INT8)
├── nemo128.onnx                 (140 KB — mel spectrogram preprocessor, STFT)
└── vocab.txt                    (9.4 KB — 1025 BPE tokens including <unk>)
```

ONNX op profile (encoder):
- MatMulInteger: 217 (quantized GEMMs — the dominant compute)
- ConvInteger: 77 (quantized convolutions)
- LayerNormalization: 120
- Sigmoid: 96 (SiLU activations)
- DynamicQuantizeLinear: 223 (activation requantization — fuse on AIE)
- MatMul: 72 (float — attention score scaling)
- Total: 5,654 nodes

---

## Open questions

1. **Intra-inference tile reconfiguration.** Can we switch tile assignments between attention phases (full-width GEMM for projections → head-parallel for QK^T → full-width for output projection) within a single xclbin, or does this require separate xclbin loads? This determines whether the hybrid head-parallel approach is viable.

2. **DynamicQuantizeLinear fusion strategy.** The ONNX graph requantizes activations between every integer op (223 instances). On AIE, we want to keep data in INT8 through the pipeline and only convert at operator boundaries. The operator trait design must account for this: does the Operator::run return INT8 or float? Where does dequantization live?

3. **INT8 attention score precision.** QK^T produces scores that go through softmax. If Q, K are INT8, the dot product is INT32 (accumulated). Softmax needs to operate on these INT32 scores (or dequantized float). The precision chain through attention is: INT8 → INT32 accumulate → float softmax → requantize → INT8 Attn×V. Each transition is a design decision.

4. **Exact subsampling conv architecture.** The ONNX graph has 77 ConvInteger ops total. Some are subsampling, some are per-block depthwise + pointwise. The exact subsampling structure (how many conv layers, what strides, what channel progression from 128 → 1024) should be traced from the ONNX graph before implementing it.

5. **n_heads confirmation.** n_heads=8 comes from the base config, not the 0.6B ONNX. With d_model=1024, alternatives are 8 heads × 128 dim or 16 heads × 64 dim. Can be resolved by examining Q/K/V reshape ops in the ONNX graph.
