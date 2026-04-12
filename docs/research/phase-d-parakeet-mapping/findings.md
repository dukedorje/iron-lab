# Phase D — Parakeet Operator Inventory and AIE Mapping Priors

> Target model: `nvidia/parakeet-tdt-0.6b-v2` (~600M params, FastConformer encoder + TDT decoder).
> All shapes assume batch=1, 30-second mono audio at 16 kHz.

## Model hyperparameters

**Confirmed from NeMo config (base FastConformer-TDT):**
- `feat_in`: 128 mel bins
- `subsampling`: depthwise striding, factor 8
- `conv_kernel_size`: 9
- `ff_expansion_factor`: 4
- `n_heads`: 8
- `pred_hidden` / `joint_hidden`: 640
- `tdt_durations`: [0, 1, 2, 3, 4] (5 classes)
- Tokenizer: SentencePiece, ~1024 BPE vocab

**Estimated for the 0.6B variant** (scaled up from the base config, flagged with ~):
- `d_model`: ~1024 (base is 512; 0.6B requires ~4× more params per layer)
- `n_layers`: ~24 (standard NeMo scaling for 0.6B FastConformer)
- `head_dim`: ~128 (d_model / n_heads)
- `FFN hidden`: ~4096 (d_model × ff_expansion_factor)

**These estimates should be verified** against the actual model checkpoint or NeMo's model zoo config. The shapes below use d_model=1024, n_layers=24.

Sources: [HuggingFace model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), [NeMo base config YAML](https://github.com/NVIDIA/NeMo/blob/main/examples/asr/conf/fastconformer/hybrid_transducer_ctc/fastconformer_hybrid_tdt_ctc_bpe.yaml), [NeMo ASR docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html)

## Input shape derivation

| Stage | Shape | Notes |
|---|---|---|
| Raw audio | (480000,) | 30s × 16000 Hz |
| Mel spectrogram | (1, 3000, 128) | 10ms hop, 25ms window, 128 bins |
| After 8× subsampling | (1, 375, 1024) | T=375, d_model=1024 |
| Conformer input | (1, 375, 1024) | Fixed for all 24 layers |

T=375 is the sequence length that all encoder operators see. This is small enough that attention's O(T²) cost is manageable: 375² = 140,625 — well within SRAM budgets for the score matrix.

---

## Operator inventory

### Pre-encoder (likely CPU-side)

| # | Operator | Role | Shape | Arith intensity | Stationarity | AIE difficulty | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **Mel spectrogram** | Audio → mel features | (480000,) → (1, 3000, 128) | Low (FFT) | n/a | **CPU** | FFT is irregular, not a good NPU target. Keep on CPU. |

### Subsampling (encoder entry)

| # | Operator | Role | Shape | Arith intensity | Stationarity | AIE difficulty | Notes |
|---|---|---|---|---|---|---|---|
| 2 | **Depthwise strided conv** | 8× time reduction | (1, 3000, 128) → (1, 375, 1024) | Medium | Weight-stationary | Medium | Multiple conv layers with stride 2. Kernels are small; weights fit easily in tile SRAM. Non-trivial because of the stride pattern across DMA. |
| 3 | **Linear projection** | Project to d_model | (1, 375, 128→1024) | High (GEMM) | Weight-stationary | Easy | Standard matmul: (375, 128) × (128, 1024). Weights: 128 KB at FP16. |

### Per conformer block (×24)

| # | Operator | Role | Shape | Arith intensity | Stationarity | AIE difficulty | Notes |
|---|---|---|---|---|---|---|---|
| 4 | **LayerNorm** | Normalize | (1, 375, 1024) → same | Low (reduction + scale) | n/a (element-wise) | Easy | Per-frame: mean, variance over 1024 dims. Two passes or Welford online. Bandwidth-bound, not compute-bound. |
| 5 | **Q/K/V projections** | Attention input | (375, 1024) × (1024, 1024) → (375, 1024) ×3 | High (GEMM) | Weight-stationary | Easy–Medium | Three matmuls, each 375×1024 × 1024×1024. Weights: 3 × 2 MB at FP16 = 6 MB total — exceeds single tile SRAM. Must tile across multiple tiles or stream weights. |
| 6 | **QK^T** | Attention scores | (8, 375, 128) × (8, 128, 375) → (8, 375, 375) | High (batched GEMM) | Output-stationary | Medium | 8 independent heads. Per-head: 375×128 × 128×375 = ~36M MACs. Score matrix: 8 × 375² × 2B = 2.25 MB at FP16. Fits in memory tiles. |
| 7 | **Softmax** | Normalize scores | (8, 375, 375) → same | Low (exp + reduction) | n/a | Medium | Per-row: max, subtract, exp, sum, divide. The exp() is the hard part on AIE — no native exp instruction. Must use lookup table or polynomial approximation. |
| 8 | **Attention × V** | Weighted values | (8, 375, 375) × (8, 375, 128) → (8, 375, 128) | High (batched GEMM) | Output-stationary | Medium | Same structure as QK^T but transposed. |
| 9 | **Output projection** | Merge heads | (375, 1024) × (1024, 1024) → (375, 1024) | High (GEMM) | Weight-stationary | Easy–Medium | Same as Q/K/V but single matrix. |
| 10 | **Depthwise conv 1D** | Local context | (1, 375, 1024), kernel=9 | Medium | Weight-stationary | **Easy** | Groups=1024 (each channel independently). Weights: 9 × 1024 × 2B = 18 KB at FP16 — fits in ONE tile's SRAM. **Best NPU operator.** Slide window across T=375, accumulate 9 taps. Pure pipeline dataflow. |
| 11 | **Pointwise conv (1×1)** | Channel mixing | (375, 1024) × (1024, 1024) → (375, 1024) ×2 | High (GEMM) | Weight-stationary | Easy–Medium | Two pointwise convs sandwich the depthwise. Standard matmul. |
| 12 | **SiLU / Swish** | Activation | (1, 375, 1024) → same | Low (sigmoid + mul) | n/a | Easy–Medium | `x * sigmoid(x)`. Sigmoid needs exp() — same lookup/polynomial issue as softmax. Can fuse with preceding matmul. |
| 13 | **FFN layer 1** | Expand | (375, 1024) × (1024, 4096) → (375, 4096) | High (GEMM) | Weight-stationary | Medium | Weights: 1024 × 4096 × 2B = 8 MB at FP16. Does NOT fit in memory tiles (8 × 512 KB = 4 MB). Must stream weights from DDR in blocks. |
| 14 | **FFN layer 2** | Contract | (375, 4096) × (4096, 1024) → (375, 1024) | High (GEMM) | Weight-stationary | Medium | Same size as FFN layer 1, same streaming constraint. |
| 15 | **Residual add** | Skip connection | (1, 375, 1024) + (1, 375, 1024) | Trivial | n/a | Trivial | Element-wise add. Fuse with preceding operator. |

### TDT decoder

| # | Operator | Role | Shape | Arith intensity | Stationarity | AIE difficulty | Notes |
|---|---|---|---|---|---|---|---|
| 16 | **Prediction network** | Decoder state | (1, U, 640) | Medium (LSTM or linear) | Weight-stationary | Medium | U = output tokens so far. For 30s audio, U ≈ 50–150 tokens. Small. |
| 17 | **Joint network** | Encoder + decoder fusion | (T, 1024) + (U, 640) → (T×U, 640) → (T×U, ~1024) | Medium | Output-stationary | Medium | T×U can be large in theory but TDT's duration prediction collapses it. In practice this is computed incrementally. |
| 18 | **Duration head** | Predict durations | (T×U, 640) → (T×U, 5) | Low (linear) | n/a | Easy | Tiny linear layer. 640 × 5 = 3200 params. |
| 19 | **Greedy decode** | Token selection | argmax + duration collapse | Trivial | n/a | **CPU** | Control-flow-heavy, variable-length. Keep on CPU. |

---

## Executive summary

### 1. Total distinct kernel types needed

**~12 distinct kernels** to cover the full pipeline:

1. Depthwise strided conv (subsampling)
2. Dense GEMM (Q/K/V projections, output projection, pointwise conv, FFN, joint network)
3. Batched small GEMM (QK^T, Attention×V)
4. LayerNorm
5. Softmax (with exp approximation)
6. SiLU/Swish activation (with sigmoid approximation)
7. Depthwise conv 1D (conformer conv module)
8. Residual add (trivially fusable)
9. Linear projection (small, for subsampling and decoder)
10. Prediction network (LSTM or linear, decoder-side)
11. Joint network fusion
12. Duration head (tiny linear)

Many of these share the same underlying kernel (GEMM) with different shapes, so the true "distinct kernel implementation" count is closer to **7–8**.

### 2. Top 5 most critical operators (implement first)

1. **Dense GEMM** — used by Q/K/V projections, output projection, pointwise conv (×2), FFN (×2), joint network. Covers ~70% of encoder compute. Getting GEMM right at shape (375, 1024) × (1024, 1024) is the single most important kernel.
2. **Depthwise conv 1D** (kernel=9, groups=1024) — the operator where AIE has the strongest architectural advantage. Pure pipeline dataflow, weights fit in one tile. This should be the *first* kernel written because it's the easiest win and the best demo of AIE's strengths.
3. **Softmax** — required for attention. The challenge is exp() approximation on AIE's integer/bf16 units without native transcendental support.
4. **LayerNorm** — used 4–6 times per conformer block (×24 blocks). Simple but bandwidth-bound. Good early kernel for validating the DMA pipeline.
5. **SiLU activation** — required for the conv module and possibly FFN. Same exp() challenge as softmax; ideally share the approximation implementation.

### 3. Known-hard operators on AIE

- **Softmax and SiLU**: both require exp(), which AIE has no native instruction for. Must use a polynomial approximation (e.g., 4th-order minimax on [-8, 0] for sigmoid) or a lookup table in tile SRAM. Accuracy vs speed tradeoff is non-trivial and may affect WER.
- **FFN weight streaming**: at 8 MB per layer (FP16), FFN weights exceed total memory-tile capacity (4 MB). Must stream from DDR in blocks, which means the DMA pipeline must be carefully overlapped with compute. This is the operator where the 22% MAC utilization warning from Phase C most applies.
- **QK^T / Attention×V batched GEMM**: the per-head matrices are small (375×128), which means individual tiles may be underutilized. Mapping 8 heads across tiles efficiently requires careful partitioning — too few tiles per head wastes SIMD width, too many tiles per head wastes DMA overhead.

### 4. Minimum viable kernel set for offline 30s transcription

To transcribe a single offline 30-second audio clip end to end:

| Kernel | Required? | Can substitute CPU? |
|---|---|---|
| Mel spectrogram | No (CPU) | Yes — keep on CPU |
| Dense GEMM | **Yes** | Technically yes but defeats the purpose |
| Depthwise conv 1D | **Yes** | Yes but this is AIE's best op |
| LayerNorm | **Yes** | Could run on CPU at ~2× latency cost |
| Softmax | **Yes** | Could run on CPU |
| SiLU | **Yes** | Could run on CPU |
| Depthwise strided conv | **Yes** | Could run on CPU |
| Residual add | Fuse or CPU | Trivial either way |
| TDT decoder | Marginal | Yes — small enough for CPU |
| Greedy decode | No (CPU) | Yes — keep on CPU |

**Minimum NPU kernel set**: Dense GEMM + Depthwise conv 1D + LayerNorm + Softmax + SiLU = **5 kernels**.

This covers the entire encoder hot path. The TDT decoder is small enough to run on CPU without meaningfully impacting latency. Mel spectrogram and greedy decode are CPU-side regardless.

**Absolute minimum (MVP demo)**: Dense GEMM + Depthwise conv 1D = **2 kernels**. Run LayerNorm, softmax, and SiLU on CPU. This would still demonstrate the NPU doing the heavy lifting (GEMM is 70% of compute, depthwise conv is the showcase op) while deferring the exp() approximation problem.

### 5. Open architectural questions

1. **Weight precision.** The model is trained in FP32/FP16. AIE2P has strong INT8/BF16 support but Phase C flagged FP16 as unconfirmed. Do we quantize to BF16 (native, confirmed) or INT8 (faster, needs calibration and may affect WER)? This is the first decision that needs empirical validation.

2. **FFN weight streaming strategy.** 8 MB of FFN weights per layer × 24 layers = 192 MB total. Even for a single layer, weights don't fit in memory tiles. Options: (a) stream from DDR in blocks with DMA double-buffering, (b) keep only the current layer's weights in DDR and swap between layers, (c) quantize to INT8 to halve the size. Each has different latency/accuracy tradeoffs.

3. **exp() approximation.** Softmax and SiLU both need exp(). Options: (a) polynomial approximation (minimax, Padé), (b) lookup table in tile SRAM, (c) hybrid (coarse LUT + linear interpolation). Choice affects both accuracy (WER impact) and performance (cycles per element). This should be a standalone research spike before building the full attention kernel.

4. **Streaming vs offline.** Offline: process all 375 frames at once. Streaming: process chunks of ~40–80 frames with cached convolution state between chunks. The streaming path needs stateful depthwise conv (carry over kernel_size-1 frames between chunks) and bounded-context attention (attend to current chunk + cached previous chunk). This is a Phase 5+ concern but affects the operator trait design now.

5. **Head-parallel vs layer-parallel.** For attention: map 8 heads across 8 tile groups (head-parallel), or pipeline Q→K→V→QK^T→softmax→AV through a tile chain (layer-parallel)? Head-parallel has better utilization but higher DMA fan-out; layer-parallel pipelines cleanly but only uses 1/8 of available tiles for QK^T.

6. **Subsampling conv architecture.** The NeMo config says "depthwise striding, factor 8" but doesn't fully specify the conv stack. Is it 3 layers of stride-2 convs? 1 layer of stride-8? The exact architecture determines whether subsampling fits on NPU or is better left to CPU (it runs once per utterance, so latency is less critical).

---

## Parameter budget sanity check

| Component | Estimated params | % of 600M |
|---|---|---|
| Subsampling convs + projection | ~2M | 0.3% |
| 24 × Conformer block | ~24 × 24M = 576M | 96% |
| TDT prediction network | ~5M | 0.8% |
| TDT joint network + heads | ~3M | 0.5% |
| Embeddings + misc | ~14M | 2.3% |
| **Total** | **~600M** | 100% |

The encoder dominates. Optimizing the 24 conformer blocks IS optimizing Parakeet.

Within each conformer block (~24M params):
- Q/K/V + output projection: 4 × 1024² = 4.2M (17%)
- Pointwise convs (×2): 2 × 1024² = 2.1M (9%)
- Depthwise conv: 9 × 1024 = 9K (<0.1%)
- FFN: 2 × 1024 × 4096 = 8.4M (35%)
- LayerNorm (×4): 4 × 2 × 1024 = 8K (<0.1%)

**FFN + attention projections = 52% of each block's params.** Dense GEMM is the critical kernel.

---

## Sources

- [1] https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2 — model card, confirmed 600M params, FastConformer-TDT architecture
- [2] https://github.com/NVIDIA/NeMo/blob/main/examples/asr/conf/fastconformer/hybrid_transducer_ctc/fastconformer_hybrid_tdt_ctc_bpe.yaml — base config: d_model=512, n_layers=17, n_heads=8, conv_kernel=9, FFN=4×, joint=640, feat_in=128
- [3] https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html — FastConformer architecture description
- [4] `/home/dorje/work/AI/parakeet-aie/docs/research/phase-c-aie-reality/findings.md` — AIE2P tile specs: 32 tiles, 64 KB SRAM each, 512 KB memory tiles, 64 MACs/cycle INT16
- [5] https://en.wikipedia.org/wiki/Conformer_(machine_learning) — Conformer architecture overview
- [6] Rekesh et al., "Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition" — accessed via NeMo docs references

## Caveats

- **d_model=1024 and n_layers=24 are estimates** for the 0.6B variant. The base config (d_model=512, n_layers=17) produces ~100M params, not 600M. The actual 0.6B config should be extracted from the model checkpoint or NeMo's model zoo. All shapes scale linearly with d_model and n_layers.
- **Arithmetic intensity ratings are qualitative.** Precise FLOP counts and bytes-moved calculations should be done per-kernel during Phase 1 implementation.
- **Stationarity predictions are priors, not commitments.** Actual choice depends on tile SRAM budget, DMA bandwidth measurements, and the specific tiling strategy chosen. These predictions should be validated during kernel development.
