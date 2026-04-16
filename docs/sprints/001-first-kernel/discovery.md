# Sprint 001: First Kernel — Discovery

## Sprint Goal

Get the first working `parakeet-aie` kernel (depthwise conv 1D) running on XDNA2 hardware on Arch Linux, validated against a CPU reference, with measured performance (OpStats).

## Why this sprint, why now

The project has extensive theory and planning docs (`docs/theory/`) but zero working code. The highest-risk unknown is not algorithmic — it's **"does the toolchain work on our hardware?"** This sprint retires that risk by running the simplest real operator end-to-end.

## Prior work (discovery already done)

| Doc | Key contribution to this sprint |
|---|---|
| `theory/foundations.md` | Three-layer framework; the six-step kernel design workflow (algorithm → stationarity → tiles → FIFOs → predict → measure) |
| `theory/parakeet-mapping.md` | Depthwise conv 1D identified as first kernel: 9 KB weights at INT8, pure pipeline, weight-stationary, single-tile viable |
| `theory/tooling-and-scheduling.md` | IRON is the only path; write monolithic scripts in Phase 0–1; Arch Linux compat unconfirmed |
| `research/phase-c-aie-reality/findings.md` | Hardware specs: 32 tiles, 64 KB SRAM, 64 MACs/cycle INT8, 22% utilization baseline, Peano compiler, no deadlock checker |
| `research/phase-e-tooling/findings.md` | mlir-aie v1.3.1 (March 2025), wheels for Python 3.10–3.14, kernel 6.17+ required, i8 arith.muli issue on AIE2P |

## Known risks

1. **mlir-aie on Arch Linux** — officially tested on Ubuntu 24.04 only. Pre-built wheels may have glibc/dependency issues. First thing to test.
2. **amdxdna driver on kernel 6.19** — in-tree since 6.14, but lemonade-server docs recommend amdxdna-dkms for 6.18/6.19 specifically. May need DKMS fallback.
3. **INT8 ops on AIE2P** — issue filed 2026-04-10 for arith.muli/arith.maxsi failures. Directly relevant to our INT8 depthwise conv. May need to work around or use BF16 fallback.
4. **No NPU hardware confirmed** — we haven't verified lspci shows an XDNA2 device on this machine.

## Target operator: Depthwise Conv 1D

From `theory/parakeet-mapping.md`:
- Algorithm: `out[t, c] = Σ_{k=0..8} weights[c, k] × in[t + k, c]` for C=1024 channels independently
- Stationarity: weight-stationary (9 × 1024 × 1 byte = 9 KB fits in one tile)
- Input: (375, 1024) INT8 audio features, streamed in chunks
- Output: (375, 1024) INT8 conv output
- Total MACs: 375 × 1024 × 9 = 3.5M
- ONNX op: ConvInteger (groups=1024)

## Model files

```
~/.local/share/ai.morphist.desktop/models/parakeet-tdt-0.6b-v2-int8/
├── encoder-model.int8.onnx      (652 MB, 5654 nodes, INT8 weights)
├── decoder_joint-model.int8.onnx (9 MB)
├── nemo128.onnx                 (140 KB, mel preprocessor)
├── config.json                  (features_size=128, subsampling_factor=8)
└── vocab.txt                    (1025 BPE tokens)
```

## Success criteria

1. mlir-aie installed and importable on Arch Linux
2. NPU device accessible (`/dev/accel/accel0` exists, dmesg clean)
3. A trivial IRON program (vector add) runs on the NPU and produces correct output
4. Depthwise conv 1D kernel runs on the NPU with INT8 data
5. Output matches CPU NumPy reference (bit-exact or within INT8 rounding tolerance)
6. OpStats collected: cycle count, DMA wait time, MAC utilization
7. Analytical prediction written BEFORE measurement; gap explained
