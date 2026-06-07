# parakeet-aie

An open-source runtime for **NVIDIA Parakeet ASR models** on **AMD AI Engine** NPUs (the hardware behind Ryzen AI XDNA2 and Versal parts).

> **Status:** Design & research phase. No working code yet. This repository currently contains only vision, architecture, and research artifacts. See `docs/roadmap.md` for the plan.

## What this is

- A from-scratch, permissively-licensed runtime for running NVIDIA's Parakeet TDT family of ASR models on AMD's AI Engine tile arrays
- Built on the open-source [`mlir-aie`](https://github.com/Xilinx/mlir-aie) / IRON toolchain — **no proprietary closed kernels**
- **Instrumentation-first**: every kernel ships with microbenchmarks, cycle counts, and DMA traces as part of its contract
- Eventually a backend for local-first AI applications that need always-warm, low-power ASR

## What this isn't

- Not an LLM inference engine — [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) already does that well, and competing with it is not the goal
- Not a general ML compiler — this is specific to Parakeet-family models on AI Engine hardware
- Not production ready — it doesn't even exist yet

## Why

Parakeet is a small (~600M params), convolution-heavy, streaming-native ASR model with **no autoregressive KV cache**. Those properties make it an almost ideal match for AI Engine's dataflow-first architecture, where convolutions map cleanly to tile pipelines and the KV-cache-vs-SRAM problem that defeats LLM decode simply doesn't exist.

As of April 2026, **nobody ships an open Parakeet runtime for any NPU**. AMD's official Linux software stack is in "early access" limbo; the one working NPU LLM runtime (FastFlowLM) is a curated model zoo with proprietary kernels and no SDK for adding new models. The gap is worth filling, and Parakeet is the right vehicle because the architecture fit is near-perfect.

See `docs/vision.md` for the long version.

## Quick map

| Directory | Purpose |
|---|---|
| `docs/vision.md` | Why this project exists and what success looks like |
| `docs/architecture.md` | Planned layer cake, abstractions, escape hatches |
| `docs/aie-programming-model.md` | Primer on AI Engine programming (VLIW + dataflow + SIMD, not SIMT) |
| `docs/roadmap.md` | Phased bootstrapping plan |
| `docs/testing-and-instrumentation.md` | How we test and profile at each layer |
| `docs/research/` | Background research inherited from the `morphist` project |
| `kernels/` | (empty) mlir-aie kernel sources |
| `crates/` | (empty) Rust host runtime |
| `reference/` | (empty) CPU reference implementations used as ground truth |
| `tools/` | (empty) Benchmark, profile, and correctness-comparison utilities |
| `tests/` | (empty) Unit, correctness, and regression tests |
| `examples/` | (empty) `hello-matmul` and friends |

## Prerequisites

Before running kernels on the NPU, ensure the following system requirement is met:

**MEMLOCK limit** — XRT requires `RLIMIT_MEMLOCK=unlimited` for DMA buffer allocation. Without it, xclbin loading fails with `EPERM`. Check your current limit with `ulimit -l`. If it is not `unlimited`, add this line to `/etc/systemd/system.conf`:

```
DefaultLimitMEMLOCK=infinity
```

Then apply it:

```bash
sudo systemctl daemon-reexec
sudo reboot
```

Run `tools/npu-check.sh` to verify this and other NPU readiness checks.

## License

Dual-licensed under **MIT OR Apache-2.0**, at your option. See [`LICENSE-MIT`](./LICENSE-MIT) and [`LICENSE-APACHE`](./LICENSE-APACHE). This follows the Rust ecosystem convention and preserves both Apache's explicit patent grant (which matters here because the project touches hardware interfaces and implements documented accelerator behavior) and MIT's simplicity and GPLv2 compatibility.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual-licensed as above, without any additional terms or conditions.

## Related reading

- [AMD XDNA2 research synthesis](./docs/research/npu-xdna2-archlinux-fastflowlm/synthesis.md) — driver, firmware, ecosystem as of April 2026
- [mlir-aie](https://github.com/Xilinx/mlir-aie) — the underlying open compiler toolchain
- [NVIDIA NeMo Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) — the model family this project targets
