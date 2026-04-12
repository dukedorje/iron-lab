# Decomposition: Is AMD Ryzen AI XDNA2 NPU viable for local LLM inference on Arch Linux via FastFlowLM?

## Understanding
The user wants to know whether the Framework forum guide describing a working XDNA2 NPU + FastFlowLM setup on Arch is reproducible, technically sound, and practically worthwhile — vs. just running the same models on the iGPU (RDNA 3.5 via Vulkan/ROCm) or CPU. A good answer explains the full stack (kernel driver, firmware, userspace runtime, model format), identifies what "the patch" actually is, and honestly assesses whether the NPU path delivers a real win on tokens/sec, watts, or model capacity — or is a curiosity that mostly exists to prove the hardware works.

## Sub-Questions
1. **Stack reality**: What is the actual software stack (kernel driver + firmware + userspace + runtime) required to run an LLM on XDNA2, and which pieces exist upstream vs. require patching/building on Arch?
2. **FastFlowLM identity**: What is FastFlowLM, who maintains it, how does it target the NPU (ONNX/MLIR/XRT/IREE?), and what models/quantizations does it actually support?
3. **"The patch"**: What specifically did the forum user patch — kernel driver, XRT, firmware loader, udev rules, AUR PKGBUILD? Is it a one-line fix, a rebase, or a substantial fork?
4. **Performance vs. alternatives**: On Strix/Strix Halo / Krackan, does the NPU beat the iGPU (ROCm/Vulkan llama.cpp) or CPU on throughput, latency, or power for the models FastFlowLM supports?
5. **Arch-specific viability**: Given kernel 6.19 (very recent, amdxdna is in-tree since 6.11/6.14), are the remaining friction points firmware, userspace libs, AUR availability, or something else?

## Selected Hypotheses (top 5)

1. **H1: Kernel driver is in-tree; "patch" is userspace glue** (plausibility: high, info value: high)
2. **H2: FastFlowLM is a wrapper over VitisAI EP / ONNX Runtime** (plausibility: high, info value: high)
3. **H3: iGPU Vulkan outperforms NPU on throughput; NPU only wins on power** (plausibility: high, info value: high)
4. **H4: Firmware blob is the real gatekeeper for the user's specific SKU** (plausibility: medium, info value: high)
5. **H7: KV-cache / long-context bandwidth collapse is the unspoken tradeoff** (plausibility: medium, info value: high)

## Cuts
- **H5 (FastFlowLM is abandonware)** merged into H2.
- **H6 (AMD official Linux path)** folded into H2.
- **H8 (morphist integration)** deferred — downstream question.
- **H9 (kernel 6.19 regression)** cut as low plausibility.

## Full rationale

### H1: The kernel driver is already in-tree on 6.19; the "patch" is almost entirely userspace (XRT + FastFlowLM build glue)
- **Rationale**: amdxdna landed in mainline at 6.11 (accel subsystem) and was hardened through 6.14-6.16. A user on 6.19 should get the driver for free; the real pain is AMD's XRT stack which is CMake-heavy, Ubuntu-centric, and pulls in libs that Arch packages differently. The forum "patch" is likely PKGBUILD surgery, not a kernel patch.
- **If true**: Reproduction path is "install firmware + build XRT from source + install FastFlowLM" — no kernel risk.
- **If false**: There's a real kernel-side gap that makes this fragile on mainline.

### H2: FastFlowLM is a thin wrapper over AMD's own Ryzen AI ONNX Runtime execution provider (VitisAI EP), and only runs pre-compiled AMD-quantized ONNX models
- **Rationale**: The XDNA2 toolchain path AMD actually ships is: PyTorch → Olive/quark quantize (AWQ/INT4) → ONNX → VitisAI EP → XRT → amdxdna. A third-party runtime that "just works" almost certainly piggybacks on this.
- **If true**: Model support = "whatever AMD has released prebuilt .onnx bundles for".
- **If false**: FastFlowLM has its own compiler/runtime — much more interesting.

### H3: The iGPU via Vulkan llama.cpp outperforms the NPU on tok/s for every model that fits in VRAM, and the NPU only wins on watts/token
- **Rationale**: Strix Point's 890M iGPU is ~8 TFLOPS FP16; the NPU is 50 TOPS INT8 on paper but real-world LLM perf is dominated by memory bandwidth (shared LPDDR5X ~120 GB/s). The advantage is the NPU's ~2W vs iGPU's 15-25W, not raw speed.
- **If true**: Recommendation for plugged-in users: "use Vulkan llama.cpp on the iGPU".
- **If false**: NPU is a first-class inference target.

### H4: Firmware is the real gatekeeper — the NPU requires a signed firmware blob from linux-firmware that only shipped recently and may still be missing Strix-specific SKUs
- **Rationale**: amdxdna requires `amdnpu/*.xclbin` firmware files loaded at probe. Coverage across Phoenix/Hawk/Strix/Strix Halo/Krackan has been uneven. Classic silent-failure mode.
- **If true**: First troubleshooting step: `dmesg | grep amdxdna`.
- **If false**: Firmware is solved, focus on userspace.

### H7: XDNA2 LLM inference is bandwidth-bound to the point that max context length is the real limitation — KV cache doesn't fit in any fast tier and paging kills throughput past ~2K tokens
- **Rationale**: NPUs were designed for CNN-style steady-state tensor ops, not autoregressive decode with a growing KV cache. Even if prefill is fast, decode at long context may collapse to CPU-equivalent speed.
- **If true**: "Fine for 512-token Q&A, bad for RAG / coding assistant."
- **If false**: NPU viable for long-context.
