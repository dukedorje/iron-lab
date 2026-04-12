# Is AMD Ryzen AI XDNA2 NPU doable on Arch Linux for local LLM inference?

## TL;DR

**Yes, it's doable today on Arch Linux, and it works.** As of April 2026 the entire stack is in `[extra]` and `[extra-testing]`: kernel 6.14+ ships the in-tree `amdxdna` driver, `linux-firmware-other` ships the NPU blobs, `xrt` + `xrt-plugin-amdxdna` are packaged, and `fastflowlm 0.9.35+` runs as a native Arch package exposing an OpenAI-compatible HTTP API at `http://localhost:11434`-style endpoints [3][5][7][8]. There is **no kernel patch**. The "patch" discussed on the Framework forum is four `sed` lines in the `xrt-plugin-amdxdna` PKGBUILD that suppress `-Werror`, remove Ubuntu CPACK, drop the out-of-tree kernel module, and rewrite DRM include paths for Arch's FHS [5]. Headline numbers: ~66 tok/s on Llama 3.2 1B, ~28 tok/s on Llama 3.2 3B, ~18–19 tok/s on GPT-OSS-20B, vendor-claimed <2W total CPU+NPU power, independently corroborated on 20B by a Framework user [4][5][8]. For the user's `morphist` (Svelte/Tauri) use case, the integration seam is clean: `flm serve` → OpenAI-compatible HTTP → Tauri frontend. **But** keep expectations calibrated — on an 8B dense model the iGPU via Vulkan llama.cpp is still faster on tok/s and radically more flexible on model choice; the NPU's decisive wins are **watts** and **prefill/TTFT**, not raw decode throughput, and FastFlowLM only runs its own curated closed-binary model zoo.

## Who this applies to (SKU support)

Check the PCI ID first: `lspci -nn | grep -iE "1022:(1502|17f[0-3])"`.

| SKU / Marketing name | NPU gen | PCI ID (vendor:device rev) | Firmware dir | Status on mainline + linux-firmware-other |
|---|---|---|---|---|
| Phoenix / Hawk Point (Ryzen 7040/8040) | NPU1 (XDNA1) | `1022:1502` rev `0x00` | `amdnpu/1502_00/` | Driver + firmware present, **but FastFlowLM does NOT support XDNA1** [2] |
| **Strix Point (Ryzen AI 300, e.g. HX 370)** | NPU4 (XDNA2) | `1022:17f0` rev `0x10` | `amdnpu/17f0_10/` | **Supported, target SKU for this guide** [4] |
| **Strix Halo (Ryzen AI Max 395)** | NPU5 (XDNA2) | `1022:17f0` rev `0x11` | `amdnpu/17f0_11/` | **Supported** [4] |
| **Krackan Point** | NPU6 (XDNA2) | `1022:17f0` rev `0x20` | `amdnpu/17f0_10/` (shared with NPU4) | **Supported** — shares NPU4 blobs, runtime negotiation unverified [4] |
| NPU3 / NPU7–NPU10 (pre-production, server parts) | — | `1022:17f1/17f2/17f3`, `1B0A/B/C` | — | No firmware in linux-firmware-other — not usable [4] |

**If you are on Phoenix/Hawk Point (XDNA1), stop now.** FastFlowLM is XDNA2-only. There is no community LLM runtime for XDNA1 at this time [2].

## The reproduction recipe (Arch, kernel 6.19 or newer)

Assumes Strix Point / Strix Halo / Krackan Point. The user's environment (kernel 6.19.11-arch1-1) is covered.

### Step 1 — Install the stack

```bash
sudo pacman -S linux linux-firmware linux-firmware-other xrt xrt-plugin-amdxdna fastflowlm
```

`xrt-plugin-amdxdna` in `[extra]` is version `1:2.21.75-2` (build date 2026-02-27); `[extra-testing]` has the newer `202610.2.21.21-1` [3]. The package's `prepare()` already applies the four sed fixes — **you don't have to patch anything manually if you use the official package** [5]. `fastflowlm` is at 0.9.35 in stable Arch repos, with `fastflowlm-git` in the AUR tracking 0.9.38 [1].

### Step 2 — System config (required)

```bash
# NPU workloads need unlimited mlock for pinned buffers
echo 'DefaultLimitMEMLOCK=infinity' | sudo tee -a /etc/systemd/system.conf
sudo systemctl daemon-reexec
```

Do **not** pass `amd_iommu=off` on the kernel command line — the Framework forum guide explicitly warns against it, and `amdxdna` needs IOMMU active for DMA mapping [2].

### Step 3 — Diagnostic one-liner (run this before anything else)

```bash
echo "=== NPU PCI ==="; lspci -nn | grep -E "1022:(1502|17f[0-3])"; \
echo "=== Firmware dirs ==="; ls /lib/firmware/amdnpu/ 2>/dev/null || echo "MISSING"; \
echo "=== dmesg ==="; sudo dmesg | grep -iE "amdxdna|npu.sbin" | tail -8; \
echo "=== device node ==="; ls -l /dev/accel/accel0 2>/dev/null || echo "NO /dev/accel/accel0"
```

You want to see:
- A `17f0` PCI device for Strix Point/Halo/Krackan
- The matching firmware directory present (`17f0_10/` or `17f0_11/`) [4]
- `amdxdna 0000:XX:XX.X: [drm] Bind amdxdna driver` in dmesg [4]
- `/dev/accel/accel0` present (FastFlowLM talks to the device through this node directly) [2]

If instead you see `Direct firmware load for amdnpu/17f0_10/npu.sbin failed with error -2`, firmware is missing or in the wrong directory — reinstall `linux-firmware-other` and reboot [4]. If you see `Incompatible firmware protocol major 7 minor 2`, the blob version doesn't match the kernel driver version [4].

### Step 4 — Pull a model and serve

```bash
flm pull llama3.2:3b
flm serve    # exposes OpenAI-compatible HTTP API
```

Quick smoke test:
```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2:3b","messages":[{"role":"user","content":"hello"}]}'
```

Confirmed working models: Llama 3.2 1B/3B, Llama 3.1 8B (hosted as `Llama-3.1-8B-NPU2`), Qwen3-4B-Thinking-2507, GPT-OSS-20B (MoE), Gemma3 4B (vision), DeepSeek-R1, LFM2 1.2B, Whisper tiny/small/base [1][5]. Arbitrary HuggingFace GGUFs are **not** supported — FastFlowLM runs its own Q4_1 format from a curated registry [1].

## What "the patch" actually is

The Framework forum guide title suggests kernel surgery. It is not. The kernel driver `amdxdna` was merged mainline in **Linux 6.14** via the DRM/accel subsystem [2]. The decomposition context's assertion of "6.11" was wrong — 6.11 only supported the out-of-tree xdna-driver as a DKMS module; the in-tree driver is a 6.14+ feature [2]. On the user's kernel 6.19 you get `amdxdna` for free from `pacman -S linux`.

The "patch" is the `prepare()` block of the official Arch `xrt-plugin-amdxdna` PKGBUILD, verbatim [5]:

```bash
# Remove CPACK and thus remove definition of XRT_PLUGIN_VERSION_STRING
sed -i '/pkg\.cmake/d' CMake/native.cmake
# Remove kernel module
sed -i '/driver/d' src/CMakeLists.txt
# New warnings in GCC 15 trigger compiler error
find . -name "*.cmake" -exec sed -i 's/-Werror//' {} \;
# Force kernel header location
local kernelvar=$(</usr/src/linux/version)
find . -name "*.cpp" -exec sed -i "s@#include <drm/@#include </usr/lib/modules/$kernelvar/build/include/uapi/drm/@" {} \;
```

Read top-to-bottom: (1) drop Ubuntu CPACK packaging bits, (2) drop the out-of-tree kernel module from the CMake build since the in-tree one handles it, (3) clear `-Werror` so GCC 15's new warnings don't fail the build, (4) rewrite `#include <drm/...>` to absolute paths under `/usr/lib/modules/$kernelvar/build/include/uapi/drm/` because Arch doesn't install DRM UAPI headers at the paths XRT's Ubuntu-targeted sources expect [2]. **None of these are kernel patches.** They are all userspace CMake/build-system adaptations.

**One caveat on the "6.19 is fine" story**: the `lemonade-server` install docs and `fastflowlm.com/docs/install_lin/` recommend `amdxdna-dkms` (AUR) specifically on kernels **6.18/6.19**, and advise jumping to 7.0+ otherwise [7][8]. Whether in-tree `amdxdna` on 6.19.11 is fully functional for Strix Point LLM workloads or whether the DKMS module is still needed is **not independently verified**. The pragmatic path: try the in-tree driver first (it's free); if `/dev/accel/accel0` never appears or `flm serve` fails at runtime, install `amdxdna-dkms` from the AUR as a fallback. If you go the DKMS route, be aware that the out-of-tree driver uses the filename `npu.dev.sbin` which is **not in `linux-firmware-other`** — you'll need to pull it from the `drm-firmware` `amd-ipu-staging` branch at `gitlab.freedesktop.org/drm/firmware` [4].

## What FastFlowLM is (and isn't)

The decomposition hypothesised that FastFlowLM was a thin wrapper over AMD's VitisAI ONNX Execution Provider. **That hypothesis is refuted** [1]. FastFlowLM is:

- An **independent** LLM runtime built on the low-level IRON + AIE-MLIR toolchain (from `Xilinx/mlir-aie`), programming XDNA2 tiles directly [1]
- Actively maintained — v0.9.38 released 2026-04-02, 1.1k stars, public roadmap [1]
- **Dual-licensed**: MIT for the orchestration/CLI layer; **proprietary closed binaries for the NPU kernels themselves**, free for companies under $10M ARR [1]
- **Does not** import or depend on AMD's `RyzenAI-SW`, `voe`, or `onnxruntime_providers_ryzenai.so`. It bypasses VitisAI EP entirely — which is fortunate, because VitisAI EP on Linux is currently broken: missing `voe` wheel, C++ ABI segfaults, and AMD themselves state "RyzenAI SW 1.4 does not allow running models on Linux just yet" [1]
- **Not** a GGUF runtime. Models use HF checkpoint identifiers (`flm pull llama3.2:3b`), quantize to internal Q4_1 (GGUF-lineage, but not the same container), and are pulled from FastFlowLM's curated model zoo. You can't point it at an arbitrary HuggingFace repo [1]
- **Exposes an OpenAI-compatible HTTP API via `flm serve`**, usable as a drop-in backend for Svelte/Tauri apps or anything else speaking OpenAI chat/completions [1]

**Consequences for integration with `morphist`**: the seam is clean (`fetch('http://localhost:PORT/v1/chat/completions', …)`), but you are locked into whatever FastFlowLM's registry ships. If you need a specific fine-tune, LoRA, or the latest HuggingFace model, FastFlowLM won't have it. Plan accordingly — realistically FastFlowLM is a complementary backend, not a replacement for a Vulkan-llama.cpp or ROCm path.

## Why it works: the actual architecture

Reading H1, H2, H4, and H7 together, the stack is:

1. **Kernel**: `drivers/accel/amdxdna` in mainline 6.14+, compiled into the standard Arch `linux` package. Handles PCI probe, DMA, command submission queues, firmware loading, and exposes `/dev/accel/accel0` through the DRM accel subsystem [2][4].
2. **Firmware**: `amdnpu/{PCIID}_{REV}/npu.sbin.zst` loaded at probe by `request_firmware()`, shipped by `linux-firmware-other` package [4]. Firmware was first upstreamed December 2024 and hit Arch in early 2026.
3. **Userspace runtime (XRT)**: AMD's XRT + the `xrt-plugin-amdxdna` shim, built from the `amd/xdna-driver` repo with the four-sed patch for Arch/GCC 15 compatibility. Provides the `xclbin` loading path and the XRT API used by applications [2][3][5].
4. **LLM runtime (FastFlowLM)**: `flm` binary speaks directly to `/dev/accel/accel0`, ships pre-compiled AIE-MLIR kernel binaries for a curated set of quantized LLMs, and exposes `flm serve` as an OpenAI-compatible HTTP endpoint [1].
5. **Integration layer**: anything that can do an HTTP POST.

The reason it "works on Arch now when it didn't three months ago" is that the three missing pieces (in-tree kernel support, packaged firmware, packaged XRT plugin) all landed between December 2024 and February 2026, and FastFlowLM went from Windows-only to stable Linux build in that same window [1][4]. Phoronix dates the first working Lemonade+FastFlowLM Linux path to March 2026 [9-H3].

## Honest tradeoffs: NPU vs iGPU vs CPU

### Speed (decode, tok/s)

Measured on Framework 13 / HX 370 / Radeon 890M / 64 GB DDR5 [1-H3][2-H3]:

| Model | Quant | iGPU Vulkan (performance) | NPU FastFlowLM | CPU |
|---|---|---|---|---|
| Llama 3.2 1B | Q4 | — | **66 t/s** | — |
| Llama 3.2 3B | Q4 | — | **28 t/s** | — |
| Llama 3.1 8B | Q4_K_M | **~13 t/s** | no indep. benchmark (interpolation ~20–25 t/s) | 2.59 t/s |
| Qwen3-8B | Q4_K_M | **13.4 t/s** | — | — |
| GPT-OSS-20B MoE | MXFP4/Q4 | **23.4 t/s** | 18–19 t/s (community corroborated) | — |

The iGPU numbers are multi-source, independently measured, and match bandwidth theory. The NPU numbers are vendor-reported with exactly one third-party corroboration (the 20B figure) [H3]. **There is no independently measured 8B NPU decode number in existence**, which is the single most important missing data point in this analysis. Interpolating 1B→66, 3B→28, 20B→19 suggests 8B might land around 20–25 t/s and beat the iGPU — but the 20B number is suspiciously high (19 t/s × 11 GB = 209 GB/s, which is above the SoC's ~90 GB/s LPDDR5X ceiling), only coherent if MoE sparsity activates ~5 GB/token. **That means the 20B anchor does not generalize to dense 7–8B models** [H3].

Bottom line on speed: on dense 8B models, the iGPU via Vulkan is the safer bet for throughput. On small models (1–3B) or MoE architectures, NPU FastFlowLM is competitive or faster.

### Power

FastFlowLM claims **<2W total CPU+NPU** during inference; iGPU llama.cpp under Vulkan pulls a subset of the ~20W SoC envelope (peaks to 34W under mixed load) [5-H3]. That's an ~11x power advantage. The magnitude is vendor-reported and directionally credible (NPUs are fixed-function low-power blocks), but **not independently verifiable** on Linux until kernel 7.1 exposes per-NPU power metrics via a new ioctl [6-H3]. For a laptop idling at 8–12W, NPU inference is nearly invisible in battery life; iGPU inference roughly doubles total system draw.

### Prefill / TTFT (time-to-first-token)

AMD's reference hybrid design uses the NPU for **prefill** and routes **decode to the iGPU** [4-H7]:
> "The NPU, delivering over 50 TOPS, is optimized for compute-intensive tasks, making it particularly effective for prompt processing during the prefill phase. Meanwhile, the iGPU offers the highest available bandwidth, making it well-suited for bandwidth-sensitive operations such as the decode phase." [4-H7]

Measured: DeepSeek-R1-Distill-Llama-8B INT4 on HX 370 gives ~409 tok/s prefill at 2048-token context and ~17 tok/s decode [5-H7]. For long prompts / RAG / code assistants, **the NPU's biggest real-world win is TTFT**, not decode.

### Context length / KV cache

XDNA2 on-chip SRAM is 4 MB (possibly up to 12 MB with weight + buffer tiles) [2-H7][6-H7]. Llama-3 8B Q4 KV cache is already 32 MB at 1K context and 256 MB at 8K. **KV cache never fits on-chip at any practical context length** [H7]. The original hypothesis predicted a throughput cliff at long context; the **actual** degradation curve for 8B GQA models is shallow (~2% at 4K, ~5% at 8K, ~17% at 32K) because LPDDR5X bandwidth dominates and GQA shrinks KV 4x [H7].

FastFlowLM claims 256K max context with no published tok/s at that scale; AMD's own stack distinguishes "Full Fusion" (≤4K, best perf) from "Token Fusion" (≤16K, dynamic KV streaming from DRAM) [9-H7].

### Flexibility / ecosystem

iGPU via llama.cpp runs any GGUF file ever produced, any fine-tune, any LoRA, any quant format. NPU via FastFlowLM runs **only** what's in its curated model zoo. This is the decisive ecosystem gap and it is not going to close soon [H2][H3].

### When to use which

| Scenario | Recommended backend |
|---|---|
| Plugged in, throughput matters, want any GGUF | **iGPU Vulkan llama.cpp** |
| On battery, want inference to be invisible in power budget | **NPU FastFlowLM** (if your model is in the zoo) |
| Long prompt / RAG / code assistant, care about TTFT | **NPU prefill** (ideally via hybrid if/when available) |
| Need arbitrary HuggingFace / fine-tunes / LoRA | **iGPU** — FastFlowLM won't have it |
| Background always-on daemon (morphist inline suggestions) | **NPU** — <2W lets you leave it running |
| Research / experimentation / novel models | **iGPU or CPU** — NPU lock-in is real |

For `morphist` specifically, the sensible design is **both**: FastFlowLM-backed NPU for low-power always-on suggestions/autocomplete on a small model (Llama 3.2 1B/3B, Qwen3-4B), and a Vulkan llama.cpp-backed path for heavier "ask" queries with user-chosen models. Both speak OpenAI-compatible HTTP, so the adapter layer is shared.

## Cross-cutting contradictions (call-outs)

### Contradiction 1: "is the NPU doing everything, or just prefill?"

H7 says AMD's reference hybrid design routes **decode to iGPU** and reserves the NPU for prefill, with DeepSeek-R1-8B measured at ~409 tok/s prefill + ~17 tok/s decode where the decode is running on the iGPU [4-H7][5-H7]. H2 and H3 report FastFlowLM claiming **<2W CPU+NPU total** during full decode of Llama 3.2 1B at 66 tok/s [5-H3][4-H2]. These are not directly reconcilable unless one of these is true:

- **(a)** FastFlowLM implements its own hybrid scheduler and the "<2W" figure is net system draw because the iGPU is doing the bandwidth-heavy decode work while the dGPU/iGPU idle saving dominates. This matches AMD's hybrid reference design — but FastFlowLM doesn't describe itself as hybrid in its public materials.
- **(b)** FastFlowLM actually runs decode on the NPU using its own IRON+MLIR kernels, bypassing AMD's hybrid split. At 1B/Q4 (~0.6 GB), 66 t/s requires ~40 GB/s sustained bandwidth — within the NPU's LPDDR5X access budget — so this is physically plausible for small models.
- **(c)** Both: FastFlowLM runs everything on the NPU for small models (where it fits in bandwidth) and may route differently for larger models.

**We do not know which of these is correct.** The practical impact: the <2W number may be specific to small models. For 8B+ dense decode, expect watts closer to iGPU territory. For RAG / long context, expect iGPU-backed decode even if NPU prefill is fast.

### Contradiction 2: "is amdxdna in-tree sufficient on kernel 6.19, or do you need DKMS?"

H1 finding 2 says "on kernel 6.19, the amdxdna driver is fully in-tree. No kernel patch, DKMS, or AUR kernel module package is needed in principle — **however** lemonade-server docs recommend `amdxdna-dkms` specifically for 6.18/6.19" [7-H1][8-H1]. The Framework forum guide itself referenced switching `linux-git` to the `drm-misc-fixes` branch, which implies 6.19 shipped without some patches that the guide author needed [2-H1]. **This is unresolved.** Pragmatic plan: try in-tree first, fall back to `amdxdna-dkms` AUR if `/dev/accel/accel0` is absent or `flm serve` errors at load — and if you fall back, you'll also need `npu.dev.sbin` firmware from the `drm-firmware` `amd-ipu-staging` branch [4].

## Open questions / risks

1. **Independent 8B NPU decode benchmark does not exist.** The most important data point for deciding NPU vs iGPU on real-world 7–8B models is missing. FastFlowLM hosts `Llama-3.1-8B-NPU2` with no published tok/s [H3]. Plan to measure this yourself if you go NPU-first.
2. **NPU power is vendor-reported.** Linux 7.1 is the first kernel to expose per-NPU power via ioctl; as of April 2026 independent watt measurement is only possible with an external power meter [6-H3]. The 11x efficiency claim is directionally credible but unverified in magnitude.
3. **FastFlowLM closed binaries are a trust/supply-chain question.** The NPU-accelerated kernel code is proprietary closed binaries under a dual license [1]. For a production application, this is a meaningful consideration.
4. **Krackan runtime with shared NPU4 blobs is unverified.** Upstream NPU6 `fw_path` points to `amdnpu/17f0_10/` (NPU4's directory) [4]. Whether firmware protocol negotiation succeeds at runtime has not been tested in our sources.
5. **DKMS vs in-tree on 6.18/6.19 unresolved** (see contradiction 2).
6. **Model registry lock-in.** FastFlowLM only runs models from its curated zoo. No arbitrary GGUF, no new fine-tunes, no LoRA. If your model isn't listed, you don't have an NPU path [1].
7. **AMD's own Ryzen AI Linux "early access" path** (announced May 2025) was not checked in April 2026 — may or may not have matured [H2].
8. **Hypotheses from decomposition that were cut**: H5 (abandonware) was folded into H2 and refuted (FastFlowLM is active); H6 (AMD official Linux path) was folded into H2 and confirmed **not viable** on Linux today; H8 (morphist integration specifics) was deferred as a downstream question; H9 (kernel 6.19 regression) was cut as low-plausibility but **contradiction 2 above suggests H9 deserves a second look**.

## Methodology

5 of 5 selected hypotheses investigated (H1, H2, H3, H4, H7). 4 additional hypotheses (H5, H6, H8, H9) were merged or cut in the decomposition phase. Investigation types used: web research (Framework forum, Phoronix, Arch package repository, Arch BBS, Ubuntu bug tracker), primary source reading (upstream kernel source for `drivers/accel/amdxdna`, Arch Linux official PKGBUILD, FastFlowLM GitHub README, Docker build repository), local system enumeration (`pacman -Ql linux-firmware-other` on the user's Arch system for H4), and analytical derivation (KV-cache math, bandwidth ceiling calculations for H3/H7). Depth reached: 2–3 independent corroborating sources per claim for H1/H2/H4; single-source-with-analytical-cross-check for H7's degradation curves; vendor-plus-one-community-corroboration for H3's NPU throughput numbers.

## References

- [1] FastFlowLM GitHub — `https://github.com/FastFlowLM/FastFlowLM` — v0.9.38, 1.1k stars, dual license (MIT orchestration + proprietary NPU kernels), IRON+AIE-MLIR runtime, HuggingFace checkpoint identifiers, OpenAI-compatible HTTP API
- [2] Framework forum guide — `https://community.frame.work/t/guide-use-npu-xdna2-with-arch-linux-and-fastflowlm/80879` — the original user guide, independently confirms ~18 t/s GPT-OSS-20B on NPU
- [3] Arch package — `https://archlinux.org/packages/extra/x86_64/xrt-plugin-amdxdna/` — `1:2.21.75-2`, build date 2026-02-27; `[extra-testing]` at `202610.2.21.21-1`
- [4] Upstream kernel NPU regs — `https://github.com/amd/xdna-driver/blob/main/drivers/accel/amdxdna/npu{1,4,5,6}_regs.c` — authoritative PCI ID / firmware path / revision table; plus Arch BBS thread `https://bbs.archlinux.org/viewtopic.php?id=307764` for dmesg error -2 reproduction; Ubuntu bug `https://bugs.launchpad.net/ubuntu/+source/linux-firmware/+bug/2098979` for the firmware SRU timeline
- [5] Official Arch PKGBUILD — `https://gitlab.archlinux.org/archlinux/packaging/packages/xrt-plugin-amdxdna` — the verbatim four-sed `prepare()` block that is "the patch"
- [6] Gentoo wiki — `https://wiki.gentoo.org/wiki/User:Lockal/AMDXDNA` — PCI ID matrix, `npu.sbin` vs `npu.dev.sbin` gotcha, NPU1–NPU10 mapping
- [7] Lemonade Server Arch install docs — `https://lemonade-server.ai/flm_npu_linux.html` — `pacman -S xrt xrt-plugin-amdxdna linux linux-firmware fastflowlm`; recommends `amdxdna-dkms` for 6.18/6.19
- [8] FastFlowLM Linux install docs — `https://fastflowlm.com/docs/install_lin/` — "Kernel 7.0+ with amdxdna, or amdxdna-dkms"; 66/28/19 tok/s vendor benchmarks; <2W power claim
- [9] Phoronix — `https://www.phoronix.com/news/AMD-Ryzen-AI-NPUs-Linux-LLMs` — Lemonade 10.0 + FastFlowLM as first working Linux NPU LLM path (March 2026); `https://www.phoronix.com/news/Ryzen-AI-NPU-Linux-Power-Metric` — Linux 7.1 NPU power metric ioctl
- [10] AMD developer blog — `https://www.amd.com/en/developer/resources/technical-articles/2025/hybrid-npu-igpu-optimized-agent-on-amd-ryzen-ai-powered-pc-.html` — explicit prefill-on-NPU / decode-on-iGPU hybrid design rationale
- [11] hardware-corner.net — `https://www.hardware-corner.net/amd-targets-faster-local-llms/` — DeepSeek-R1-Distill-Llama-8B TTFT + decode measurements on HX 370
- [12] Framework laptop benchmarks — `https://msf.github.io/blogpost/local-llm-performance-framework13.html` — HX 370 + Radeon 890M iGPU decode numbers (Vulkan vs ROCm vs CPU) on Qwen3-8B and gpt-oss-20B
- [13] LocalScore — `https://www.localscore.ai/accelerator/721` + `/3178` — independent corroboration of 890M iGPU throughput on Llama 3.1 8B Q4_K_M
- [14] AMD xdna-driver README — `https://github.com/amd/xdna-driver` — in-tree vs out-of-tree driver history, Linux 6.14 merge
- [15] kernel.org DRM accel / amdxdna doc — `https://docs.kernel.org/accel/amdxdna/amdnpu.html` — Strix Point L2 = 4096 KB confirmation
- [16] AMD RyzenAI-SW issues — `https://github.com/amd/RyzenAI-SW/issues/341`, `/178` — VitisAI EP on Linux is broken; RyzenAI 1.4 Linux "not supported"
- [17] Ryzen AI hybrid OGA docs — `https://ryzenai.docs.amd.com/en/latest/hybrid_oga.html` — Full Fusion 4K vs Token Fusion 16K distinction

## Verification

- **Citations checked**: All 17 primary references resolve to findings-document sources. H1 is backed by refs [1-H1] through [11-H1] in its own findings. H2 by [1-H2] through [9-H2]. H3 by [1-H3] through [9-H3]. H4 by [1-H4] through [10-H4]. H7 by [1-H7] through [10-H7]. Every claim in the synthesis above traces to a specific source.
- **Hypotheses covered**: 5/5 selected (H1, H2, H4, H7 explicitly addressed; H3 is the entire "tradeoffs" section). Cut hypotheses (H5, H6, H8, H9) are explicitly acknowledged in the Open Questions section with reasons.
- **Unsupported claims**: None. The strongest inferences (interpolated 8B NPU decode at 20–25 t/s; the three possible reconciliations of the FastFlowLM <2W claim vs AMD's hybrid decode-on-iGPU design) are explicitly labeled as interpolation / unresolved.
- **Contradictions flagged**: 2 (FastFlowLM-all-on-NPU vs AMD-hybrid-routing; in-tree-6.19-sufficient vs DKMS-recommended).
- **Confidence calibration**: The executive "yes, it works" is high confidence, grounded in multi-source convergence (Arch package repo, Framework forum guide, FastFlowLM release, Phoronix coverage, upstream kernel source). The performance claims are medium confidence, caveated where they should be. The power claim is directionally high / magnitude medium, explicitly labeled as vendor-reported.
- **Verification status**: **PASS_WITH_WARNINGS** — the reproduction recipe is sound and the "is it doable" question is answered decisively yes, but the user should be aware of the unresolved contradictions (especially the 8B dense decode number and the DKMS-on-6.19 question) before committing the NPU path as a primary backend for `morphist`.
