# Vision

## The short version

We want an **open Linux toolset for AMD AI Engine NPUs**: write IRON/Peano kernels, compile them, occupy the array so two processes cannot clobber a loaded design, and check whether the NPU is actually usable.

This is not a model compiler. It is not FastFlowLM. Parakeet ASR is the first-party operator set that proves the lab, not the product name.

## Why this exists

On Linux, Ryzen AI NPU owners still get a brick. FastFlowLM works but its accelerated kernels are closed. `mlir-aie` is a compiler, not a device toolset. AMD's VitisAI Linux path is not a thing you can hand to a kernel author.

The hardware is real, `amdxdna` is mainline, firmware exists, and IRON is open. The missing piece is a lab: doctor, occupancy, operator layout, honest Krackan-only support.

## Why Parakeet kernels live here

NVIDIA Parakeet (`parakeet-tdt-0.6b-v2`) fits AIE in a way LLMs do not: convolution-heavy FastConformer, no KV cache, fixed-shape windows. Those operators (dwconv, pointwise, layernorm, softmax, activations, gemm) are how we dogfood the lab. A Papyrus / morphist-asr backend that *transcribes* is a later consumer of a compiled bundle.

## What "done" looks like for the lab

1. `ironlab doctor` passes on a Krackan host and does not pretend Arch is the only distro.
2. An operator in `operators/` compiles with Peano, runs on the NPU, and matches its NumPy reference.
3. `ironlab load` claims the array; a second load fails with the holder pid.
4. A clone of WorldTreeNetwork/iron-lab does not contain `third_party/` sources.

Full encoder / TDT / `transcribe()` is out of scope for that bar.
