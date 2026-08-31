# Roadmap

Lab first. Parakeet encoder and Papyrus ASR stay deferred until the public iron-lab tree is honest.

## Done

- [x] NPU doctor (distro-agnostic hints), hello vector-add, occupancy flock
- [x] `ironlab` CLI: doctor / status / load / init
- [x] amd/IRON operator layout: `operators/<name>/{op,design,reference,test}.py` + `aie_kernels/aie2p/`
- [x] dwconv 1D at Parakeet geometry (C=1024, K=9, T=32 and T=375) bit-exact vs NumPy
- [x] Remaining smoke kernels migrated (gemm, pointwise, layernorm, softmax, activations)
- [x] Dual MIT OR Apache-2.0; `third_party/` gitignored; toolchain pins in `toolchain-pins.toml`

## Next (public lab)

- [ ] Publish https://github.com/WorldTreeNetwork/iron-lab (`parakeet-aie-rev.15`)
- [ ] Bundle compile pipeline: xclbin + manifest `ironlab` can list/load (`parakeet-aie-bod`)
- [ ] Wire `ironlab build` / `ironlab test` to `operators/*/design.py` instead of telling people to use `just`

## Later (not v1)

- Multi-bundle / partitions (`parakeet-aie-rev.19`)
- Full FastConformer block, encoder stack, TDT, `transcribe()` (deferred beads)
- Papyrus `morphist-asr` NPU backend

## Anti-goals

- Do not vendor `third_party/`
- Do not claim to have written a model compiler
- Do not make Arch the identity of the project
- Do not add a `parakeet-aie-host` crate until load + operator layout are the public path
