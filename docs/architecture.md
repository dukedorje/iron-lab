# Architecture

IRON Lab is a **kernel lab**, not a model compiler and not an ASR runtime.

You write IRON/Peano tile programs, compile them to xclbin, occupy the NPU so a second process cannot clobber the array, and test against a CPU reference. Parakeet ASR is a first-party operator set in this tree, not a parallel product.

## Layers

```
┌─────────────────────────────────────────────────────────┐
│  ironlab CLI                                            │  Rust (ratatui + clap)
│  doctor / status / load / init                          │
├─────────────────────────────────────────────────────────┤
│  ironlab-device                                         │  Rust
│  PCI detect, occupancy flock, XRT load attempt          │
├─────────────────────────────────────────────────────────┤
│  Operator                                               │  Python
│  operators/<name>/{op,design,reference,test}.py         │
├─────────────────────────────────────────────────────────┤
│  Tile kernel                                            │  Peano C++ (aie_api)
│  aie_kernels/aie2p/<name>.cc                            │
├─────────────────────────────────────────────────────────┤
│  Compiler                                               │  mlir-aie IRON + aiecc
│  common/compile.py                                      │
├─────────────────────────────────────────────────────────┤
│  XRT + amdxdna + NPU6 hardware                          │
└─────────────────────────────────────────────────────────┘
```

Python authors kernels (compile time). Rust owns the device (runtime). They meet on files: xclbin, insts.bin, occupancy state.

## Tree

```
iron-lab/
├── operators/<name>/     op.py, design.py, reference.py, test.py
├── aie_kernels/aie2p/    Peano C++ for each operator
├── common/compile.py     ExternalFunction + aiecc
├── crates/ironlab/       CLI
├── crates/ironlab-device/
├── examples/hello-vector-add/
├── tests/correctness/    NPU vs reference (pytest.mark.npu_required)
├── toolchain-pins.toml   mlir-aie / Peano / xdna-driver / XRT
├── third_party/          gitignored; just fetch-sources
└── docs/
```

## Occupancy

XRT on XDNA will run two `NPUKernel` clients at once. `xrtDeviceLoadXclbinFile` / `load_axlf` returns ENOTSUP. v1 protection is an exclusive advisory flock (`ironlab load` holds until Ctrl-C). Partitions / multi-bundle are later (`parakeet-aie-rev.19`).

## Distro and target

Doctor probes facts (PCI, `/dev/accel`, firmware, `amdxdna`, memlock, XRT). Fix hints branch on apt / dnf / pacman / zypper. Supported **programming** target: Krackan / NPU6 (`1022:17f0` rev `0x20`, IRON `npu2` / aie2p). Other AMD NPUs may be detected; they are not a compile/load guarantee.

## Parakeet

Operators with `GEOMETRY = "parakeet"` (dwconv C=1024, layernorm, activations) are the encoder-shaped kernels. A host that wants transcription (Papyrus `morphist-asr`) loads a bundle later. That host crate is deferred; do not add `parakeet-aie-host` until `ironlab load` and the operator layout are the public path.
