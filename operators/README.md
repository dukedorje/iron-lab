# Operator layout

Matches [amd/IRON](https://github.com/amd/IRON): one directory per operator.

```
operators/<name>/
  op.py          # name, target, GEOMETRY (smoke | parakeet), buffer sizes
  design.py      # IRON ObjectFifos + Worker + compile/run
  reference.py   # CPU ground truth
  test.py        # CPU self-check; NPU vs reference (pytest.mark.npu_required)
aie_kernels/aie2p/<name>.cc   # Peano C++ tile kernel
common/compile.py             # aiecc + ExternalFunction
```

`ironlab init <name>` scaffolds the Python files.

Krackan / NPU6 is the supported target (`npu2` / aie2p). Other parts may be detected by `ironlab doctor` but are not a compile/load guarantee.
