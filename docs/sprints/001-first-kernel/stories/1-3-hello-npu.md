# Story 1.3: Hello-World IRON Program on NPU -- Dev Agent Record

**Status:** blocked
**Blocker Type:** dependency_missing
**Blocker Detail:** Two dependencies are missing: (1) Peano compiler (llvm-aie) is not installed -- mlir-aie v1.3.1 was built with `peano_install_dir=peano_not_found`, so `aiecc` cannot compile MLIR to xclbin. (2) `pyxrt` system package is built for Python 3.14 but our venv uses Python 3.12, so the XRT runtime binding is not importable.

## What was done

1. Explored the mlir-aie v1.3.1 IRON API by reading the installed package source:
   - `aie.iron.ObjectFifo`, `Worker`, `Runtime`, `Program` -- core abstractions
   - `aie.iron.device.NPU2` -- target device for Krackan Point / NPU6
   - `aie.iron.placers.SequentialPlacer` -- automatic tile placement
   - `aie.iron.controlflow.range_` -- SCF for loop in MLIR
   - `aie.iron.algorithms.transform.transform_binary` -- high-level binary op helper
2. Wrote `examples/hello-vector-add/vector_add.py` -- a complete vector add using pure IRON element-wise ops (no external C++ kernel needed)
3. Successfully generated MLIR for a 1024-element INT16 vector add on 1 compute tile (tile 0,2) with 256-element tiles and depth-2 double-buffered ObjectFifos
4. Attempted compilation via `aie.utils.compile.utils.compile_mlir_module` -- failed because Peano is not installed
5. Diagnosed the two missing dependencies blocking NPU execution

## IRON API notes

- **Device**: `NPU2()` maps to `aie.device(npu2)` in MLIR. This is the correct target for Krackan Point (NPU6).
- **ObjectFifo**: `ObjectFifo(np.ndarray[(256,), np.dtype[np.int16]], name="in1")` creates a typed FIFO. Use `.prod()` and `.cons()` to get producer/consumer handles. Pass handles (not the ObjectFifo itself) to Workers.
- **Worker**: `Worker(core_fn, fn_args=[...])` where `core_fn` receives the handles as positional args. The worker wraps `core_fn` in `while(true)` by default.
- **Element-wise ops**: Inside `core_fn`, use `range_()` for SCF loops. Array indexing (`a[j]`, `c[j] = a[j] + b[j]`) generates `memref.load`/`memref.store`/`arith.addi` ops directly -- no external C++ kernel needed.
- **Runtime sequence**: `rt.sequence(ty1, ty2, ty3)` yields host-side data handles. Use `rt.fill()` to send data to ObjectFifo producers, `rt.drain()` to receive from consumers. Pass `wait=True` on the last drain.
- **Program**: `Program(device, rt).resolve_program(SequentialPlacer())` generates the full MLIR module.
- **Compilation**: `compile_mlir_module()` calls `aiecc` which needs Peano (`--peano=<path>`). Even pure-IRON programs (no ExternalFunction) need Peano because aiecc compiles the core body to an ELF for the AIE tile.
- **JIT decorator**: `@iron.jit(is_placed=False)` wraps the full compile+run cycle. Requires `DefaultNPURuntime` (which needs `pyxrt`).
- **`transform_binary`**: High-level helper in `aie.iron.algorithms.transform` that automates the ObjectFifo/Worker/Runtime boilerplate for binary ops. Can use lambdas or ExternalFunction.

## Execution result

**MLIR generation: PASS** -- 3112-char MLIR module generated correctly targeting `npu2` device, single compute tile (0,2), three ObjectFifos (in1, in2, out) with memref<256xi16>, element-wise `arith.addi` in SCF loops.

**Compilation: FAIL** -- `RuntimeError: Invalid Peano install directory: peano_not_found`

**NPU execution: SKIPPED** -- blocked by compilation failure and missing pyxrt

### Full error trace
```
RuntimeError: Invalid Peano install directory: peano_not_found
  at aie/utils/config.py:16 in peano_install_dir()
  called from aie/utils/compile/utils.py:107 in compile_mlir_module()
```

### Environment state
- `/dev/accel/accel0`: exists (amdxdna driver loaded)
- `pyxrt.cpython-314-x86_64-linux-gnu.so`: installed at `/usr/lib/python3.14/site-packages/` (wrong Python version)
- `aiecc`: available at `.venv/bin/aiecc`
- Peano: NOT installed (`configure.peano_install_dir = "peano_not_found"`)
- XRT: `xrt 1:2.21.75-6` and `xrt-plugin-amdxdna 1:2.21.75-2` installed via pacman

## Resolution path

To unblock, two things are needed:

### 1. Install Peano compiler (llvm-aie)
Peano is a modified LLVM/Clang that targets AIE cores. Options:
- Download a release from https://github.com/Xilinx/llvm-aie/releases (look for `llvm-aie-*-x86_64-linux.tar.gz`)
- Extract to e.g. `/opt/peano/` and set `PEANO_INSTALL_DIR=/opt/peano`
- Alternatively, rebuild mlir-aie with `-DPEANO_INSTALL_DIR=/opt/peano`

### 2. Make pyxrt available for Python 3.12
The system `pyxrt` is built for Python 3.14. Options:
- Rebuild XRT from source targeting Python 3.12
- Symlink the .so (risky -- ABI may differ between 3.12 and 3.14)
- Use Python 3.14 for the venv (may conflict with other dependencies)
- Check if the xrt Arch package has a Python 3.12 variant

## Files created/modified

- `examples/hello-vector-add/vector_add.py` -- complete vector add script with 3-stage pipeline (generate/compile/run) and diagnostic output
- `docs/sprints/001-first-kernel/stories/1-3-hello-npu.md` -- this Dev Agent Record

## Notes for Story 2.2

- The IRON API for element-wise ops works without external C++ kernels -- `c[j] = a[j] + b[j]` inside `range_()` generates correct MLIR. However, for depthwise conv you will almost certainly need an `ExternalFunction` with a C++ kernel using the `aie_api` vector intrinsics for performance.
- `ExternalFunction` compiles C++ source via Peano at JIT time. It needs `source_string=` or `source_file=` and the correct `arg_types` list.
- The `aie_api` headers are at `<mlir_aie_install>/include/aie_api/` -- these provide vector intrinsics for AIE2/AIE2P tiles.
- Target architecture for NPU2/Krackan is `aie2p` (set automatically by the `@jit` decorator based on device type).
- Once Peano is installed, the simplest test is: set `PEANO_INSTALL_DIR` and re-run `vector_add.py`.
