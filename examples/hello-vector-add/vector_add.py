"""Hello-world vector add on AMD XDNA2 NPU via IRON (mlir-aie v1.3.1).

This script exercises the full path:
    Python IRON -> MLIR-AIE -> aiecc (Peano) -> xclbin -> XRT -> NPU -> verify

It uses pure IRON element-wise ops (no external C++ kernel), targeting a single
compute tile on NPU2 (Krackan Point / NPU6).

Usage:
    cd /home/dorje/work/AI/parakeet-aie
    uv run python examples/hello-vector-add/vector_add.py
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 1. MLIR generation  (always works -- pure Python, no hardware needed)
# ---------------------------------------------------------------------------

def generate_mlir_module():
    """Build the vector-add IRON program and return the MLIR module."""
    from aie.iron import ObjectFifo, Program, Runtime, Worker
    from aie.iron.device import NPU2
    from aie.iron.placers import SequentialPlacer
    from aie.iron.controlflow import range_

    N = 1024          # total vector length
    n = 256           # tile size (elements per ObjectFifo buffer)
    N_div_n = N // n  # number of tiles
    dtype = np.int16

    tensor_ty = np.ndarray[(N,), np.dtype[dtype]]
    tile_ty = np.ndarray[(n,), np.dtype[dtype]]

    # ObjectFifos: two inputs, one output, depth=2 for double-buffering
    of_in1 = ObjectFifo(tile_ty, name="in1")
    of_in2 = ObjectFifo(tile_ty, name="in2")
    of_out = ObjectFifo(tile_ty, name="out")

    def core_body(of_a, of_b, of_c):
        """Runs on a single AIE compute tile in an infinite loop."""
        for _ in range_(N_div_n):
            a = of_a.acquire(1)
            b = of_b.acquire(1)
            c = of_c.acquire(1)
            for j in range_(n):
                c[j] = a[j] + b[j]
            of_a.release(1)
            of_b.release(1)
            of_c.release(1)

    worker = Worker(
        core_body,
        fn_args=[of_in1.cons(), of_in2.cons(), of_out.prod()],
    )

    rt = Runtime()
    with rt.sequence(tensor_ty, tensor_ty, tensor_ty) as (a_data, b_data, c_data):
        rt.start(worker)
        rt.fill(of_in1.prod(), a_data)
        rt.fill(of_in2.prod(), b_data)
        rt.drain(of_out.cons(), c_data, wait=True)

    dev = NPU2()
    prog = Program(dev, rt)
    module = prog.resolve_program(SequentialPlacer())
    return module


# ---------------------------------------------------------------------------
# 2. Compilation  (needs aiecc + Peano compiler)
# ---------------------------------------------------------------------------

def compile_module(module, work_dir: Path):
    """Compile the MLIR module to xclbin + instruction binary.

    Returns (xclbin_path, insts_path) on success, raises on failure.
    """
    from aie.utils.compile.utils import compile_mlir_module

    xclbin_path = work_dir / "final.xclbin"
    insts_path = work_dir / "insts.bin"

    compile_mlir_module(
        mlir_module=module,
        insts_path=str(insts_path),
        xclbin_path=str(xclbin_path),
        work_dir=str(work_dir),
    )
    return xclbin_path, insts_path


# ---------------------------------------------------------------------------
# 3. Execution  (needs pyxrt + /dev/accel/accel0)
# ---------------------------------------------------------------------------

def run_on_npu(xclbin_path: Path, insts_path: Path):
    """Load the compiled kernel and run vector add on the NPU.

    Returns (input_a, input_b, expected, got, match) tuple.
    """
    from aie.utils import DefaultNPURuntime
    from aie.utils.npukernel import NPUKernel

    if DefaultNPURuntime is None:
        raise RuntimeError(
            "DefaultNPURuntime is None -- pyxrt is not importable. "
            "XRT runtime is required to execute on the NPU."
        )

    N = 1024
    dtype = np.int16

    kernel = NPUKernel(xclbin_path, insts_path, kernel_name="MLIR_AIE")

    # Allocate NPU-accessible tensors
    from aie.utils import tensor as npu_tensor

    a = npu_tensor(np.arange(N, dtype=dtype))
    b = npu_tensor(np.full(N, 10, dtype=dtype))
    c = npu_tensor(np.zeros(N, dtype=dtype))

    # Execute on NPU (blocking)
    kernel(a, b, c)

    # Read results back
    a_np = np.array(a, dtype=dtype)
    b_np = np.array(b, dtype=dtype)
    c_np = np.array(c, dtype=dtype)
    expected = (a_np + b_np).astype(dtype)
    match = np.array_equal(c_np, expected)

    return a_np, b_np, expected, c_np, match


# ---------------------------------------------------------------------------
# 4. Main: run all stages, report results
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.DEBUG if os.environ.get("AIE_LOG_LEVEL") else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("vector_add")

    # ---- Stage 1: Generate MLIR ----
    print("=" * 60)
    print("Stage 1: MLIR generation")
    print("=" * 60)
    try:
        module = generate_mlir_module()
        print("MLIR generation: OK")
        mlir_str = str(module)
        print(f"  Module size: {len(mlir_str)} chars")
        print(f"  First 500 chars:\n{mlir_str[:500]}")
    except Exception:
        print("MLIR generation: FAIL")
        traceback.print_exc()
        sys.exit(1)

    # ---- Stage 2: Compile ----
    print()
    print("=" * 60)
    print("Stage 2: Compilation (aiecc + Peano)")
    print("=" * 60)

    work_dir = Path(tempfile.mkdtemp(prefix="vector_add_"))
    print(f"  Work directory: {work_dir}")

    # Save MLIR for inspection regardless of compilation outcome
    mlir_path = work_dir / "aie.mlir"
    with open(mlir_path, "w") as f:
        f.write(mlir_str)
    print(f"  MLIR saved to: {mlir_path}")

    xclbin_path = None
    insts_path = None
    try:
        xclbin_path, insts_path = compile_module(module, work_dir)
        print("Compilation: OK")
        print(f"  xclbin: {xclbin_path} ({xclbin_path.stat().st_size} bytes)")
        print(f"  insts:  {insts_path} ({insts_path.stat().st_size} bytes)")
    except Exception as e:
        print(f"Compilation: FAIL")
        traceback.print_exc()
        print()
        _diagnose_compilation_failure(e)

    # ---- Stage 3: Execute on NPU ----
    if xclbin_path and insts_path:
        print()
        print("=" * 60)
        print("Stage 3: NPU execution")
        print("=" * 60)
        try:
            a, b, expected, got, match = run_on_npu(xclbin_path, insts_path)
            if match:
                print("NPU vector add: PASS")
            else:
                print("NPU vector add: FAIL (wrong result)")
            print(f"  Input A:  {a[:10]}...")
            print(f"  Input B:  {b[:10]}...")
            print(f"  Expected: {expected[:10]}...")
            print(f"  Got:      {got[:10]}...")
            print(f"  Match: {match}")
        except Exception:
            print("NPU execution: FAIL")
            traceback.print_exc()
            print()
            _diagnose_runtime_failure()
    else:
        print()
        print("=" * 60)
        print("Stage 3: NPU execution -- SKIPPED (compilation failed)")
        print("=" * 60)
        _print_environment_summary()


def _diagnose_compilation_failure(exc: Exception):
    """Print diagnostic information for compilation failures."""
    print("--- Compilation Diagnosis ---")

    # Check Peano
    try:
        import aie.compiler.aiecc.configure as config
        peano_dir = config.peano_install_dir
        print(f"  Peano install dir (from configure): {peano_dir}")
        if peano_dir == "peano_not_found" or not os.path.isdir(peano_dir):
            print("  ISSUE: Peano compiler is NOT installed.")
            print("  Peano (llvm-aie) is the LLVM-based compiler for AIE targets.")
            print("  Install from: https://github.com/Xilinx/llvm-aie/releases")
            print("  Then set PEANO_INSTALL_DIR or rebuild mlir-aie with Peano path.")
        else:
            peano_cxx = os.path.join(peano_dir, "bin", "clang++")
            print(f"  Peano clang++: {peano_cxx} (exists={os.path.exists(peano_cxx)})")
    except Exception as e:
        print(f"  Could not check Peano config: {e}")

    # Check aiecc
    import shutil
    aiecc_bin = shutil.which("aiecc")
    print(f"  aiecc binary: {aiecc_bin or 'NOT FOUND in PATH'}")

    print()


def _diagnose_runtime_failure():
    """Print diagnostic information for runtime failures."""
    print("--- Runtime Diagnosis ---")

    # Check pyxrt
    try:
        import pyxrt
        print(f"  pyxrt: importable")
    except ImportError as e:
        print(f"  pyxrt: NOT importable ({e})")
        print("  pyxrt is the Python binding for XRT (Xilinx Runtime).")
        print("  It is installed with the xrt package but may be built for")
        print("  a different Python version than this environment.")

    # Check device
    if os.path.exists("/dev/accel/accel0"):
        st = os.stat("/dev/accel/accel0")
        print(f"  /dev/accel/accel0: exists (mode={oct(st.st_mode)})")
    else:
        print("  /dev/accel/accel0: NOT FOUND")

    print()


def _print_environment_summary():
    """Print a summary of the environment for debugging."""
    print()
    print("--- Environment Summary ---")
    print(f"  Python: {sys.version}")
    print(f"  Platform: {sys.platform}")

    try:
        import aie
        print(f"  mlir-aie: importable (path={aie.__file__})")
    except ImportError:
        print("  mlir-aie: NOT importable")

    try:
        import pyxrt
        print("  pyxrt: importable")
    except ImportError as e:
        print(f"  pyxrt: NOT importable ({e})")

    # Check pyxrt .so locations
    import glob
    pyxrt_sos = glob.glob("/usr/lib/python*/site-packages/pyxrt*")
    if pyxrt_sos:
        print(f"  System pyxrt .so files: {pyxrt_sos}")
    else:
        print("  System pyxrt .so files: none found")

    try:
        import aie.compiler.aiecc.configure as config
        print(f"  Peano install dir: {config.peano_install_dir}")
    except Exception:
        print("  Peano install dir: unknown")

    import shutil
    aiecc_bin = shutil.which("aiecc")
    print(f"  aiecc: {aiecc_bin or 'NOT in PATH'}")

    if os.path.exists("/dev/accel/accel0"):
        print("  /dev/accel/accel0: exists")
    else:
        print("  /dev/accel/accel0: NOT FOUND")

    print()
    print("To resolve:")
    print("  1. Install Peano (llvm-aie) from https://github.com/Xilinx/llvm-aie/releases")
    print("  2. Ensure pyxrt is available for Python 3.12 (system package is for 3.14)")
    print("  3. Set PEANO_INSTALL_DIR env var or rebuild mlir-aie with --peano=<path>")


if __name__ == "__main__":
    main()
