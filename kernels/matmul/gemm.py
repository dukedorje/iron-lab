"""General INT8 GEMM IRON kernel for a single AIE2P tile.

Drives the C++ tile kernel in ``gemm_kernel.cc``.

Sprint-001 -- smoke tier.  This script proves the build-and-run path with a
plausibility check (zero input -> zero output, identity-like check).

Tiling layout
=============

Tile DM on a single AIE2P compute tile is 64 KB.  For the smoke-tier
defaults (M=64, N=64, K=64):

* A input ObjectFifo  -- tile = (M, K) int8 = 4096 bytes (depth=2)
* B weights ObjectFifo -- tile = (K, N) int8 = 4096 bytes (depth=1, stationary)
* C output ObjectFifo -- tile = (M, N) int8 = 4096 bytes (depth=2)

Total: ~16 KB -- comfortably under the 64 KB AIE2P tile DM limit.

The B matrix is weight-stationary: loaded once and held on tile.  A rows
are streamed in and C rows are streamed out, one full tile per call.

Run with::

    just run kernels/matmul/gemm.py
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

# Repo root, used to locate files without depending on cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_CC = Path(__file__).with_name("gemm_kernel.cc")

# Default problem geometry -- small for smoke test.
M_DEFAULT = 64
N_DEFAULT = 64
K_DEFAULT = 64
VEC = 64  # int8 lanes per vector for AIE2P


# ---------------------------------------------------------------------------
# 1. MLIR generation
# ---------------------------------------------------------------------------

def build_program(M: int, N: int, K: int):
    """Build the IRON program for an (M, K) x (K, N) -> (M, N) GEMM.

    Buffers visible to the host (flat int8 in DRAM):
        a_arr   size = M * K   -- input A matrix
        b_arr   size = K * N   -- weight B matrix (stationary)
        c_arr   size = M * N   -- output C matrix
    """
    from aie.iron import ExternalFunction, ObjectFifo, Program, Runtime, Worker
    from aie.iron.device import NPU2
    from aie.utils.config import cxx_header_path

    a_total = M * K
    b_total = K * N
    c_total = M * N

    a_ty  = np.ndarray[(a_total,), np.dtype[np.int8]]
    b_ty  = np.ndarray[(b_total,), np.dtype[np.int8]]
    c_ty  = np.ndarray[(c_total,), np.dtype[np.int8]]

    # Tile-level buffer types (full matrix passes in one shot for smoke tier)
    a_tile_ty = np.ndarray[(a_total,), np.dtype[np.int8]]
    b_tile_ty = np.ndarray[(b_total,), np.dtype[np.int8]]
    c_tile_ty = np.ndarray[(c_total,), np.dtype[np.int8]]

    of_a = ObjectFifo(a_tile_ty, depth=2, name="gemm_a")
    of_b = ObjectFifo(b_tile_ty, depth=1, name="gemm_b")
    of_c = ObjectFifo(c_tile_ty, depth=2, name="gemm_c")

    # External C++ kernel
    # arg_types: (a, b, c, M_tile, N_tile, K_dim, shift, bias)
    gemm_step = ExternalFunction(
        "gemm_tile_step",
        source_file=str(KERNEL_CC),
        arg_types=[a_tile_ty, b_tile_ty, c_tile_ty,
                   np.int32, np.int32, np.int32, np.int32, np.int32],
        include_dirs=[cxx_header_path()],
    )

    def core_body(of_a, of_b, of_c, gemm_fn):
        # Acquire weights once -- weight-stationary.
        b_buf = of_b.acquire(1)
        a_buf = of_a.acquire(1)
        c_buf = of_c.acquire(1)
        # shift=0, bias=0 -> raw int32 -> saturate to int8.
        gemm_fn(a_buf, b_buf, c_buf, M, N, K, 0, 0)
        of_a.release(1)
        of_c.release(1)
        of_b.release(1)

    worker = Worker(
        core_body,
        fn_args=[of_a.cons(), of_b.cons(), of_c.prod(), gemm_step],
    )

    rt = Runtime()
    with rt.sequence(a_ty, b_ty, c_ty) as (a_arr, b_arr, c_arr):
        rt.start(worker)
        rt.fill(of_b.prod(), b_arr)
        rt.fill(of_a.prod(), a_arr)
        rt.drain(of_c.cons(), c_arr, wait=True)

    prog = Program(NPU2(), rt)
    module = prog.resolve_program()
    return module, gemm_step


# ---------------------------------------------------------------------------
# 2. Compilation (external C++ kernel + MLIR module via aiecc)
# ---------------------------------------------------------------------------

def compile_program(module, gemm_kernel, work_dir: Path):
    """Compile both the C++ tile kernel and the MLIR module.

    Mirrors what ``@iron.jit`` does internally: compile the
    ``ExternalFunction`` to an .o in the work dir, then run aiecc on the
    MLIR module so its ``link_with`` reference resolves to that .o.
    """
    from aie.utils.compile.utils import (
        compile_external_kernel,
        compile_mlir_module,
    )

    xclbin_path = work_dir / "gemm.xclbin"
    insts_path = work_dir / "gemm_insts.bin"

    # Target arch is fixed by the chosen device (NPU2 / Krackan -> aie2p).
    compile_external_kernel(gemm_kernel, str(work_dir), target_arch="aie2p")

    compile_mlir_module(
        mlir_module=module,
        insts_path=str(insts_path),
        xclbin_path=str(xclbin_path),
        work_dir=str(work_dir),
    )
    return xclbin_path, insts_path


# ---------------------------------------------------------------------------
# 3. Execution + plausibility checks
# ---------------------------------------------------------------------------

def run_on_npu(xclbin_path: Path, insts_path: Path, M: int, N: int, K: int):
    """Load the compiled kernel and run smoke-tier scenarios.

    Returns a list of (label, passed, detail) tuples for reporting.
    """
    from aie.utils import tensor as npu_tensor
    from aie.utils.npukernel import NPUKernel

    kernel = NPUKernel(xclbin_path, insts_path, kernel_name="MLIR_AIE")

    results = []

    def _run(a_np, b_np):
        """Invoke the kernel on (M, K) and (K, N) int8 inputs."""
        a_flat = np.ascontiguousarray(a_np.reshape(-1))
        b_flat = np.ascontiguousarray(b_np.reshape(-1))
        a_buf = npu_tensor(a_flat, dtype=np.int8)
        b_buf = npu_tensor(b_flat, dtype=np.int8)
        c_buf = npu_tensor(np.zeros(M * N, dtype=np.int8), dtype=np.int8)
        kernel(a_buf, b_buf, c_buf)
        return np.array(c_buf, dtype=np.int8).reshape(M, N)

    # --- 1. Zero input -> zero output ---------------------------------------
    a_zero = np.zeros((M, K), dtype=np.int8)
    b_zero = np.zeros((K, N), dtype=np.int8)
    c_zero = _run(a_zero, b_zero)
    zero_pass = bool(np.all(c_zero == 0))
    results.append((
        "zero input -> zero output",
        zero_pass,
        f"min={int(c_zero.min())} max={int(c_zero.max())}",
    ))

    # --- 2. Identity-like check: A=I, B=small -> C should match B rows ------
    # Use small values so int32 accumulation fits in int8 after saturation.
    a_eye = np.eye(M, K, dtype=np.int8)
    b_small = np.ones((K, N), dtype=np.int8)
    c_id = _run(a_eye, b_small)

    # Reference: A @ B in int32 then saturate to int8
    ref = np.clip(
        a_eye.astype(np.int32) @ b_small.astype(np.int32),
        -128, 127,
    ).astype(np.int8)
    id_pass = bool(np.array_equal(c_id, ref))
    diff_count = int(np.sum(c_id != ref))
    results.append((
        "identity A @ ones B -> matches NumPy reference",
        id_pass,
        f"diff_count={diff_count} c[0,:8]={c_id[0, :8].tolist()} ref[0,:8]={ref[0, :8].tolist()}",
    ))

    # --- 3. Output shape and dtype -----------------------------------------
    shape_pass = (c_id.shape == (M, N)) and (c_id.dtype == np.int8)
    results.append((
        "output shape & dtype",
        shape_pass,
        f"shape={c_id.shape} dtype={c_id.dtype}",
    ))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--M", type=int, default=M_DEFAULT, help="M dimension (default: 64)")
    p.add_argument("--N", type=int, default=N_DEFAULT, help="N dimension (default: 64)")
    p.add_argument("--K", type=int, default=K_DEFAULT, help="K dimension (default: 64)")
    p.add_argument(
        "--keep-work-dir", action="store_true",
        help="don't delete the build directory; print its path",
    )
    p.add_argument(
        "--no-run", action="store_true",
        help="generate + compile only; skip NPU execution",
    )
    args = p.parse_args()

    M, N, K = args.M, args.N, args.K

    print("=" * 70)
    print(f"Stage 1: MLIR generation  (M={M}, N={N}, K={K})")
    print("=" * 70)
    try:
        module, gemm_kernel = build_program(M, N, K)
        mlir_str = str(module)
        print(f"MLIR generation: OK ({len(mlir_str)} chars)")
    except Exception:
        print("MLIR generation: FAIL")
        traceback.print_exc()
        sys.exit(1)

    print()
    print("=" * 70)
    print("Stage 2: Compilation (Peano + aiecc)")
    print("=" * 70)
    work_dir = Path(tempfile.mkdtemp(prefix="gemm_"))
    print(f"  work_dir: {work_dir}")
    (work_dir / "aie.mlir").write_text(mlir_str)

    try:
        xclbin_path, insts_path = compile_program(module, gemm_kernel, work_dir)
        print(
            f"Compilation: OK\n"
            f"  xclbin: {xclbin_path} ({xclbin_path.stat().st_size} bytes)\n"
            f"  insts:  {insts_path} ({insts_path.stat().st_size} bytes)"
        )
    except Exception:
        print("Compilation: FAIL")
        traceback.print_exc()
        if args.keep_work_dir:
            print(f"  (kept work_dir at {work_dir} for inspection)")
        sys.exit(2)

    if args.no_run:
        print()
        print("--no-run set; skipping NPU execution.")
        if args.keep_work_dir:
            print(f"  (kept work_dir at {work_dir})")
        return

    print()
    print("=" * 70)
    print("Stage 3: NPU execution + smoke checks")
    print("=" * 70)
    try:
        results = run_on_npu(xclbin_path, insts_path, M, N, K)
    except Exception:
        print("NPU execution: FAIL")
        traceback.print_exc()
        if args.keep_work_dir:
            print(f"  (kept work_dir at {work_dir})")
        sys.exit(3)

    all_pass = True
    for label, passed, detail in results:
        status = "PASS" if passed else "FAIL"
        all_pass = all_pass and passed
        print(f"  [{status}] {label}    {detail}")

    print()
    if all_pass:
        print("gemm smoke: PASS")
    else:
        print("gemm smoke: FAIL (see details above)")

    if args.keep_work_dir:
        print(f"\n(kept work_dir at {work_dir})")
    else:
        try:
            import shutil
            shutil.rmtree(work_dir)
        except OSError:
            pass

    sys.exit(0 if all_pass else 4)


if __name__ == "__main__":
    main()
