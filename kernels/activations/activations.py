"""Activation function IRON kernels (SiLU, GeLU) for the parakeet conformer.

Single-tile, element-wise, INT8.  Drives the C++ tile kernel in
``activations_kernel.cc``.

Sprint-001 -- smoke tier.  Correctness against the NumPy reference is the
job of the correctness-validation story; this script proves the
build-and-run path with a plausibility check (identity-like input passes
through with expected sign, non-trivial input matches the NumPy reference
within ±1 LSB requantization tolerance).

Tiling layout
=============

Activation functions are element-wise -- no spatial neighbourhood needed.
We stream **one input row per kernel call** (one timestep, C channels):

* Input ObjectFifo  -- tile = (C,) int8 = 1024 bytes (depth=2)
* Output ObjectFifo -- tile = (C,) int8 = 1024 bytes (depth=2)
* No weights needed.

Tile DM cost: 2 * 1024 * 2 (depth) = 4096 bytes -- negligible.

Run with::

    just run kernels/activations/activations.py
    just run kernels/activations/activations.py --activation gelu
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_CC = Path(__file__).with_name("activations_kernel.cc")

# Problem geometry -- fixed for the parakeet encoder.
C = 1024  # channels


# ---------------------------------------------------------------------------
# 1. MLIR generation -- SiLU
# ---------------------------------------------------------------------------

def build_silu_program(T: int):
    """Build the IRON program for SiLU over ``T`` output timesteps.

    Buffers visible to the host (flat int8 in DRAM):
        in_arr  size = T * C   -- T rows of C int8 activations
        out_arr size = T * C   -- T rows of C int8 results
    """
    from aie.iron import ExternalFunction, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import NPU2
    from aie.utils.config import cxx_header_path

    in_total  = T * C
    out_total = T * C
    row_size  = C

    in_ty  = np.ndarray[(in_total,),  np.dtype[np.int8]]
    out_ty = np.ndarray[(out_total,), np.dtype[np.int8]]
    row_ty = np.ndarray[(row_size,),  np.dtype[np.int8]]

    of_in  = ObjectFifo(row_ty, depth=2, name="silu_in")
    of_out = ObjectFifo(row_ty, depth=2, name="silu_out")

    # External C++ kernel -- one call processes one output timestep (one row).
    # arg_types: (in_row, out_row, C_dim, in_zp, out_scale)
    silu_step = ExternalFunction(
        "silu_step",
        source_file=str(KERNEL_CC),
        arg_types=[row_ty, row_ty, np.int32, np.int32, np.float32],
        include_dirs=[cxx_header_path()],
    )

    def core_body(of_in, of_out, silu_fn):
        for _ in range_(T):
            in_buf  = of_in.acquire(1)
            out_buf = of_out.acquire(1)
            # in_zp=0, out_scale=1.0 -> identity-like (no requant shift)
            # Story 2.3 will tune these once requantization is wired.
            silu_fn(in_buf, out_buf, C, 0, 1.0)
            of_in.release(1)
            of_out.release(1)

    worker = Worker(
        core_body,
        fn_args=[of_in.cons(), of_out.prod(), silu_step],
    )

    rt = Runtime()
    with rt.sequence(in_ty, out_ty) as (in_arr, out_arr):
        rt.start(worker)
        rt.fill(of_in.prod(), in_arr)
        rt.drain(of_out.cons(), out_arr, wait=True)

    prog = Program(NPU2(), rt)
    module = prog.resolve_program()
    return module, silu_step


# ---------------------------------------------------------------------------
# 1b. MLIR generation -- GeLU
# ---------------------------------------------------------------------------

def build_gelu_program(T: int):
    """Build the IRON program for GeLU over ``T`` output timesteps.

    Same layout as SiLU -- purely element-wise, no weights.
    """
    from aie.iron import ExternalFunction, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import NPU2
    from aie.utils.config import cxx_header_path

    in_total  = T * C
    out_total = T * C
    row_size  = C

    in_ty  = np.ndarray[(in_total,),  np.dtype[np.int8]]
    out_ty = np.ndarray[(out_total,), np.dtype[np.int8]]
    row_ty = np.ndarray[(row_size,),  np.dtype[np.int8]]

    of_in  = ObjectFifo(row_ty, depth=2, name="gelu_in")
    of_out = ObjectFifo(row_ty, depth=2, name="gelu_out")

    gelu_step = ExternalFunction(
        "gelu_step",
        source_file=str(KERNEL_CC),
        arg_types=[row_ty, row_ty, np.int32, np.int32, np.float32],
        include_dirs=[cxx_header_path()],
    )

    def core_body(of_in, of_out, gelu_fn):
        for _ in range_(T):
            in_buf  = of_in.acquire(1)
            out_buf = of_out.acquire(1)
            gelu_fn(in_buf, out_buf, C, 0, 1.0)
            of_in.release(1)
            of_out.release(1)

    worker = Worker(
        core_body,
        fn_args=[of_in.cons(), of_out.prod(), gelu_step],
    )

    rt = Runtime()
    with rt.sequence(in_ty, out_ty) as (in_arr, out_arr):
        rt.start(worker)
        rt.fill(of_in.prod(), in_arr)
        rt.drain(of_out.cons(), out_arr, wait=True)

    prog = Program(NPU2(), rt)
    module = prog.resolve_program()
    return module, gelu_step


# ---------------------------------------------------------------------------
# 2. Compilation
# ---------------------------------------------------------------------------

def compile_program(module, kernel_fn, xclbin_name: str, insts_name: str,
                    work_dir: Path):
    """Compile both the C++ tile kernel and the MLIR module.

    Mirrors what ``@iron.jit`` does internally.
    """
    from aie.utils.compile.utils import (
        compile_external_kernel,
        compile_mlir_module,
    )

    xclbin_path = work_dir / xclbin_name
    insts_path  = work_dir / insts_name

    compile_external_kernel(kernel_fn, str(work_dir), target_arch="aie2p")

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

def run_on_npu(xclbin_path: Path, insts_path: Path, T: int,
               activation: str) -> list:
    """Load the compiled kernel and run smoke-tier scenarios.

    Returns a list of (label, passed, detail) tuples for reporting.
    """
    from aie.utils import tensor as npu_tensor
    from aie.utils.npukernel import NPUKernel
    from reference.numpy_kernels.activations import silu_int8, gelu_int8

    kernel = NPUKernel(xclbin_path, insts_path, kernel_name="MLIR_AIE")
    act_fn = silu_int8 if activation == "silu" else gelu_int8

    results = []

    def _run(input_flat: np.ndarray) -> np.ndarray:
        in_buf  = npu_tensor(input_flat, dtype=np.int8)
        out_buf = npu_tensor(np.zeros(T * C, dtype=np.int8), dtype=np.int8)
        kernel(in_buf, out_buf)
        return np.array(out_buf, dtype=np.int8).reshape(T, C)

    # --- 1. Zero input -- activation of zero is zero for both SiLU and GeLU --
    zin  = np.zeros((T, C), dtype=np.int8)
    zout = _run(zin.reshape(-1))
    zero_pass = bool(np.all(zout == 0))
    results.append((
        "zero input -> zero output",
        zero_pass,
        f"min={int(zout.min())} max={int(zout.max())}",
    ))

    # --- 2. Small positive input matches NumPy reference --------------------
    rng  = np.random.default_rng(42)
    xin  = rng.integers(-32, 32, size=(T, C)).astype(np.int8)
    xout = _run(xin.reshape(-1))
    ref  = act_fn(xin, input_zero_point=0, output_scale=1.0)
    # Allow ±1 LSB tolerance from float<->int rounding differences.
    close_pass = bool(np.all(np.abs(xout.astype(np.int32) - ref.astype(np.int32)) <= 1))
    diff_max   = int(np.max(np.abs(xout.astype(np.int32) - ref.astype(np.int32))))
    results.append((
        f"{activation} output matches NumPy reference (±1 LSB)",
        close_pass,
        f"max_diff={diff_max} xout[0,:8]={xout[0, :8].tolist()} ref[0,:8]={ref[0, :8].tolist()}",
    ))

    # --- 3. Output shape and dtype ------------------------------------------
    shape_pass = (xout.shape == (T, C)) and (xout.dtype == np.int8)
    results.append((
        "output shape & dtype",
        shape_pass,
        f"shape={xout.shape} dtype={xout.dtype}",
    ))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--T", type=int, default=32,
        help="output timesteps (default: 32, the smoke-tier size)",
    )
    p.add_argument(
        "--activation", choices=["silu", "gelu"], default="silu",
        help="which activation to compile and run (default: silu)",
    )
    p.add_argument(
        "--keep-work-dir", action="store_true",
        help="don't delete the build directory; print its path",
    )
    p.add_argument(
        "--no-run", action="store_true",
        help="generate + compile only; skip NPU execution",
    )
    args = p.parse_args()

    act = args.activation

    print("=" * 70)
    print(f"Stage 1: MLIR generation  (activation={act}, T={args.T}, C={C})")
    print("=" * 70)
    try:
        if act == "silu":
            module, kernel_fn = build_silu_program(args.T)
        else:
            module, kernel_fn = build_gelu_program(args.T)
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
    work_dir = Path(tempfile.mkdtemp(prefix=f"{act}_"))
    print(f"  work_dir: {work_dir}")
    (work_dir / "aie.mlir").write_text(mlir_str)

    xclbin_name = f"{act}.xclbin"
    insts_name  = f"{act}_insts.bin"

    try:
        xclbin_path, insts_path = compile_program(
            module, kernel_fn, xclbin_name, insts_name, work_dir,
        )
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
        results = run_on_npu(xclbin_path, insts_path, args.T, act)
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
        print(f"{act} smoke: PASS")
    else:
        print(f"{act} smoke: FAIL (see details above)")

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
