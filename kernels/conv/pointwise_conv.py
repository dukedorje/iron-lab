"""Pointwise (1x1) convolution IRON kernel for the parakeet conformer.

Single-tile, weight-stationary, INT8.  Drives the C++ tile kernel in
``pointwise_conv_kernel.cc``.

A pointwise conv is a GEMM: each timestep's C_in channels are multiplied by
a (C_in, C_out) weight matrix to produce C_out output channels.

Sprint-001 Story 2.3 -- smoke tier.  Uses reduced dimensions (C_in=C_out=64)
so the weight tile fits in AIE2P tile DM (64 KB).  Full parakeet dims
(C_in=C_out=1024) require 2 MB of weights and need a multi-pass tiling
strategy -- see TODO below.

Tiling layout
=============

Tile DM on a single AIE2P compute tile is 64 KB.

For the smoke tier (C_in=C_out=64):
  Input  ObjectFifo: (C_in=64,)          int8  =   64 B, depth=2 ->   128 B
  Output ObjectFifo: (C_out=64,)         int8  =   64 B, depth=2 ->   128 B
  Weight ObjectFifo: (C_in*C_out=4096,)  int16 = 8192 B, depth=1 -> 8192 B
  Total: ~8.5 KB -- well under the 64 KB limit.

For full parakeet dims (C_in=C_out=1024):
  C_in * C_out * 2 = 2 MB -- WAY too big for tile DM.
  TODO: implement multi-pass tiling that streams weight tiles and accumulates
  partial sums; or use a multi-tile systolic array layout.

The host provides:
  in_arr   -- (T, C_in) int8 activations, streamed one row per step
  w_arr    -- (C_in, C_out) int16 weights, C_in-major, stationary
  out_arr  -- (T, C_out) int8 outputs, one row per step

Run with::

    just run kernels/conv/pointwise_conv.py
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

# Repo root, used to locate fixtures without depending on cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_CC = Path(__file__).with_name("pointwise_conv_kernel.cc")

# Smoke-tier problem geometry -- reduced so weights fit in tile DM.
# Full parakeet dims are C_in=C_out=1024, which needs multi-tile tiling.
C_IN  = 64    # input channels (smoke tier)
C_OUT = 64    # output channels (smoke tier)
VEC   = 64    # int8 lanes per vector for AIE2P element-wise ops


# ---------------------------------------------------------------------------
# 1. MLIR generation
# ---------------------------------------------------------------------------

def build_program(T: int, c_in: int = C_IN, c_out: int = C_OUT):
    """Build the IRON program for ``T`` output timesteps.

    Buffers visible to the host (flat int8 / int16 in DRAM):
        in_arr   size = T * c_in    -- T rows of c_in int8 activations
        w_arr    size = c_in * c_out -- stationary weights (int16, C_in-major)
        out_arr  size = T * c_out   -- T rows of c_out int8 outputs
    """
    from aie.iron import ExternalFunction, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import NPU2
    from aie.utils.config import cxx_header_path

    in_total  = T * c_in
    out_total = T * c_out
    w_total   = c_in * c_out

    in_ty  = np.ndarray[(in_total,),  np.dtype[np.int8]]
    out_ty = np.ndarray[(out_total,), np.dtype[np.int8]]
    # Weights are INT16 for zero-point headroom (same trick as dwconv).
    w_ty   = np.ndarray[(w_total,),   np.dtype[np.int16]]

    # Per-step buffer types: one input row, one output row.
    row_in_ty  = np.ndarray[(c_in,),  np.dtype[np.int8]]
    row_out_ty = np.ndarray[(c_out,), np.dtype[np.int8]]

    of_in  = ObjectFifo(row_in_ty,  depth=2, name="pwconv_in")
    of_out = ObjectFifo(row_out_ty, depth=2, name="pwconv_out")
    of_w   = ObjectFifo(w_ty,       depth=1, name="pwconv_w")

    # External C++ kernel -- one call processes one output timestep.
    # arg_types: (row_in, weights_i16, row_out, C_in, C_out, shift, bias)
    pwconv_step = ExternalFunction(
        "pointwise_conv_step",
        source_file=str(KERNEL_CC),
        arg_types=[row_in_ty, w_ty, row_out_ty, np.int32, np.int32, np.int32, np.int32],
        include_dirs=[cxx_header_path()],
    )

    def core_body(of_in, of_w, of_out, pwconv_fn):
        # Acquire weights once -- weight-stationary.
        w_buf = of_w.acquire(1)
        for _ in range_(T):
            in_buf  = of_in.acquire(1)
            out_buf = of_out.acquire(1)
            # shift=0, bias=0 -> raw int32 -> saturate to int8.
            # Story 2.3 will tune these once requantization is wired.
            pwconv_fn(in_buf, w_buf, out_buf, c_in, c_out, 0, 0)
            of_in.release(1)
            of_out.release(1)
        of_w.release(1)

    worker = Worker(
        core_body,
        fn_args=[of_in.cons(), of_w.cons(), of_out.prod(), pwconv_step],
    )

    rt = Runtime()
    with rt.sequence(in_ty, w_ty, out_ty) as (in_arr, w_arr, out_arr):
        rt.start(worker)
        rt.fill(of_w.prod(), w_arr)
        rt.fill(of_in.prod(), in_arr)
        rt.drain(of_out.cons(), out_arr, wait=True)

    prog = Program(NPU2(), rt)
    module = prog.resolve_program()
    return module, pwconv_step


# ---------------------------------------------------------------------------
# 2. Compilation (external C++ kernel + MLIR module via aiecc)
# ---------------------------------------------------------------------------

def compile_program(module, pwconv_kernel, work_dir: Path):
    """Compile both the C++ tile kernel and the MLIR module.

    Mirrors what ``@iron.jit`` does internally: compile the
    ``ExternalFunction`` to an .o in the work dir, then run aiecc on the
    MLIR module so its ``link_with`` reference resolves to that .o.
    """
    from aie.utils.compile.utils import (
        compile_external_kernel,
        compile_mlir_module,
    )

    xclbin_path = work_dir / "pointwise_conv.xclbin"
    insts_path  = work_dir / "pointwise_conv_insts.bin"

    # Target arch is fixed by the chosen device (NPU2 / Krackan -> aie2p).
    compile_external_kernel(pwconv_kernel, str(work_dir), target_arch="aie2p")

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
               c_in: int = C_IN, c_out: int = C_OUT):
    """Load the compiled kernel and run smoke-tier scenarios.

    Returns a list of (label, passed, detail) tuples for reporting.
    """
    from aie.utils import tensor as npu_tensor
    from aie.utils.npukernel import NPUKernel

    kernel = NPUKernel(xclbin_path, insts_path, kernel_name="MLIR_AIE")

    # Weights: (c_in, c_out) int16, zero-point already subtracted -> all ones
    # for smoke tier so reference is easy to compute.
    w_i16 = np.ones((c_in, c_out), dtype=np.int16)
    w_flat = np.ascontiguousarray(w_i16).reshape(-1)

    def _run(input_2d: np.ndarray):
        """Invoke the kernel on a (T, c_in) signed int8 input."""
        in_flat  = np.ascontiguousarray(input_2d).reshape(-1)
        out_flat = np.zeros(T * c_out, dtype=np.int8)
        in_buf  = npu_tensor(in_flat,  dtype=np.int8)
        w_buf   = npu_tensor(w_flat,   dtype=np.int16)
        out_buf = npu_tensor(out_flat, dtype=np.int8)
        kernel(in_buf, w_buf, out_buf)
        return np.array(out_buf, dtype=np.int8).reshape(T, c_out)

    results = []

    # --- 1. Zero input -> zero output ---------------------------------------
    zin  = np.zeros((T, c_in), dtype=np.int8)
    zout = _run(zin)
    zero_pass = bool(np.all(zout == 0))
    results.append((
        "zero input -> zero output",
        zero_pass,
        f"min={int(zout.min())} max={int(zout.max())}",
    ))

    # --- 2. Constant input -> matches NumPy ---------------------------------
    # With w=all-ones and input=all-1s: each output = sum of c_in ones = c_in.
    # Saturated to int8: clip(c_in, -128, 127).
    cval = np.int8(1)
    cin  = np.full((T, c_in), cval, dtype=np.int8)
    cout = _run(cin)

    in_i32 = cin.astype(np.int32)
    w_i32  = w_i16.astype(np.int32)
    acc    = in_i32 @ w_i32   # (T, c_out) int32
    ref    = np.clip(acc, -128, 127).astype(np.int8)

    const_pass  = bool(np.array_equal(cout, ref))
    diff_count  = int(np.sum(cout != ref))
    results.append((
        "constant input -> matches NumPy reference",
        const_pass,
        f"diff_count={diff_count} cout[0,:4]={cout[0, :4].tolist()} ref[0,:4]={ref[0, :4].tolist()}",
    ))

    # --- 3. Output shape and dtype -----------------------------------------
    shape_pass = (cout.shape == (T, c_out)) and (cout.dtype == np.int8)
    results.append((
        "output shape & dtype",
        shape_pass,
        f"shape={cout.shape} dtype={cout.dtype}",
    ))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--T", type=int, default=32,
        help="timesteps (default: 32, the smoke-tier size)",
    )
    p.add_argument(
        "--c-in", type=int, default=C_IN,
        help=f"input channels (default: {C_IN})",
    )
    p.add_argument(
        "--c-out", type=int, default=C_OUT,
        help=f"output channels (default: {C_OUT})",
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

    print("=" * 70)
    print(f"Stage 1: MLIR generation  (T={args.T}, C_in={args.c_in}, C_out={args.c_out})")
    print("=" * 70)
    try:
        module, pwconv_kernel = build_program(args.T, args.c_in, args.c_out)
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
    work_dir = Path(tempfile.mkdtemp(prefix="pointwise_conv_"))
    print(f"  work_dir: {work_dir}")
    (work_dir / "aie.mlir").write_text(mlir_str)

    try:
        xclbin_path, insts_path = compile_program(module, pwconv_kernel, work_dir)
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
        results = run_on_npu(xclbin_path, insts_path, args.T, args.c_in, args.c_out)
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
        print("pointwise_conv smoke: PASS")
    else:
        print("pointwise_conv smoke: FAIL (see details above)")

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
