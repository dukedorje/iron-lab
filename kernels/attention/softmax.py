"""Softmax IRON kernel for the parakeet conformer's attention layer.

Single-tile, INT8.  Drives the C++ tile kernel in ``softmax_kernel.cc``.

Sprint-001 -- smoke tier.  Correctness against NumPy reference is the job of
the validation story; this script proves the build-and-run path with a
plausibility check (uniform input -> uniform output, known input -> matches a
NumPy sanity computation).

Tiling layout
=============

Softmax operates row-wise: for each row of D attention scores, we compute
exp(x_i - max) / sum(exp(x_j - max)) and requantize back to int8.

The host streams rows one at a time; each kernel call processes one row.

Tile DM on a single AIE2P compute tile is 64 KB.  For D=64:

* Input ObjectFifo  -- tile = (D,) int8 = 64 bytes (depth=2)
* Output ObjectFifo -- tile = (D,) int8 = 64 bytes (depth=2)
* No stationary weights needed.

Total SRAM: ~256 B + stack scratch for float intermediates.  Trivially fits.

Run with::

    just run kernels/attention/softmax.py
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
KERNEL_CC = Path(__file__).with_name("softmax_kernel.cc")

# Problem geometry -- configurable attention dimension.
D = 64    # attention dimension (default for smoke test)


# ---------------------------------------------------------------------------
# 1. MLIR generation
# ---------------------------------------------------------------------------

def build_program(T: int, D: int):
    """Build the IRON program for ``T`` rows of ``D`` attention scores.

    Buffers visible to the host (flat int8 in DRAM):
        in_arr  size = T * D   -- T rows of D scores
        out_arr size = T * D   -- T rows of D softmax outputs
    """
    from aie.iron import ExternalFunction, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import NPU2
    from aie.utils.config import cxx_header_path

    in_total = T * D
    out_total = T * D
    row_size = D  # one row (int8)

    in_ty  = np.ndarray[(in_total,),  np.dtype[np.int8]]
    out_ty = np.ndarray[(out_total,), np.dtype[np.int8]]

    row_ty = np.ndarray[(row_size,), np.dtype[np.int8]]

    of_in = ObjectFifo(row_ty, depth=2, name="softmax_in")
    of_out = ObjectFifo(row_ty, depth=2, name="softmax_out")

    # External C++ kernel -- one call processes one row.
    # arg_types signature: (in_row, out_row, D, in_zp, out_scale)
    softmax_fn = ExternalFunction(
        "softmax_step",
        source_file=str(KERNEL_CC),
        arg_types=[row_ty, row_ty, np.int32, np.int32, np.float32],
        include_dirs=[cxx_header_path()],
    )

    def core_body(of_in, of_out, softmax_fn):
        for _ in range_(T):
            in_buf = of_in.acquire(1)
            out_buf = of_out.acquire(1)
            # in_zp=0, out_scale=1/256 (matches NumPy reference default)
            softmax_fn(in_buf, out_buf, D, 0, np.float32(1.0 / 256.0))
            of_in.release(1)
            of_out.release(1)

    worker = Worker(
        core_body,
        fn_args=[of_in.cons(), of_out.prod(), softmax_fn],
    )

    rt = Runtime()
    with rt.sequence(in_ty, out_ty) as (in_arr, out_arr):
        rt.start(worker)
        rt.fill(of_in.prod(), in_arr)
        rt.drain(of_out.cons(), out_arr, wait=True)

    prog = Program(NPU2(), rt)
    module = prog.resolve_program()
    return module, softmax_fn


# ---------------------------------------------------------------------------
# 2. Compilation (external C++ kernel + MLIR module via aiecc)
# ---------------------------------------------------------------------------

def compile_program(module, softmax_kernel, work_dir: Path):
    """Compile both the C++ tile kernel and the MLIR module.

    Mirrors what ``@iron.jit`` does internally: compile the
    ``ExternalFunction`` to an .o in the work dir, then run aiecc on the
    MLIR module so its ``link_with`` reference resolves to that .o.
    """
    from aie.utils.compile.utils import (
        compile_external_kernel,
        compile_mlir_module,
    )

    xclbin_path = work_dir / "softmax.xclbin"
    insts_path = work_dir / "softmax_insts.bin"

    # Target arch is fixed by the chosen device (NPU2 / Krackan -> aie2p).
    compile_external_kernel(softmax_kernel, str(work_dir), target_arch="aie2p")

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

def run_on_npu(xclbin_path: Path, insts_path: Path, T: int, D: int):
    """Load the compiled kernel and run smoke-tier scenarios.

    Returns a list of (label, passed, detail) tuples for reporting.
    """
    from aie.utils import tensor as npu_tensor
    from aie.utils.npukernel import NPUKernel

    kernel = NPUKernel(xclbin_path, insts_path, kernel_name="MLIR_AIE")

    results = []

    def _run(input_rows):
        """Invoke the kernel on a (T, D) signed int8 input."""
        in_flat = np.ascontiguousarray(input_rows.reshape(-1))
        in_buf = npu_tensor(in_flat, dtype=np.int8)
        out_buf = npu_tensor(np.zeros(T * D, dtype=np.int8), dtype=np.int8)
        kernel(in_buf, out_buf)
        return np.array(out_buf, dtype=np.int8).reshape(T, D)

    # --- 1. Uniform input -> uniform output ---------------------------------
    # All elements equal => softmax = 1/D for each.
    # With out_scale=1/256: output = (1/D) / (1/256) = 256/D
    # For D=64: 256/64 = 4 -> all outputs should be 4.
    uin = np.zeros((T, D), dtype=np.int8)
    uout = _run(uin)
    expected_val = int(np.round(256.0 / D))
    uniform_pass = bool(np.all(uout == expected_val))
    results.append((
        f"uniform input -> all outputs = {expected_val}",
        uniform_pass,
        f"min={int(uout.min())} max={int(uout.max())} expected={expected_val}",
    ))

    # --- 2. Known input -> matches NumPy reference ---------------------------
    rng = np.random.default_rng(42)
    rin = rng.integers(-128, 128, size=(T, D)).astype(np.int8)
    rout = _run(rin)

    # Compute NumPy reference
    from reference.numpy_kernels.softmax import softmax_int8
    ref = softmax_int8(rin, input_zero_point=0, output_scale=1.0 / 256.0)

    ref_pass = bool(np.array_equal(rout, ref))
    diff_count = int(np.sum(rout != ref))
    results.append((
        "random input -> matches NumPy reference",
        ref_pass,
        f"diff_count={diff_count} rout[0,:8]={rout[0, :8].tolist()} ref[0,:8]={ref[0, :8].tolist()}",
    ))

    # --- 3. Output shape and dtype ------------------------------------------
    shape_pass = (rout.shape == (T, D)) and (rout.dtype == np.int8)
    results.append((
        "output shape & dtype",
        shape_pass,
        f"shape={rout.shape} dtype={rout.dtype}",
    ))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--T", type=int, default=8,
        help="number of rows (default: 8, the smoke-tier size)",
    )
    p.add_argument(
        "--D", type=int, default=D,
        help=f"attention dimension (default: {D})",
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

    # Override module-level D with command-line value
    d = args.D

    print("=" * 70)
    print(f"Stage 1: MLIR generation  (T={args.T}, D={d})")
    print("=" * 70)
    try:
        module, softmax_kernel = build_program(args.T, d)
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
    work_dir = Path(tempfile.mkdtemp(prefix="softmax_"))
    print(f"  work_dir: {work_dir}")
    (work_dir / "aie.mlir").write_text(mlir_str)

    try:
        xclbin_path, insts_path = compile_program(module, softmax_kernel, work_dir)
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
        results = run_on_npu(xclbin_path, insts_path, args.T, d)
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
        print("softmax smoke: PASS")
    else:
        print("softmax smoke: FAIL (see details above)")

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
