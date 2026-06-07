"""LayerNorm IRON kernel for the parakeet conformer on a single AIE2P tile.

Single-tile, INT8 input/output, float32 gamma/beta.  Drives the C++ tile kernel
in ``layernorm_kernel.cc``.

Sprint-001 -- smoke tier.  Correctness against NumPy reference is the job of
a separate validation script; this script proves the build-and-run path with
plausibility checks (constant input -> expected output shape/dtype).

Tiling layout
=============

Tile DM on a single AIE2P compute tile is 64 KB.  We process one row (timestep)
at a time, keeping gamma and beta stationary:

* Input ObjectFifo  -- tile = (C,) int8  = 1024 bytes (depth=2)
* Output ObjectFifo -- tile = (C,) int8  = 1024 bytes (depth=2)
* Gamma ObjectFifo  -- tile = (C,) float32 = 4096 bytes (depth=1, stationary)
* Beta ObjectFifo   -- tile = (C,) float32 = 4096 bytes (depth=1, stationary)

Total: ~10 KB -- well under the 64 KB AIE2P tile DM limit.

Run with::

    just run kernels/layernorm/layernorm.py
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
KERNEL_CC = Path(__file__).with_name("layernorm_kernel.cc")

# Problem geometry -- fixed for the parakeet conformer.
C = 1024  # channels


# ---------------------------------------------------------------------------
# 1. MLIR generation
# ---------------------------------------------------------------------------

def build_program(T: int):
    """Build the IRON program for ``T`` timesteps (rows).

    Buffers visible to the host (flat in DRAM):
        in_arr    size = T * C        int8    -- input activations
        gamma_arr size = C            float32 -- scale parameter
        beta_arr  size = C            float32 -- shift parameter
        out_arr   size = T * C        int8    -- normalized output
    """
    from aie.iron import ExternalFunction, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import NPU2
    from aie.utils.config import cxx_header_path

    in_total = T * C
    out_total = T * C
    row_size = C

    in_ty    = np.ndarray[(in_total,),  np.dtype[np.int8]]
    out_ty   = np.ndarray[(out_total,), np.dtype[np.int8]]
    gamma_ty = np.ndarray[(C,),         np.dtype[np.float32]]
    beta_ty  = np.ndarray[(C,),         np.dtype[np.float32]]

    row_in_ty  = np.ndarray[(row_size,), np.dtype[np.int8]]
    row_out_ty = np.ndarray[(row_size,), np.dtype[np.int8]]

    of_in    = ObjectFifo(row_in_ty,  depth=2, name="ln_in")
    of_out   = ObjectFifo(row_out_ty, depth=2, name="ln_out")
    of_gamma = ObjectFifo(gamma_ty,   depth=1, name="ln_gamma")
    of_beta  = ObjectFifo(beta_ty,    depth=1, name="ln_beta")

    # External C++ kernel -- one call processes one row (timestep).
    # arg_types signature: (row_in, gamma, beta, row_out, C_dim)
    layernorm_step = ExternalFunction(
        "layernorm_step",
        source_file=str(KERNEL_CC),
        arg_types=[row_in_ty, gamma_ty, beta_ty, row_out_ty, np.int32],
        include_dirs=[cxx_header_path()],
    )

    def core_body(of_in, of_gamma, of_beta, of_out, ln_fn):
        # Acquire gamma and beta once -- stationary parameters.
        gamma_buf = of_gamma.acquire(1)
        beta_buf = of_beta.acquire(1)
        for _ in range_(T):
            in_buf = of_in.acquire(1)
            out_buf = of_out.acquire(1)
            ln_fn(in_buf, gamma_buf, beta_buf, out_buf, C)
            of_in.release(1)
            of_out.release(1)
        of_gamma.release(1)
        of_beta.release(1)

    worker = Worker(
        core_body,
        fn_args=[
            of_in.cons(),
            of_gamma.cons(),
            of_beta.cons(),
            of_out.prod(),
            layernorm_step,
        ],
    )

    rt = Runtime()
    with rt.sequence(in_ty, gamma_ty, beta_ty, out_ty) as (
        in_arr, gamma_arr, beta_arr, out_arr,
    ):
        rt.start(worker)
        rt.fill(of_gamma.prod(), gamma_arr)
        rt.fill(of_beta.prod(), beta_arr)
        rt.fill(of_in.prod(), in_arr)
        rt.drain(of_out.cons(), out_arr, wait=True)

    prog = Program(NPU2(), rt)
    module = prog.resolve_program()
    return module, layernorm_step


# ---------------------------------------------------------------------------
# 2. Compilation (external C++ kernel + MLIR module via aiecc)
# ---------------------------------------------------------------------------

def compile_program(module, ln_kernel, work_dir: Path):
    """Compile both the C++ tile kernel and the MLIR module.

    Mirrors what ``@iron.jit`` does internally: compile the
    ``ExternalFunction`` to an .o in the work dir, then run aiecc on the
    MLIR module so its ``link_with`` reference resolves to that .o.
    """
    from aie.utils.compile.utils import (
        compile_external_kernel,
        compile_mlir_module,
    )

    xclbin_path = work_dir / "layernorm.xclbin"
    insts_path = work_dir / "layernorm_insts.bin"

    # Target arch is fixed by the chosen device (NPU2 / Krackan -> aie2p).
    compile_external_kernel(ln_kernel, str(work_dir), target_arch="aie2p")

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

def run_on_npu(xclbin_path: Path, insts_path: Path, T: int):
    """Load the compiled kernel and run smoke-tier scenarios.

    Returns a list of (label, passed, detail) tuples for reporting.
    """
    from aie.utils import tensor as npu_tensor
    from aie.utils.npukernel import NPUKernel

    # Identity parameters: gamma=1, beta=0 -> pure normalization
    gamma = np.ones(C, dtype=np.float32)
    beta = np.zeros(C, dtype=np.float32)

    kernel = NPUKernel(xclbin_path, insts_path, kernel_name="MLIR_AIE")

    results = []

    def _run(input_rows, gamma_arr, beta_arr):
        """Invoke the kernel on a (T, C) signed int8 input."""
        in_flat = np.ascontiguousarray(input_rows.reshape(-1))
        in_buf = npu_tensor(in_flat, dtype=np.int8)
        g_buf = npu_tensor(gamma_arr.copy(), dtype=np.float32)
        b_buf = npu_tensor(beta_arr.copy(), dtype=np.float32)
        out_buf = npu_tensor(np.zeros(T * C, dtype=np.int8), dtype=np.int8)
        kernel(in_buf, g_buf, b_buf, out_buf)
        return np.array(out_buf, dtype=np.int8).reshape(T, C)

    # --- 1. Constant input -> zero output with identity params ----------------
    # LayerNorm of a constant row: all values equal -> mean=val, var=0,
    # normalized = 0 for all channels.  With gamma=1, beta=0, output = 0.
    cval = np.int8(42)
    cin = np.full((T, C), cval, dtype=np.int8)
    cout = _run(cin, gamma, beta)
    const_pass = bool(np.all(cout == 0))
    results.append((
        "constant input -> zero output (identity gamma/beta)",
        const_pass,
        f"min={int(cout.min())} max={int(cout.max())}",
    ))

    # --- 2. Output shape and dtype --------------------------------------------
    shape_pass = (cout.shape == (T, C)) and (cout.dtype == np.int8)
    results.append((
        "output shape & dtype",
        shape_pass,
        f"shape={cout.shape} dtype={cout.dtype}",
    ))

    # --- 3. Non-trivial input matches NumPy reference -------------------------
    rng = np.random.default_rng(123)
    rand_input = rng.integers(-64, 64, size=(T, C), dtype=np.int8)
    rand_gamma = (rng.standard_normal(C) * 0.5).astype(np.float32)
    rand_beta = (rng.standard_normal(C) * 0.5).astype(np.float32)
    npu_out = _run(rand_input, rand_gamma, rand_beta)

    # Compute NumPy reference
    from reference.numpy_kernels.layernorm import layernorm_int8
    ref_out = layernorm_int8(rand_input, rand_gamma, rand_beta)

    ref_pass = bool(np.array_equal(npu_out, ref_out))
    diff_count = int(np.sum(npu_out != ref_out))
    results.append((
        "random input -> matches NumPy reference",
        ref_pass,
        f"diff_count={diff_count} npu[0,:8]={npu_out[0, :8].tolist()} ref[0,:8]={ref_out[0, :8].tolist()}",
    ))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--T", type=int, default=32,
        help="number of timesteps/rows (default: 32, the smoke-tier size)",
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
    print(f"Stage 1: MLIR generation  (T={args.T}, C={C})")
    print("=" * 70)
    try:
        module, ln_kernel = build_program(args.T)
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
    work_dir = Path(tempfile.mkdtemp(prefix="layernorm_"))
    print(f"  work_dir: {work_dir}")
    (work_dir / "aie.mlir").write_text(mlir_str)

    try:
        xclbin_path, insts_path = compile_program(module, ln_kernel, work_dir)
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
        results = run_on_npu(xclbin_path, insts_path, args.T)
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
        print("layernorm smoke: PASS")
    else:
        print("layernorm smoke: FAIL (see details above)")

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
