"""Depthwise conv 1D IRON kernel for the parakeet conformer's first conv layer.

Single-tile, weight-stationary, INT8.  Drives the C++ tile kernel in
``dwconv_1d_kernel.cc``.

Sprint-001 Story 2.2 -- smoke tier.  Correctness against ONNX runtime is
the job of Story 2.3; this script proves the build-and-run path with a
plausibility check (zero input -> zero output, constant input -> matches a
NumPy sanity computation).

Tiling layout
=============

Tile DM on a single AIE2P compute tile is 64 KB.  Streaming the full
(T_in, C) activation buffer with depth=2 blows the budget for any
reasonable T (40 rows = 40960 bytes; doubled = 80 KB).  We instead stream
**one input window per output timestep**:

* Input ObjectFifo  -- tile = (K, C) int8 = 9216 bytes (depth=2)
* Output ObjectFifo -- tile = (1, C) int8 = 1024 bytes (depth=2)
* Weights ObjectFifo -- tile = (K, C) int8 = 9216 bytes (depth=1, stationary)

The host pads the input with K-1 leading zero rows (causal padding) and
then expands it into T_out overlapping windows -- each window is
``K`` consecutive timesteps of the padded input -- before shipping.  This
triples DMA but keeps the tile design trivial and the SRAM footprint
under 30 KB.

Run with::

    just run kernels/conv/dwconv_1d.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

# Repo root, used to locate the weight fixture without depending on cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_CC = Path(__file__).with_name("dwconv_1d_kernel.cc")
WEIGHTS_NPZ = REPO_ROOT / "reference" / "fixtures" / "dwconv_weights.npz"

# Problem geometry -- fixed for this layer of the parakeet encoder.
C = 1024  # channels
K = 9     # kernel_size
VEC = 64  # int8 lanes per vector for AIE2P element-wise ops


# ---------------------------------------------------------------------------
# Weight loading + zero-point pre-subtraction
# ---------------------------------------------------------------------------

def load_weights_signed():
    """Load the ONNX-extracted weights and return ((K, C) int8, zero_point).

    The ONNX initializer is uint8 with a scalar zero_point.  The depthwise
    conv kernel works in signed int8 with the weight zero-point pre-subtracted
    on the host, so we cast to int32, subtract zp, and clip to [-128, 127].

    Layout massage:
        original   (C, 1, K)  -- depthwise has 1 input channel per group
        reshape    (C, K)
        transpose  (K, C)     -- so the kernel's per-k linear walk over
                                  weights matches its linear walk over
                                  activation rows
    """
    data = np.load(WEIGHTS_NPZ)
    w_u8 = data["weights"]
    zp = int(data["zero_point"])

    if w_u8.shape != (C, 1, K):
        raise ValueError(f"unexpected weight shape: {w_u8.shape}")

    w_i32 = w_u8.astype(np.int32) - zp
    # The parakeet weights are mostly tightly clustered around 0 once zp is
    # subtracted (mean ~0, |w|<60 for 99.99%) but a single outlier (-197)
    # falls below int8.  Clipping it to int8 range is a known deviation from
    # ONNX semantics, acceptable for the smoke tier (Story 2.2); Story 2.3
    # will need INT16 weights or a different requantization to be bit-exact.
    n_outside = int(np.sum((w_i32 < -128) | (w_i32 > 127)))
    if n_outside > 0:
        print(
            f"  [warn] weights: clipping {n_outside}/{w_i32.size} entries to int8 "
            f"(orig min={int(w_i32.min())} max={int(w_i32.max())}); deferred to Story 2.3"
        )
    w_clipped = np.clip(w_i32, -128, 127)
    w_kc = w_clipped.reshape(C, K).transpose(1, 0).astype(np.int8)
    w_kc = np.ascontiguousarray(w_kc)
    assert w_kc.shape == (K, C)
    return w_kc, zp


# ---------------------------------------------------------------------------
# 1. MLIR generation
# ---------------------------------------------------------------------------

def build_program(T_out: int):
    """Build the IRON program for ``T_out`` output timesteps.

    See module docstring for the tiling layout (per-output-step windows).

    Buffers visible to the host (flat int8 in DRAM):
        in_arr  size = T_out * K * C   -- T_out windows of K rows each
        w_arr   size =          K * C  -- stationary weights
        out_arr size = T_out *     C   -- one row per output timestep
    """
    from aie.iron import ExternalFunction, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import NPU2
    from aie.utils.config import cxx_header_path

    in_total = T_out * K * C
    out_total = T_out * C
    w_total = K * C
    win_size = K * C   # one input window
    row_size = C       # one output row

    in_ty = np.ndarray[(in_total,), np.dtype[np.int8]]
    out_ty = np.ndarray[(out_total,), np.dtype[np.int8]]
    w_ty = np.ndarray[(w_total,), np.dtype[np.int8]]

    win_ty = np.ndarray[(win_size,), np.dtype[np.int8]]
    row_ty = np.ndarray[(row_size,), np.dtype[np.int8]]

    of_in = ObjectFifo(win_ty, depth=2, name="dwconv_in")
    of_out = ObjectFifo(row_ty, depth=2, name="dwconv_out")
    of_w = ObjectFifo(w_ty, depth=1, name="dwconv_w")

    # External C++ kernel -- one call processes one output timestep.
    # arg_types signature: (window_in, weights, row_out, shift, bias)
    dwconv_step = ExternalFunction(
        "dwconv_1d_step",
        source_file=str(KERNEL_CC),
        arg_types=[win_ty, w_ty, row_ty, np.int32, np.int32],
        include_dirs=[cxx_header_path()],
    )

    def core_body(of_in, of_w, of_out, dwconv_fn):
        # Acquire weights once -- weight-stationary.
        w_buf = of_w.acquire(1)
        for _ in range_(T_out):
            in_buf = of_in.acquire(1)
            out_buf = of_out.acquire(1)
            # shift=0, bias=0 -> raw int32 -> saturate to int8.
            # Story 2.3 will tune these once we wire requantization.
            dwconv_fn(in_buf, w_buf, out_buf, 0, 0)
            of_in.release(1)
            of_out.release(1)
        of_w.release(1)

    worker = Worker(
        core_body,
        fn_args=[of_in.cons(), of_w.cons(), of_out.prod(), dwconv_step],
    )

    rt = Runtime()
    with rt.sequence(in_ty, w_ty, out_ty) as (in_arr, w_arr, out_arr):
        rt.start(worker)
        rt.fill(of_w.prod(), w_arr)
        rt.fill(of_in.prod(), in_arr)
        rt.drain(of_out.cons(), out_arr, wait=True)

    prog = Program(NPU2(), rt)
    module = prog.resolve_program()
    return module, dwconv_step


# ---------------------------------------------------------------------------
# 2. Compilation (external C++ kernel + MLIR module via aiecc)
# ---------------------------------------------------------------------------

def compile_program(module, dwconv_kernel, work_dir: Path):
    """Compile both the C++ tile kernel and the MLIR module.

    Mirrors what ``@iron.jit`` does internally: compile the
    ``ExternalFunction`` to an .o in the work dir, then run aiecc on the
    MLIR module so its ``link_with`` reference resolves to that .o.
    """
    from aie.utils.compile.utils import (
        compile_external_kernel,
        compile_mlir_module,
    )

    xclbin_path = work_dir / "dwconv_1d.xclbin"
    insts_path = work_dir / "dwconv_1d_insts.bin"

    # Target arch is fixed by the chosen device (NPU2 / Krackan -> aie2p).
    compile_external_kernel(dwconv_kernel, str(work_dir), target_arch="aie2p")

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

def expand_windows(input_padded, T_out):
    """Turn a padded (T_in, C) int8 input into (T_out * K * C,) of windows.

    For each output timestep t in [0, T_out), the window is the K rows
    ``input_padded[t : t+K, :]``.  Returned as a flat C-contiguous int8
    buffer ready for ``rt.fill``.
    """
    assert input_padded.dtype == np.int8
    assert input_padded.shape[1] == C
    assert input_padded.shape[0] == T_out + K - 1
    windows = np.empty((T_out, K, C), dtype=np.int8)
    for t in range(T_out):
        windows[t] = input_padded[t:t + K]
    return np.ascontiguousarray(windows.reshape(-1))


def run_on_npu(xclbin_path: Path, insts_path: Path, T_out: int):
    """Load the compiled kernel and run smoke-tier scenarios.

    Returns a list of (label, passed, detail) tuples for reporting.
    """
    from aie.utils import tensor as npu_tensor
    from aie.utils.npukernel import NPUKernel

    T_in = T_out + K - 1
    w_kc, _w_zp = load_weights_signed()
    w_flat = np.ascontiguousarray(w_kc).reshape(-1)

    kernel = NPUKernel(xclbin_path, insts_path, kernel_name="MLIR_AIE")

    results = []

    def _run(input_padded):
        """Invoke the kernel on a (T_in, C) signed int8 input."""
        windows = expand_windows(input_padded, T_out)
        in_buf = npu_tensor(windows, dtype=np.int8)
        w_buf = npu_tensor(w_flat, dtype=np.int8)
        out_buf = npu_tensor(np.zeros(T_out * C, dtype=np.int8), dtype=np.int8)
        kernel(in_buf, w_buf, out_buf)
        return np.array(out_buf, dtype=np.int8).reshape(T_out, C)

    # --- 1. Zero input -> zero output ---------------------------------------
    zin = np.zeros((T_in, C), dtype=np.int8)
    zout = _run(zin)
    zero_pass = bool(np.all(zout == 0))
    results.append((
        "zero input -> zero output",
        zero_pass,
        f"min={int(zout.min())} max={int(zout.max())}",
    ))

    # --- 2. Constant input -> matches NumPy ---------------------------------
    cval = np.int8(1)
    cin = np.full((T_in, C), cval, dtype=np.int8)
    cout = _run(cin)

    in_i32 = cin.astype(np.int32)
    w_i32 = w_kc.astype(np.int32)
    acc = np.zeros((T_out, C), dtype=np.int32)
    for k in range(K):
        acc += in_i32[k:k + T_out] * w_i32[k]
    ref = np.clip(acc, -128, 127).astype(np.int8)

    const_pass = bool(np.array_equal(cout, ref))
    diff_count = int(np.sum(cout != ref))
    results.append((
        "constant input -> matches NumPy reference",
        const_pass,
        f"diff_count={diff_count} cout[0,:8]={cout[0, :8].tolist()} ref[0,:8]={ref[0, :8].tolist()}",
    ))

    # --- 3. Output shape and dtype -----------------------------------------
    shape_pass = (cout.shape == (T_out, C)) and (cout.dtype == np.int8)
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
        help="output timesteps (default: 32, the smoke-tier size)",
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
    print(f"Stage 1: MLIR generation  (T_out={args.T}, C={C}, K={K})")
    print("=" * 70)
    try:
        module, dwconv_kernel = build_program(args.T)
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
    work_dir = Path(tempfile.mkdtemp(prefix="dwconv_1d_"))
    print(f"  work_dir: {work_dir}")
    (work_dir / "aie.mlir").write_text(mlir_str)

    try:
        xclbin_path, insts_path = compile_program(module, dwconv_kernel, work_dir)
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
        print("dwconv_1d smoke: PASS")
    else:
        print("dwconv_1d smoke: FAIL (see details above)")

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
