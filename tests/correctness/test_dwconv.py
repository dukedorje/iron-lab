"""Correctness tests for the depthwise conv 1D NPU kernel (Story 2.3).

Runs both the NumPy CPU reference and the compiled NPU kernel on identical
inputs and asserts bit-exact agreement (or max |diff| <= 1 as a fallback).

Key design decisions:
- Module-scope compile: kernel build+compile (~5-10 s each) happens once per
  T value, not per test function.  This requires ``autouse`` session fixtures
  and a module-level cache dict.
- Input zero_point: hardcoded to 128 (mid-range uint8), representing a
  typical DynamicQuantizeLinear output in the parakeet encoder.  The kernel
  pre-subtracts it on the host before filling the input windows.
- Weight zero_point: pre-subtracted in load_weights_signed(), giving int16
  signed weights.  The CPU reference gets weight_zero_point=0 because the
  weights it receives are already zero-point-subtracted.
- Pass criteria: bit-exact (|diff| == 0 everywhere), OR max |diff| <= 1.
  The NPU kernel uses symmetric_inf rounding + saturation; the NumPy
  reference uses saturating clip at int8 boundaries with no shift
  (shift=0, bias=0 in this story).

Run with::

    just test tests/correctness/
    just test tests/correctness/ -- -s   # show per-channel stats
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

# Make the kernels package importable regardless of cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

# Reference CPU implementation (Story 2.1).
from reference.numpy_kernels.dwconv_1d import dwconv_1d_int8  # noqa: E402

# NPU kernel driver (Story 2.2 + 2.3).
from kernels.conv.dwconv_1d import (  # noqa: E402
    C,
    K,
    build_program,
    compile_program,
    expand_windows,
    load_weights_signed,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Input zero point: hardcoded representative value (mid-range uint8).
# DynamicQuantizeLinear typically produces a zero_point near 128 for inputs
# centered around zero after layer norm.  We use 128 here for reproducibility.
INPUT_ZP = 128

# Parametrized T values: T=32 (fast smoke), T=375 (full Parakeet frame).
T_VALUES = [32, 375]

# Fixed RNG seed for reproducibility.
RNG_SEED = 42

# Pass threshold: max absolute difference.
MAX_ABS_DIFF = 1

# ---------------------------------------------------------------------------
# Module-level compile cache: T -> (xclbin_path, insts_path, tmp_dir)
# Compile happens once per T value for the entire test session.
# ---------------------------------------------------------------------------

_compile_cache: Dict[int, Tuple[Path, Path, object]] = {}


def _get_compiled(T_out: int) -> Tuple[Path, Path]:
    """Build and compile the kernel for the given T_out, caching the result."""
    if T_out not in _compile_cache:
        tmp = tempfile.mkdtemp(prefix=f"dwconv_test_T{T_out}_")
        tmp_dir = Path(tmp)
        module, dwconv_kernel = build_program(T_out)
        xclbin, insts = compile_program(module, dwconv_kernel, tmp_dir)
        _compile_cache[T_out] = (xclbin, insts, tmp_dir)
    xclbin, insts, _ = _compile_cache[T_out]
    return xclbin, insts


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _run_npu(xclbin_path: Path, insts_path: Path, T_out: int,
             input_uint8: np.ndarray) -> np.ndarray:
    """Run the NPU kernel on a (T_in, C) uint8 input.

    Pre-subtracts INPUT_ZP on the host (signed int8 activations into kernel),
    pads K-1 leading zero rows, expands into windows, runs the kernel, and
    returns (T_out, C) int8 output.
    """
    from aie.utils import tensor as npu_tensor
    from aie.utils.npukernel import NPUKernel

    T_in = T_out + K - 1

    # Subtract input zero point, saturate to int8.
    act_signed = np.clip(
        input_uint8.astype(np.int32) - INPUT_ZP, -128, 127
    ).astype(np.int8)

    # Causal padding: K-1 zero rows at the top.
    padded = np.zeros((T_in, C), dtype=np.int8)
    padded[K - 1:] = act_signed

    w_kc, _ = load_weights_signed()   # (K, C) int16
    w_flat = np.ascontiguousarray(w_kc).reshape(-1)

    windows = expand_windows(padded, T_out)

    kernel = NPUKernel(xclbin_path, insts_path, kernel_name="MLIR_AIE")
    in_buf  = npu_tensor(windows, dtype=np.int8)
    w_buf   = npu_tensor(w_flat, dtype=np.int16)
    out_buf = npu_tensor(np.zeros(T_out * C, dtype=np.int8), dtype=np.int8)
    kernel(in_buf, w_buf, out_buf)

    return np.array(out_buf, dtype=np.int8).reshape(T_out, C)


def _run_cpu(T_out: int, input_uint8: np.ndarray) -> np.ndarray:
    """Run the NumPy CPU reference on a (T_out, C) uint8 input.

    Returns (T_out, C) int32 accumulated output (no requantization), then
    saturates to int8 with the same shift=0/bias=0 the NPU kernel uses.

    The CPU reference implements ONNX ConvInteger semantics:
        output[t, c] = sum_k (input[t+k, c] - input_zp) * (w[c, k] - w_zp)
    where w_zp=0 because load_weights_signed() already subtracted it.

    Weights are reshaped from (K, C) to (C, K) for the reference signature.
    """
    # Load weights as int16, convert to int32 for CPU reference.
    w_kc, _ = load_weights_signed()   # (K, C) int16
    w_ck = w_kc.T.astype(np.int32)    # (C, K) int32 -- reference expects (C, K)

    # The reference expects a (T_in, C) input that it windows internally.
    # We pass the full uint8 input; it subtracts input_zero_point internally.
    # No pre-padding here -- dwconv_1d_int8 does "valid" convolution (no padding).
    # T_in = T_out + K - 1 so T_out = T_in - K + 1.
    T_in = T_out + K - 1
    input_for_ref = np.zeros((T_in, C), dtype=np.uint8)
    # Fill from index 0 (valid, no-padding start); causal zeros are uint8=INPUT_ZP
    # so that (input - INPUT_ZP) = 0.
    input_for_ref[:] = INPUT_ZP        # default: zero activations after zp sub
    input_for_ref[K - 1:] = input_uint8   # actual data at causal-padded positions

    acc_i32 = dwconv_1d_int8(
        input_for_ref,
        w_ck,
        input_zero_point=INPUT_ZP,
        weight_zero_point=0,   # weights already zp-subtracted
    )  # (T_out, C) int32

    # Apply same saturation as NPU kernel (shift=0, bias=0).
    return np.clip(acc_i32, -128, 127).astype(np.int8)


def _print_per_channel_stats(npu: np.ndarray, cpu: np.ndarray,
                              label: str) -> None:
    """Print per-channel max and mean absolute error (use pytest -s to see)."""
    diff = np.abs(npu.astype(np.int32) - cpu.astype(np.int32))
    per_ch_max  = diff.max(axis=0)   # (C,)
    per_ch_mean = diff.mean(axis=0)  # (C,)
    n_nonzero_ch = int(np.sum(per_ch_max > 0))
    print(
        f"\n[{label}] per-channel error stats:"
        f"\n  global max |diff| = {int(diff.max())}"
        f"\n  global mean |diff| = {diff.mean():.4f}"
        f"\n  channels with any diff: {n_nonzero_ch}/{C}"
        f"\n  per-ch max  (first 16): {per_ch_max[:16].tolist()}"
        f"\n  per-ch mean (first 16): {[f'{v:.3f}' for v in per_ch_mean[:16]]}"
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", params=T_VALUES, ids=[f"T{t}" for t in T_VALUES])
def compiled_kernel(request):
    """Module-scope fixture: build + compile kernel once per T value."""
    T_out = request.param
    xclbin, insts = _get_compiled(T_out)
    return T_out, xclbin, insts


# ---------------------------------------------------------------------------
# Main parametrized test: random input distributions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("distribution,desc", [
    ("random_uniform", "uniform random INT8 activations"),
    ("zero_input",     "all-zero activations (-> zero output)"),
    ("ones_input",     "all-ones uint8 (= INPUT_ZP+1 -> signed +1)"),
    ("ramp_input",     "ramp 0..127 tiled across C"),
], ids=["random", "zero", "ones", "ramp"])
@pytest.mark.npu_required
def test_dwconv_correctness(compiled_kernel, distribution, desc, capsys):
    """NPU output must match CPU reference: bit-exact OR max |diff| <= 1."""
    T_out, xclbin, insts = compiled_kernel
    T_in = T_out + K - 1
    rng = np.random.default_rng(RNG_SEED)

    if distribution == "random_uniform":
        # Uniform uint8 [0, 255]; subtracting INPUT_ZP=128 gives signed [-128, 127].
        input_u8 = rng.integers(0, 256, size=(T_out, C), dtype=np.uint8)
    elif distribution == "zero_input":
        # All INPUT_ZP -> signed activations = 0 -> output should be 0.
        input_u8 = np.full((T_out, C), INPUT_ZP, dtype=np.uint8)
    elif distribution == "ones_input":
        # INPUT_ZP + 1 -> signed +1 everywhere.
        input_u8 = np.full((T_out, C), INPUT_ZP + 1, dtype=np.uint8)
    elif distribution == "ramp_input":
        # Ramp 0..127 tiled over time and channels; signed = ramp - 128.
        ramp = np.arange(128, dtype=np.uint8)
        input_u8 = np.tile(ramp, (T_out, C // 128 + 1))[:T_out, :C]
    else:
        raise ValueError(f"unknown distribution: {distribution}")

    npu_out = _run_npu(xclbin, insts, T_out, input_u8)
    cpu_out = _run_cpu(T_out, input_u8)

    assert npu_out.shape == cpu_out.shape == (T_out, C)
    assert npu_out.dtype == cpu_out.dtype == np.int8

    with capsys.disabled():
        _print_per_channel_stats(npu_out, cpu_out,
                                 label=f"T={T_out} {distribution}")

    diff = np.abs(npu_out.astype(np.int32) - cpu_out.astype(np.int32))
    max_diff = int(diff.max())

    assert max_diff <= MAX_ABS_DIFF, (
        f"T={T_out} {desc}: max |diff|={max_diff} > {MAX_ABS_DIFF}. "
        f"Channels with diff>0: {int(np.sum(diff.max(axis=0) > 0))}/{C}"
    )
