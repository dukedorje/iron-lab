"""NPU vs NumPy for gemm."""

from __future__ import annotations

import numpy as np
import pytest

from .op import GEOMETRY, K, M, N, NAME, TARGET
from .reference import _gemm_naive, gemm_int8


def test_op_metadata():
    assert NAME == "gemm"
    assert TARGET == "npu2"
    assert GEOMETRY == "smoke"
    assert (M, N, K) == (64, 64, 64)


def test_cpu_reference_matches_naive():
    rng = np.random.default_rng(42)
    A = rng.integers(0, 256, size=(8, 16), dtype=np.uint8)
    B = rng.integers(0, 256, size=(16, 8), dtype=np.uint8)
    out = gemm_int8(A, B, a_zero_point=128, b_zero_point=127)
    ref = _gemm_naive(A, B, a_zero_point=128, b_zero_point=127)
    assert np.array_equal(out, ref)

    A2 = rng.integers(-128, 128, size=(8, 16)).astype(np.int8)
    B2 = rng.integers(-128, 128, size=(16, 8)).astype(np.int8)
    assert np.array_equal(gemm_int8(A2, B2), _gemm_naive(A2, B2))


@pytest.mark.npu_required
def test_npu_vs_reference(tmp_path):
    from .design import build_program, compile_program, run_on_npu

    module, kernel = build_program(M, N, K)
    xclbin, insts = compile_program(module, kernel, tmp_path)
    results = run_on_npu(xclbin, insts, M, N, K)
    failed = [f"{label}: {detail}" for label, passed, detail in results if not passed]
    assert not failed, "; ".join(failed)
