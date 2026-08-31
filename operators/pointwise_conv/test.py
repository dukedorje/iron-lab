"""NPU vs NumPy for pointwise_conv."""

from __future__ import annotations

import numpy as np
import pytest

from .op import C_IN, C_OUT, GEOMETRY, NAME, TARGET
from .reference import _pointwise_conv_naive, pointwise_conv_int8


def test_op_metadata():
    assert NAME == "pointwise_conv"
    assert TARGET == "npu2"
    assert GEOMETRY == "smoke"
    assert (C_IN, C_OUT) == (64, 64)


def test_cpu_reference_matches_naive():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, size=(16, 8), dtype=np.uint8)
    w = rng.integers(0, 256, size=(8, 4), dtype=np.uint8)
    out = pointwise_conv_int8(x, w, input_zero_point=128, weight_zero_point=127)
    ref = _pointwise_conv_naive(x, w, input_zero_point=128, weight_zero_point=127)
    assert np.array_equal(out, ref)

    x2 = rng.integers(-128, 128, size=(16, 8)).astype(np.int8)
    w2 = rng.integers(-128, 128, size=(8, 4)).astype(np.int8)
    assert np.array_equal(pointwise_conv_int8(x2, w2), _pointwise_conv_naive(x2, w2))


@pytest.mark.npu_required
def test_npu_vs_reference(tmp_path):
    from .design import build_program, compile_program, run_on_npu

    T = 8
    module, kernel = build_program(T, C_IN, C_OUT)
    xclbin, insts = compile_program(module, kernel, tmp_path)
    results = run_on_npu(xclbin, insts, T, C_IN, C_OUT)
    failed = [f"{label}: {detail}" for label, passed, detail in results if not passed]
    assert not failed, "; ".join(failed)
