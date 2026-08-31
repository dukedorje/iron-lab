"""NPU vs NumPy for softmax."""

from __future__ import annotations

import numpy as np
import pytest

from .op import D, GEOMETRY, NAME, TARGET
from .reference import _softmax_naive, softmax_int8


def test_op_metadata():
    assert NAME == "softmax"
    assert TARGET == "npu2"
    assert GEOMETRY == "smoke"
    assert D == 64


def test_cpu_reference_matches_naive():
    rng = np.random.default_rng(42)
    x = rng.integers(-128, 128, size=(8, 16), dtype=np.int8)
    out = softmax_int8(x, input_zero_point=0, output_scale=1.0 / 256.0)
    ref = _softmax_naive(x, input_zero_point=0, output_scale=1.0 / 256.0)
    assert np.array_equal(out, ref)


@pytest.mark.npu_required
def test_npu_vs_reference(tmp_path):
    from .design import build_program, compile_program, run_on_npu

    T = 8
    module, kernel = build_program(T, D)
    xclbin, insts = compile_program(module, kernel, tmp_path)
    results = run_on_npu(xclbin, insts, T, D)
    failed = [f"{label}: {detail}" for label, passed, detail in results if not passed]
    assert not failed, "; ".join(failed)
