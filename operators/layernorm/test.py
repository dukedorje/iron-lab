"""NPU vs NumPy for layernorm."""

from __future__ import annotations

import numpy as np
import pytest

from .op import C, GEOMETRY, NAME, TARGET
from .reference import _layernorm_naive, layernorm_int8


def test_op_metadata():
    assert NAME == "layernorm"
    assert TARGET == "npu2"
    assert GEOMETRY == "parakeet"
    assert C == 1024


def test_cpu_reference_matches_naive():
    rng = np.random.default_rng(42)
    T, c = 4, 16
    x = rng.integers(-64, 64, size=(T, c), dtype=np.int8)
    gamma = (rng.standard_normal(c) * 0.5).astype(np.float32)
    beta = (rng.standard_normal(c) * 0.5).astype(np.float32)
    out = layernorm_int8(x, gamma, beta)
    ref = _layernorm_naive(x, gamma, beta)
    assert np.array_equal(out, ref)


@pytest.mark.npu_required
def test_npu_vs_reference(tmp_path):
    from .design import build_program, compile_program, run_on_npu

    T = 8
    module, kernel = build_program(T)
    xclbin, insts = compile_program(module, kernel, tmp_path)
    results = run_on_npu(xclbin, insts, T)
    failed = [f"{label}: {detail}" for label, passed, detail in results if not passed]
    assert not failed, "; ".join(failed)
