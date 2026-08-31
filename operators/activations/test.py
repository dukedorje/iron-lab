"""NPU vs NumPy for SiLU / GeLU."""

from __future__ import annotations

import numpy as np
import pytest

from .op import C, GEOMETRY, NAME, TARGET
from .reference import _gelu_naive, _silu_naive, gelu_int8, silu_int8


def test_op_metadata():
    assert NAME == "activations"
    assert TARGET == "npu2"
    assert GEOMETRY == "parakeet"
    assert C == 1024


def test_cpu_silu_matches_naive():
    rng = np.random.default_rng(42)
    x = rng.integers(-64, 64, size=(16, 8)).astype(np.int8)
    assert np.array_equal(silu_int8(x), _silu_naive(x))
    x2 = rng.integers(0, 128, size=(16, 8)).astype(np.int8)
    assert np.array_equal(
        silu_int8(x2, input_zero_point=10, output_scale=0.5),
        _silu_naive(x2, input_zero_point=10, output_scale=0.5),
    )


def test_cpu_gelu_matches_naive():
    rng = np.random.default_rng(42)
    x = rng.integers(-64, 64, size=(16, 8)).astype(np.int8)
    assert np.array_equal(gelu_int8(x), _gelu_naive(x))


@pytest.mark.npu_required
@pytest.mark.parametrize("activation", ["silu", "gelu"])
def test_npu_vs_reference(tmp_path, activation):
    from .design import build_gelu_program, build_silu_program, compile_program, run_on_npu

    T = 8
    build = build_silu_program if activation == "silu" else build_gelu_program
    module, kernel = build(T)
    xclbin, insts = compile_program(module, kernel, tmp_path, stem=activation)
    results = run_on_npu(xclbin, insts, T, activation)
    failed = [f"{label}: {detail}" for label, passed, detail in results if not passed]
    assert not failed, "; ".join(failed)
