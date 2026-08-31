"""NPU vs NumPy for dwconv_1d. Full NPU suite: tests/correctness/test_dwconv.py"""

from __future__ import annotations

import numpy as np
import pytest

from .op import C, GEOMETRY, K, NAME, TARGET
from .reference import _dwconv_1d_naive, dwconv_1d_int8


def test_op_metadata():
    assert NAME == "dwconv_1d"
    assert TARGET == "npu2"
    assert GEOMETRY == "parakeet"
    assert (C, K) == (1024, 9)


def test_cpu_reference_matches_naive():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, size=(32, 8), dtype=np.uint8)
    w = rng.integers(0, 256, size=(8, 3), dtype=np.uint8)
    out = dwconv_1d_int8(x, w, input_zero_point=128, weight_zero_point=127)
    ref = _dwconv_1d_naive(x, w, input_zero_point=128, weight_zero_point=127)
    assert np.array_equal(out, ref)


@pytest.mark.npu_required
def test_npu_vs_reference_delegated():
    """Bit-exact NPU vs CPU lives in tests/correctness/test_dwconv.py (T=32 and T=375)."""
    pytest.skip("covered by tests/correctness/test_dwconv.py")
