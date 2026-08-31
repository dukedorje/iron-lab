"""
NumPy reference implementations of SiLU and GeLU in INT8 arithmetic.

These serve as ground truth for NPU kernel correctness testing.  The
implementations are intentionally written for clarity (not performance),
using explicit loops to mirror the tile kernel's scalar path.

SiLU (Sigmoid-Linear Unit)
    SiLU(x) = x * sigmoid(x),  where sigmoid(x) = 1 / (1 + exp(-x))

GeLU (Gaussian Error Linear Unit)
    GeLU(x) = x * 0.5 * (1 + erf(x / sqrt(2)))
    Approximation used in production:
    GeLU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

Both follow the same requantization pattern:
    1. Dequantize  int8 -> float:   x_f = (x_int8 - zero_point)
    2. Apply activation function:   y_f = act(x_f)
    3. Requantize float -> int8:    y_int8 = clip(round(y_f / out_scale), -128, 127)
"""

import numpy as np
from math import erf, sqrt, exp, tanh


# ---------------------------------------------------------------------------
# SiLU
# ---------------------------------------------------------------------------

def silu_int8(
    input: np.ndarray,
    input_zero_point: int = 0,
    output_scale: float = 1.0,
) -> np.ndarray:
    """
    SiLU (Swish) activation in INT8 arithmetic.

    Args:
        input: (T, C) int8 or uint8 — input activations
        input_zero_point: zero point subtracted before applying the activation
        output_scale: scale factor dividing the float result before requantization

    Returns:
        output: (T, C) int8 — requantized result
    """
    if input.ndim != 2:
        raise ValueError(f"input must be (T, C), got shape {input.shape}")

    x_f = input.astype(np.float32) - input_zero_point
    sigmoid_x = 1.0 / (1.0 + np.exp(-x_f))
    y_f = x_f * sigmoid_x
    y_int8 = np.clip(np.round(y_f / output_scale), -128, 127).astype(np.int8)
    return y_int8


def _silu_naive(
    input: np.ndarray,
    input_zero_point: int = 0,
    output_scale: float = 1.0,
) -> np.ndarray:
    """
    Element-wise loop reference used to verify silu_int8.
    Explicit loops over T and C for maximum clarity.
    """
    T, C = input.shape
    output = np.empty((T, C), dtype=np.int8)
    for t in range(T):
        for c in range(C):
            x_f = float(int(input[t, c]) - input_zero_point)
            y_f = x_f / (1.0 + exp(-x_f))
            output[t, c] = max(-128, min(127, round(y_f / output_scale)))
    return output


# ---------------------------------------------------------------------------
# GeLU
# ---------------------------------------------------------------------------

def gelu_int8(
    input: np.ndarray,
    input_zero_point: int = 0,
    output_scale: float = 1.0,
) -> np.ndarray:
    """
    GeLU activation in INT8 arithmetic.

    Uses the exact erf formulation:
        GeLU(x) = x * 0.5 * (1 + erf(x / sqrt(2)))

    Args:
        input: (T, C) int8 or uint8 — input activations
        input_zero_point: zero point subtracted before applying the activation
        output_scale: scale factor dividing the float result before requantization

    Returns:
        output: (T, C) int8 — requantized result
    """
    if input.ndim != 2:
        raise ValueError(f"input must be (T, C), got shape {input.shape}")

    x_f = input.astype(np.float32) - input_zero_point
    y_f = x_f * 0.5 * (1.0 + np.vectorize(lambda v: erf(float(v) / sqrt(2)))(x_f))
    y_int8 = np.clip(np.round(y_f / output_scale), -128, 127).astype(np.int8)
    return y_int8


def _gelu_naive(
    input: np.ndarray,
    input_zero_point: int = 0,
    output_scale: float = 1.0,
) -> np.ndarray:
    """
    Element-wise loop reference used to verify gelu_int8.
    Explicit loops over T and C for maximum clarity.
    """
    SQRT2 = sqrt(2.0)
    T, C = input.shape
    output = np.empty((T, C), dtype=np.int8)
    for t in range(T):
        for c in range(C):
            x_f = float(int(input[t, c]) - input_zero_point)
            y_f = x_f * 0.5 * (1.0 + erf(x_f / SQRT2))
            output[t, c] = max(-128, min(127, round(y_f / output_scale)))
    return output


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== activations self-test ===\n")

    rng = np.random.default_rng(42)

    T, C = 16, 8

    # --- SiLU ---
    print("-- SiLU --")
    x = rng.integers(-64, 64, size=(T, C)).astype(np.int8)
    print(f"Input shape: {x.shape}  dtype={x.dtype}")

    out_silu = silu_int8(x, input_zero_point=0, output_scale=1.0)
    ref_silu = _silu_naive(x, input_zero_point=0, output_scale=1.0)
    assert out_silu.shape == (T, C), f"SiLU shape mismatch: {out_silu.shape}"
    assert out_silu.dtype == np.int8, f"SiLU dtype mismatch: {out_silu.dtype}"
    assert np.array_equal(out_silu, ref_silu), (
        f"SiLU vectorized vs naive mismatch!\n"
        f"  out={out_silu[0]}\n  ref={ref_silu[0]}"
    )
    print(f"Output sample (first row): {out_silu[0].tolist()}")
    print("Verification against naive loop: PASSED")

    # --- SiLU with zero_point and scale ---
    print("\n-- SiLU with zp=10, scale=0.5 --")
    x2 = rng.integers(0, 128, size=(T, C)).astype(np.int8)
    out2 = silu_int8(x2, input_zero_point=10, output_scale=0.5)
    ref2 = _silu_naive(x2, input_zero_point=10, output_scale=0.5)
    assert np.array_equal(out2, ref2), "SiLU zp/scale test failed!"
    print("Verification with zp=10, scale=0.5: PASSED")

    # --- GeLU ---
    print("\n-- GeLU --")
    x3 = rng.integers(-64, 64, size=(T, C)).astype(np.int8)
    print(f"Input shape: {x3.shape}  dtype={x3.dtype}")

    out_gelu = gelu_int8(x3, input_zero_point=0, output_scale=1.0)
    ref_gelu = _gelu_naive(x3, input_zero_point=0, output_scale=1.0)
    assert out_gelu.shape == (T, C), f"GeLU shape mismatch: {out_gelu.shape}"
    assert out_gelu.dtype == np.int8, f"GeLU dtype mismatch: {out_gelu.dtype}"
    assert np.array_equal(out_gelu, ref_gelu), (
        f"GeLU vectorized vs naive mismatch!\n"
        f"  out={out_gelu[0]}\n  ref={ref_gelu[0]}"
    )
    print(f"Output sample (first row): {out_gelu[0].tolist()}")
    print("Verification against naive loop: PASSED")

    # --- GeLU with zero_point and scale ---
    print("\n-- GeLU with zp=5, scale=0.25 --")
    x4 = rng.integers(-32, 96, size=(T, C)).astype(np.int8)
    out4 = gelu_int8(x4, input_zero_point=5, output_scale=0.25)
    ref4 = _gelu_naive(x4, input_zero_point=5, output_scale=0.25)
    assert np.array_equal(out4, ref4), "GeLU zp/scale test failed!"
    print("Verification with zp=5, scale=0.25: PASSED")

    print("\nAll tests passed.")
