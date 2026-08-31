"""
NumPy reference implementation of softmax with INT8 quantization.

This serves as ground truth for NPU kernel correctness testing. The implementation
is intentionally written for clarity (not performance), using explicit loops to
mirror the mathematical definition of numerically stable softmax.
"""

import numpy as np


def softmax_float(input_float: np.ndarray) -> np.ndarray:
    """
    Numerically stable softmax over the last axis (pure float).

    Args:
        input_float: (..., D) float array — e.g. attention scores

    Returns:
        output: (..., D) float64 — softmax probabilities, same shape as input
    """
    if input_float.ndim < 1:
        raise ValueError(f"input must be at least 1-D, got shape {input_float.shape}")

    x = input_float.astype(np.float64)
    # Subtract max per row for numerical stability
    row_max = x.max(axis=-1, keepdims=True)
    e = np.exp(x - row_max)
    return e / e.sum(axis=-1, keepdims=True)


def softmax_int8(
    input: np.ndarray,
    input_zero_point: int = 0,
    output_scale: float = 1.0 / 256.0,
) -> np.ndarray:
    """
    Softmax with INT8 input and INT8 output (requantized).

    Implements numerically stable softmax: for each row, subtract max,
    exponentiate, normalise, then requantize back to int8.

    Args:
        input: (T, D) int8 or uint8 — e.g. attention scores
        input_zero_point: zero point for input dequantization (scalar int)
        output_scale: scale factor for output requantization;
                      output_int8 = saturate_int8(softmax_float / output_scale)

    Returns:
        output: (T, D) int8 — requantized softmax output

    Steps:
        1. Dequantize: x_float[t, d] = input[t, d] - input_zero_point
        2. max_val[t] = max_d(x_float[t, d])
        3. exp_val[t, d] = exp(x_float[t, d] - max_val[t])
        4. sum_val[t] = sum_d(exp_val[t, d])
        5. prob[t, d] = exp_val[t, d] / sum_val[t]
        6. output[t, d] = saturate_int8(prob[t, d] / output_scale)
    """
    if input.ndim != 2:
        raise ValueError(f"input must be (T, D), got shape {input.shape}")

    # Dequantize to float
    x = input.astype(np.float64) - input_zero_point

    # Numerically stable softmax per row
    prob = softmax_float(x)

    # Requantize to int8
    scaled = prob / output_scale
    output = np.clip(np.round(scaled), -128, 127).astype(np.int8)

    return output


def _softmax_naive(
    input: np.ndarray,
    input_zero_point: int = 0,
    output_scale: float = 1.0 / 256.0,
) -> np.ndarray:
    """
    Doubly-naive triple-loop reference used to verify softmax_int8.
    Explicit loops over T and D for maximum clarity.
    """
    T, D = input.shape

    x = input.astype(np.float64) - input_zero_point
    output = np.zeros((T, D), dtype=np.int8)

    for t in range(T):
        # Pass 1: find max
        max_val = x[t, 0]
        for d in range(1, D):
            if x[t, d] > max_val:
                max_val = x[t, d]

        # Pass 2: exp and sum
        exp_vals = np.zeros(D, dtype=np.float64)
        exp_sum = 0.0
        for d in range(D):
            exp_vals[d] = np.exp(x[t, d] - max_val)
            exp_sum += exp_vals[d]

        # Pass 3: normalise and requantize
        for d in range(D):
            prob = exp_vals[d] / exp_sum
            scaled = prob / output_scale
            rounded = int(np.round(scaled))
            if rounded > 127:
                rounded = 127
            elif rounded < -128:
                rounded = -128
            output[t, d] = np.int8(rounded)

    return output


if __name__ == "__main__":
    print("=== softmax_int8 self-test ===\n")

    rng = np.random.default_rng(42)

    T, D = 8, 16
    input_zp = 0
    out_scale = 1.0 / 256.0

    # Synthetic int8 input
    x = rng.integers(-128, 128, size=(T, D)).astype(np.int8)

    print(f"Input shape:   {x.shape}  dtype={x.dtype}")
    print(f"input_zero_point={input_zp}, output_scale={out_scale}")

    out = softmax_int8(x, input_zero_point=input_zp, output_scale=out_scale)
    print(f"\nOutput shape:  {out.shape}  dtype={out.dtype}")
    print(f"Output sample (first 4 rows):\n{out[:4]}")
    print(f"Output min={out.min()}, max={out.max()}")

    # Verify against naive loop reference
    ref = _softmax_naive(x, input_zero_point=input_zp, output_scale=out_scale)
    assert out.shape == ref.shape, f"Shape mismatch: {out.shape} vs {ref.shape}"
    assert np.array_equal(out, ref), "Values differ from naive reference!"
    print("\nVerification against naive loop: PASSED")

    # Verify float softmax sums to 1
    x_float = x.astype(np.float64)
    prob = softmax_float(x_float)
    row_sums = prob.sum(axis=-1)
    assert np.allclose(row_sums, 1.0), f"Row sums not 1: {row_sums}"
    print("Verification: softmax_float rows sum to 1: PASSED")

    # Also test with uint8 input and nonzero zero point
    x2 = rng.integers(0, 256, size=(T, D), dtype=np.uint8)
    out2 = softmax_int8(x2, input_zero_point=128, output_scale=out_scale)
    ref2 = _softmax_naive(x2, input_zero_point=128, output_scale=out_scale)
    assert np.array_equal(out2, ref2), "uint8 with zp=128 test failed!"
    print("Verification with uint8 inputs (zp=128): PASSED")

    print("\nAll tests passed.")
