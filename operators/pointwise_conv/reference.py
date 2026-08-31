"""
NumPy reference implementation of pointwise (1x1) convolution in INT8 arithmetic.

A pointwise conv is a GEMM: each timestep's C_in channels are multiplied by a
(C_in, C_out) weight matrix to produce C_out output channels.

This serves as ground truth for NPU kernel correctness testing. The
implementation is intentionally written for clarity (not performance), using
explicit loops to mirror the mathematical definition of ConvInteger.
"""

import numpy as np


def pointwise_conv_int8(
    input: np.ndarray,
    weights: np.ndarray,
    input_zero_point: int = 0,
    weight_zero_point: int = 0,
) -> np.ndarray:
    """
    Pointwise (1x1) convolution in INT8 arithmetic.

    Implements ONNX ConvInteger semantics with kernel_size=1: each timestep's
    input vector is multiplied by the weight matrix, with zero-point subtraction
    before multiplication and INT32 accumulation.

    Args:
        input: (T, C_in) uint8 or int8 — input activations
        weights: (C_in, C_out) uint8 or int8 — pointwise weight matrix
        input_zero_point: zero point for input dequantization (scalar int)
        weight_zero_point: zero point for weight dequantization (scalar int)

    Returns:
        output: (T, C_out) int32 — accumulated convolution output (not requantized)

    Formula:
        output[t, j] = sum_{i=0}^{C_in-1} (input[t, i] - in_zp) * (weights[i, j] - w_zp)

    Equivalent to matrix multiply:
        output = (input - in_zp) @ (weights - w_zp)
    """
    if input.ndim != 2:
        raise ValueError(f"input must be (T, C_in), got shape {input.shape}")
    if weights.ndim != 2:
        raise ValueError(f"weights must be (C_in, C_out), got shape {weights.shape}")

    T, C_in = input.shape
    C_in_w, C_out = weights.shape
    if C_in != C_in_w:
        raise ValueError(f"Channel mismatch: input C_in={C_in}, weights C_in={C_in_w}")

    # Cast to int32 for zero-point subtraction and accumulation
    x = input.astype(np.int32) - input_zero_point    # (T, C_in) int32
    w = weights.astype(np.int32) - weight_zero_point  # (C_in, C_out) int32

    # Matrix multiply: (T, C_in) @ (C_in, C_out) -> (T, C_out)
    output = x @ w

    return output.astype(np.int32)


def _pointwise_conv_naive(
    input: np.ndarray,
    weights: np.ndarray,
    input_zero_point: int = 0,
    weight_zero_point: int = 0,
) -> np.ndarray:
    """
    Triple-loop reference used to verify pointwise_conv_int8.
    Explicit loops over T, C_out, C_in for maximum clarity.
    """
    T, C_in = input.shape
    C_out = weights.shape[1]

    x = input.astype(np.int32) - input_zero_point
    w = weights.astype(np.int32) - weight_zero_point
    output = np.zeros((T, C_out), dtype=np.int32)

    for t in range(T):
        for j in range(C_out):
            acc = np.int32(0)
            for i in range(C_in):
                acc += x[t, i] * w[i, j]
            output[t, j] = acc

    return output


if __name__ == "__main__":
    print("=== pointwise_conv_int8 self-test ===\n")

    rng = np.random.default_rng(42)

    T, C_in, C_out = 16, 8, 4
    input_zp = 128
    weight_zp = 127

    # Synthetic uint8 input and weights
    x = rng.integers(0, 256, size=(T, C_in), dtype=np.uint8)
    w = rng.integers(0, 256, size=(C_in, C_out), dtype=np.uint8)

    print(f"Input shape:   {x.shape}  dtype={x.dtype}")
    print(f"Weights shape: {w.shape}  dtype={w.dtype}")
    print(f"input_zero_point={input_zp}, weight_zero_point={weight_zp}")

    out = pointwise_conv_int8(x, w, input_zero_point=input_zp, weight_zero_point=weight_zp)
    print(f"\nOutput shape:  {out.shape}  dtype={out.dtype}")
    print(f"Output sample (first 4 timesteps):\n{out[:4]}")
    print(f"Output min={out.min()}, max={out.max()}")

    # Verify against naive triple-loop reference
    ref = _pointwise_conv_naive(x, w, input_zero_point=input_zp, weight_zero_point=weight_zp)
    assert out.shape == ref.shape, f"Shape mismatch: {out.shape} vs {ref.shape}"
    assert np.array_equal(out, ref), "Values differ from naive reference!"
    print("\nVerification against naive triple-loop: PASSED")

    # Also test with zero zero-points (signed int8)
    x2 = rng.integers(-128, 128, size=(T, C_in)).astype(np.int8)
    w2 = rng.integers(-128, 128, size=(C_in, C_out)).astype(np.int8)
    out2 = pointwise_conv_int8(x2, w2)
    ref2 = _pointwise_conv_naive(x2, w2)
    assert np.array_equal(out2, ref2), "int8 signed test failed!"
    print("Verification with signed int8 inputs (zp=0): PASSED")

    print("\nAll tests passed.")
