"""
NumPy reference implementation of depthwise conv 1D in INT8 arithmetic.

This serves as ground truth for NPU kernel correctness testing. The implementation
is intentionally written for clarity (not performance), using explicit loops to
mirror the mathematical definition of ConvInteger.
"""

import numpy as np


def dwconv_1d_int8(
    input: np.ndarray,
    weights: np.ndarray,
    input_zero_point: int = 0,
    weight_zero_point: int = 0,
) -> np.ndarray:
    """
    Depthwise conv 1D in INT8 arithmetic.

    Implements ONNX ConvInteger semantics: each input channel is convolved
    independently with its corresponding weight kernel, with zero-point
    subtraction before multiplication and INT32 accumulation.

    Args:
        input: (T, C) uint8 or int8 — input activations
        weights: (C, K) uint8 or int8 — depthwise weights, K=kernel_size
        input_zero_point: zero point for input dequantization (scalar int)
        weight_zero_point: zero point for weight dequantization (scalar int)

    Returns:
        output: (T_out, C) int32 — accumulated convolution output (not requantized)
                where T_out = T - K + 1  (valid/no-padding convolution)

    Formula:
        output[t, c] = sum_{k=0}^{K-1} (input[t+k, c] - input_zp) * (weights[c, k] - weight_zp)

    Matches ONNX ConvInteger spec:
        https://onnx.ai/onnx/operators/onnx__ConvInteger.html
    """
    if input.ndim != 2:
        raise ValueError(f"input must be (T, C), got shape {input.shape}")
    if weights.ndim != 2:
        raise ValueError(f"weights must be (C, K), got shape {weights.shape}")

    T, C = input.shape
    C_w, K = weights.shape
    if C != C_w:
        raise ValueError(f"Channel mismatch: input C={C}, weights C={C_w}")

    T_out = T - K + 1
    if T_out <= 0:
        raise ValueError(f"Input length T={T} too short for kernel K={K}")

    # Cast to int32 for zero-point subtraction and accumulation
    x = input.astype(np.int32) - input_zero_point    # (T, C) int32
    w = weights.astype(np.int32) - weight_zero_point  # (C, K) int32

    output = np.zeros((T_out, C), dtype=np.int32)

    for t in range(T_out):
        for k in range(K):
            output[t] += x[t + k] * w[:, k]  # elementwise across C

    return output


def _dwconv_1d_naive(
    input: np.ndarray,
    weights: np.ndarray,
    input_zero_point: int = 0,
    weight_zero_point: int = 0,
) -> np.ndarray:
    """
    Doubly-naive triple-loop reference used to verify dwconv_1d_int8.
    Explicit loops over T, C, K for maximum clarity.
    """
    T, C = input.shape
    K = weights.shape[1]
    T_out = T - K + 1

    x = input.astype(np.int32) - input_zero_point
    w = weights.astype(np.int32) - weight_zero_point
    output = np.zeros((T_out, C), dtype=np.int32)

    for t in range(T_out):
        for c in range(C):
            acc = np.int32(0)
            for k in range(K):
                acc += x[t + k, c] * w[c, k]
            output[t, c] = acc

    return output


if __name__ == "__main__":
    print("=== dwconv_1d_int8 self-test ===\n")

    rng = np.random.default_rng(42)

    T, C, K = 32, 8, 3
    input_zp = 128
    weight_zp = 127

    # Synthetic uint8 input and weights
    x = rng.integers(0, 256, size=(T, C), dtype=np.uint8)
    w = rng.integers(0, 256, size=(C, K), dtype=np.uint8)

    print(f"Input shape:   {x.shape}  dtype={x.dtype}")
    print(f"Weights shape: {w.shape}  dtype={w.dtype}")
    print(f"input_zero_point={input_zp}, weight_zero_point={weight_zp}")

    out = dwconv_1d_int8(x, w, input_zero_point=input_zp, weight_zero_point=weight_zp)
    print(f"\nOutput shape:  {out.shape}  dtype={out.dtype}")
    print(f"Output sample (first 4 timesteps, all channels):\n{out[:4]}")
    print(f"Output min={out.min()}, max={out.max()}")

    # Verify against naive triple-loop reference
    ref = _dwconv_1d_naive(x, w, input_zero_point=input_zp, weight_zero_point=weight_zp)
    assert out.shape == ref.shape, f"Shape mismatch: {out.shape} vs {ref.shape}"
    assert np.array_equal(out, ref), "Values differ from naive reference!"
    print("\nVerification against naive triple-loop: PASSED")

    # Also test with zero zero-points (no quantization offset)
    x2 = rng.integers(-128, 128, size=(T, C)).astype(np.int8)
    w2 = rng.integers(-128, 128, size=(C, K)).astype(np.int8)
    out2 = dwconv_1d_int8(x2, w2)
    ref2 = _dwconv_1d_naive(x2, w2)
    assert np.array_equal(out2, ref2), "int8 signed test failed!"
    print("Verification with signed int8 inputs (zp=0): PASSED")

    print("\nAll tests passed.")
