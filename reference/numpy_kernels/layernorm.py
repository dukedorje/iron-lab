"""
NumPy reference implementation of LayerNorm in INT8 arithmetic.

This serves as ground truth for NPU kernel correctness testing. The implementation
is intentionally written for clarity (not performance), using explicit loops to
mirror the mathematical definition of LayerNorm with quantized inputs.
"""

import numpy as np


def layernorm_int8(
    input: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    input_zero_point: int = 0,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    LayerNorm in INT8 arithmetic.

    Implements per-row normalization with affine scale+shift, followed by
    requantization back to int8.

    Args:
        input: (T, C) int8 or uint8 — input activations
        gamma: (C,) float32 — scale parameter (learned)
        beta: (C,) float32 — shift parameter (learned)
        input_zero_point: zero point for input dequantization (scalar int)
        eps: epsilon for numerical stability in variance computation

    Returns:
        output: (T, C) int8 — normalized, scaled, shifted, and requantized output

    Formula (per row t):
        x_f = float32(input[t, :] - input_zero_point)
        mean = sum(x_f) / C
        var  = sum((x_f - mean)^2) / C
        x_norm = (x_f - mean) / sqrt(var + eps)
        y = x_norm * gamma + beta
        output[t, :] = saturate_int8(round(y))
    """
    if input.ndim != 2:
        raise ValueError(f"input must be (T, C), got shape {input.shape}")
    if gamma.ndim != 1:
        raise ValueError(f"gamma must be (C,), got shape {gamma.shape}")
    if beta.ndim != 1:
        raise ValueError(f"beta must be (C,), got shape {beta.shape}")

    T, C = input.shape
    if gamma.shape[0] != C:
        raise ValueError(f"Channel mismatch: input C={C}, gamma C={gamma.shape[0]}")
    if beta.shape[0] != C:
        raise ValueError(f"Channel mismatch: input C={C}, beta C={beta.shape[0]}")

    # Cast to int32 for zero-point subtraction, then to float32 for normalization
    x_i32 = input.astype(np.int32) - input_zero_point  # (T, C) int32
    x_f32 = x_i32.astype(np.float32)                   # (T, C) float32

    gamma_f32 = gamma.astype(np.float32)  # (C,)
    beta_f32 = beta.astype(np.float32)    # (C,)

    output = np.zeros((T, C), dtype=np.int8)

    for t in range(T):
        row = x_f32[t]                          # (C,) float32
        mean = np.sum(row) / C                  # scalar float32
        diff = row - mean                       # (C,) float32
        var = np.sum(diff * diff) / C           # scalar float32
        inv_std = 1.0 / np.sqrt(var + eps)      # scalar float32
        x_norm = diff * inv_std                 # (C,) float32
        y = x_norm * gamma_f32 + beta_f32       # (C,) float32
        # Requantize: round to nearest, saturate to int8
        y_rounded = np.round(y).astype(np.int32)
        y_clipped = np.clip(y_rounded, -128, 127)
        output[t] = y_clipped.astype(np.int8)

    return output


def _layernorm_naive(
    input: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    input_zero_point: int = 0,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Doubly-naive triple-loop reference used to verify layernorm_int8.
    Explicit loops over T, C for maximum clarity.
    """
    T, C = input.shape

    x_i32 = input.astype(np.int32) - input_zero_point
    x_f32 = x_i32.astype(np.float32)

    gamma_f32 = gamma.astype(np.float32)
    beta_f32 = beta.astype(np.float32)

    output = np.zeros((T, C), dtype=np.int8)

    for t in range(T):
        # Compute mean
        mean = np.float32(0.0)
        for c in range(C):
            mean += x_f32[t, c]
        mean /= C

        # Compute variance
        var = np.float32(0.0)
        for c in range(C):
            diff = x_f32[t, c] - mean
            var += diff * diff
        var /= C

        inv_std = np.float32(1.0 / np.sqrt(var + eps))

        # Normalize, scale, shift, requantize
        for c in range(C):
            x_norm = (x_f32[t, c] - mean) * inv_std
            y = x_norm * gamma_f32[c] + beta_f32[c]
            y_rounded = int(np.round(y))
            if y_rounded > 127:
                y_rounded = 127
            elif y_rounded < -128:
                y_rounded = -128
            output[t, c] = np.int8(y_rounded)

    return output


if __name__ == "__main__":
    print("=== layernorm_int8 self-test ===\n")

    rng = np.random.default_rng(42)

    T, C = 16, 64
    input_zp = 0

    # Synthetic signed int8 input
    x = rng.integers(-128, 128, size=(T, C)).astype(np.int8)
    gamma = rng.standard_normal(C).astype(np.float32)
    beta = rng.standard_normal(C).astype(np.float32)

    print(f"Input shape:   {x.shape}  dtype={x.dtype}")
    print(f"Gamma shape:   {gamma.shape}  dtype={gamma.dtype}")
    print(f"Beta shape:    {beta.shape}  dtype={beta.dtype}")
    print(f"input_zero_point={input_zp}")

    out = layernorm_int8(x, gamma, beta, input_zero_point=input_zp)
    print(f"\nOutput shape:  {out.shape}  dtype={out.dtype}")
    print(f"Output sample (first 4 timesteps, first 8 channels):\n{out[:4, :8]}")
    print(f"Output min={out.min()}, max={out.max()}")

    # Verify against naive triple-loop reference
    ref = _layernorm_naive(x, gamma, beta, input_zero_point=input_zp)
    assert out.shape == ref.shape, f"Shape mismatch: {out.shape} vs {ref.shape}"
    assert np.array_equal(out, ref), "Values differ from naive reference!"
    print("\nVerification against naive triple-loop: PASSED")

    # Also test with uint8 inputs and non-zero zero-point
    x2 = rng.integers(0, 256, size=(T, C), dtype=np.uint8)
    input_zp2 = 128
    out2 = layernorm_int8(x2, gamma, beta, input_zero_point=input_zp2)
    ref2 = _layernorm_naive(x2, gamma, beta, input_zero_point=input_zp2)
    assert np.array_equal(out2, ref2), "uint8 with zp=128 test failed!"
    print("Verification with uint8 inputs (zp=128): PASSED")

    # Test with identity gamma/beta (gamma=1, beta=0)
    gamma_id = np.ones(C, dtype=np.float32)
    beta_id = np.zeros(C, dtype=np.float32)
    out3 = layernorm_int8(x, gamma_id, beta_id)
    ref3 = _layernorm_naive(x, gamma_id, beta_id)
    assert np.array_equal(out3, ref3), "Identity gamma/beta test failed!"
    print("Verification with identity gamma/beta: PASSED")

    print("\nAll tests passed.")
