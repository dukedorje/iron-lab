"""
NumPy reference implementation of INT8 general matrix multiply (GEMM).

This serves as ground truth for NPU kernel correctness testing. The implementation
is intentionally written for clarity (not performance), using vectorized NumPy ops
to mirror the mathematical definition of quantized matrix multiplication.
"""

import numpy as np


def gemm_int8(
    A: np.ndarray,
    B: np.ndarray,
    a_zero_point: int = 0,
    b_zero_point: int = 0,
) -> np.ndarray:
    """
    INT8 general matrix multiply with zero-point subtraction.

    Computes C = (A - a_zp) @ (B - b_zp) in INT32 arithmetic,
    matching quantized GEMM semantics.

    Args:
        A: (M, K) uint8 or int8 -- left matrix
        B: (K, N) uint8 or int8 -- right matrix
        a_zero_point: zero point for A dequantization (scalar int)
        b_zero_point: zero point for B dequantization (scalar int)

    Returns:
        output: (M, N) int32 -- accumulated output (no requantization)

    Formula:
        output[m, n] = sum_{k=0}^{K-1} (A[m, k] - a_zp) * (B[k, n] - b_zp)
    """
    if A.ndim != 2:
        raise ValueError(f"A must be (M, K), got shape {A.shape}")
    if B.ndim != 2:
        raise ValueError(f"B must be (K, N), got shape {B.shape}")

    M, K_a = A.shape
    K_b, N = B.shape
    if K_a != K_b:
        raise ValueError(f"K dimension mismatch: A K={K_a}, B K={K_b}")

    # Cast to int32 for zero-point subtraction and accumulation
    a = A.astype(np.int32) - a_zero_point   # (M, K) int32
    b = B.astype(np.int32) - b_zero_point   # (K, N) int32

    output = a @ b  # (M, N) int32

    return output


def _gemm_naive(
    A: np.ndarray,
    B: np.ndarray,
    a_zero_point: int = 0,
    b_zero_point: int = 0,
) -> np.ndarray:
    """
    Triply-naive triple-loop reference used to verify gemm_int8.
    Explicit loops over M, N, K for maximum clarity.
    """
    M, K = A.shape
    _, N = B.shape

    a = A.astype(np.int32) - a_zero_point
    b = B.astype(np.int32) - b_zero_point
    output = np.zeros((M, N), dtype=np.int32)

    for m in range(M):
        for n in range(N):
            acc = np.int32(0)
            for k in range(K):
                acc += a[m, k] * b[k, n]
            output[m, n] = acc

    return output


if __name__ == "__main__":
    print("=== gemm_int8 self-test ===\n")

    rng = np.random.default_rng(42)

    M, K, N = 8, 16, 8
    a_zp = 128
    b_zp = 127

    # Synthetic uint8 inputs
    A = rng.integers(0, 256, size=(M, K), dtype=np.uint8)
    B = rng.integers(0, 256, size=(K, N), dtype=np.uint8)

    print(f"A shape: {A.shape}  dtype={A.dtype}")
    print(f"B shape: {B.shape}  dtype={B.dtype}")
    print(f"a_zero_point={a_zp}, b_zero_point={b_zp}")

    out = gemm_int8(A, B, a_zero_point=a_zp, b_zero_point=b_zp)
    print(f"\nOutput shape: {out.shape}  dtype={out.dtype}")
    print(f"Output sample (first 4 rows):\n{out[:4]}")
    print(f"Output min={out.min()}, max={out.max()}")

    # Verify against naive triple-loop reference
    ref = _gemm_naive(A, B, a_zero_point=a_zp, b_zero_point=b_zp)
    assert out.shape == ref.shape, f"Shape mismatch: {out.shape} vs {ref.shape}"
    assert np.array_equal(out, ref), "Values differ from naive reference!"
    print("\nVerification against naive triple-loop: PASSED")

    # Also test with zero zero-points (no quantization offset)
    A2 = rng.integers(-128, 128, size=(M, K)).astype(np.int8)
    B2 = rng.integers(-128, 128, size=(K, N)).astype(np.int8)
    out2 = gemm_int8(A2, B2)
    ref2 = _gemm_naive(A2, B2)
    assert np.array_equal(out2, ref2), "int8 signed test failed!"
    print("Verification with signed int8 inputs (zp=0): PASSED")

    print("\nAll tests passed.")
