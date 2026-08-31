"""Re-export. Implementation lives in operators/gemm/reference.py."""

from operators.gemm.reference import _gemm_naive, gemm_int8

__all__ = ["gemm_int8"]
