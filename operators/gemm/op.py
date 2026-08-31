"""Host contract for the INT8 GEMM operator."""

from __future__ import annotations

NAME = "gemm"
TARGET = "npu2"
GEOMETRY = "smoke"  # 64x64x64; Parakeet encoder matmuls need tiling
M = 64
N = 64
K = 64
VEC = 64
