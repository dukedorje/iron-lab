"""Host contract for the INT8 pointwise (1x1) conv operator."""

from __future__ import annotations

NAME = "pointwise_conv"
TARGET = "npu2"
GEOMETRY = "smoke"  # C_in=C_out=64; Parakeet is 1024 and needs multi-pass tiling
C_IN = 64
C_OUT = 64
VEC = 64
