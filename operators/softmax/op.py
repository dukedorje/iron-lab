"""Host contract for the INT8 softmax operator."""

from __future__ import annotations

NAME = "softmax"
TARGET = "npu2"
GEOMETRY = "smoke"  # D=64; not full Parakeet attention width
D = 64
