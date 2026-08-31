"""Host contract for the INT8 LayerNorm operator."""

from __future__ import annotations

NAME = "layernorm"
TARGET = "npu2"
GEOMETRY = "parakeet"  # C=1024 matches encoder hidden size
C = 1024
