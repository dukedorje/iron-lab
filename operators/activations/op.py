"""Host contract for INT8 SiLU / GeLU activations."""

from __future__ import annotations

NAME = "activations"
TARGET = "npu2"
GEOMETRY = "parakeet"  # C=1024 matches encoder hidden size
C = 1024
