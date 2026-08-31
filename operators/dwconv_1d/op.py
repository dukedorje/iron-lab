"""Host contract for the Parakeet depthwise conv 1D operator."""

from __future__ import annotations

from pathlib import Path

from .design import load_weights_signed as _load

NAME = "dwconv_1d"
TARGET = "npu2"
GEOMETRY = "parakeet"  # C=1024, K=9 matches encoder first conv
C = 1024
K = 9
VEC = 64

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_weights_signed():
    return _load()
