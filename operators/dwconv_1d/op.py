"""Host contract for the Parakeet depthwise conv 1D operator."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .design import load_weights_signed as _load

NAME = "dwconv_1d"
TARGET = "npu2"
C = 1024
K = 9
VEC = 64

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_weights_signed():
    return _load()
