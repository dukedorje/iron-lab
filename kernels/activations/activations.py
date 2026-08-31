"""Facade — implementation lives in operators/activations (amd/IRON layout)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from operators.activations.design import *  # noqa: F401, F403
from operators.activations.design import main

if __name__ == "__main__":
    main()
