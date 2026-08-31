"""Facade — implementation lives in operators/layernorm (amd/IRON layout)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from operators.layernorm.design import *  # noqa: F401, F403
from operators.layernorm.design import main

if __name__ == "__main__":
    main()
