# Story 1.1: uv Python Environment Setup — Dev Agent Record

**Status:** done
**Blocker Type:** none
**Blocker Detail:** n/a

## What was done
- Installed uv 0.11.6 via official installer (`curl -LsSf https://astral.sh/uv/install.sh | sh`) — uv was not pre-installed on the system; binary lands at `/home/dorje/.local/bin/uv`
- Ran `uv init --no-readme --python 3.12` in `/home/dorje/work/AI/parakeet-aie` — created `pyproject.toml` and `.python-version` with `requires-python = ">=3.12"`
- Added `numpy`, `onnx`, `pytest` via `uv add` — all resolved and installed successfully
- Attempted `uv add mlir-aie` — package is **not on PyPI**, command failed with "not found in package registry"
- Checked GitHub release assets for v1.3.1: wheel exists as `mlir_aie-1.3.1-cp312-cp312-manylinux_2_35_x86_64.whl` (requires glibc >= 2.35; system has glibc 2.43)
- Installed mlir-aie directly: `uv pip install https://github.com/Xilinx/mlir-aie/releases/download/v1.3.1/mlir_aie-1.3.1-cp312-cp312-manylinux_2_35_x86_64.whl` — **succeeded**
- Note: mlir-aie installation downgraded numpy from 2.4.4 → 1.26.4 (mlir-aie pin); updated pyproject.toml lower bound to `>=1.26.4`
- Verified all three imports: `import numpy` ✓, `import onnx` ✓, `import aie` ✓
- Updated `.gitignore` (was only `.omc`) to cover Python artifacts, AIE build artifacts, editor files, OS files, and `.omc/`
- Added comment in `pyproject.toml` under `[tool.uv.sources]` documenting the manual mlir-aie install command for future contributors

## Files created/modified
- `/home/dorje/work/AI/parakeet-aie/pyproject.toml` — created by uv init, updated with deps and mlir-aie install note
- `/home/dorje/work/AI/parakeet-aie/.python-version` — created by uv init (contains `3.12`)
- `/home/dorje/work/AI/parakeet-aie/uv.lock` — created by uv (lockfile)
- `/home/dorje/work/AI/parakeet-aie/.venv/` — Python 3.12.13 virtual environment
- `/home/dorje/work/AI/parakeet-aie/.gitignore` — updated with full set of ignores

## Notes
- mlir-aie is **not on PyPI** and cannot be declared as a standard `uv add` dependency. Future contributors must run the manual `uv pip install <wheel-url>` command after `uv sync`. Consider adding a `Makefile` target or `scripts/setup.sh` in a future story to automate this.
- mlir-aie v1.3.1 pins numpy < 2.0 (installs 1.26.4). If numpy 2.x features are needed in reference implementations, they cannot coexist with mlir-aie in the same venv.
- The wheel tag is `manylinux_2_35` — compatible with Arch Linux glibc 2.43. No glibc mismatch on this system.
- mlir-aie also pulls in: `aiofiles`, `cloudpickle`, `markdown-it-py`, `mdurl`, `rich` as runtime deps.
- uv binary path: `/home/dorje/.local/bin/uv` — not in the shell PATH at conversation start; sourcing `~/.local/bin` or using the full path is required until shell is reloaded.
