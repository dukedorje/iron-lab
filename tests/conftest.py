"""Pytest configuration for parakeet-aie tests.

Provides:
- ``--no-npu`` CLI flag: skip all tests marked ``npu_required``
- ``npu_required`` marker: decorate tests that need a physical NPU device
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--no-npu",
        action="store_true",
        default=False,
        help="Skip tests that require NPU hardware (npu_required marker).",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "npu_required: mark test as requiring a physical NPU device. "
        "Skip with --no-npu.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if not config.getoption("--no-npu"):
        return
    skip_npu = pytest.mark.skip(reason="NPU hardware not available (--no-npu)")
    for item in items:
        if item.get_closest_marker("npu_required"):
            item.add_marker(skip_npu)
