"""Re-export. Implementation lives in operators/activations/reference.py."""

from operators.activations.reference import (
    _gelu_naive,
    _silu_naive,
    gelu_int8,
    silu_int8,
)

__all__ = ["silu_int8", "gelu_int8"]
