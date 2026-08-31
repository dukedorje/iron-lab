"""Re-export. Implementation lives in operators/softmax/reference.py."""

from operators.softmax.reference import _softmax_naive, softmax_float, softmax_int8

__all__ = ["softmax_float", "softmax_int8"]
