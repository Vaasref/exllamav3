"""Deterministic, periodic low-frequency fields for packed XOR recipes."""

from dataclasses import dataclass
from math import prod

import numpy as np


U32 = (1 << 32) - 1
_KNOTS = 4
_FRACTION = 1 << 16


def mix32(values, seed):
    x = (values.astype(np.uint64) ^ np.uint64(seed)) & U32
    x = ((x ^ (x >> 16)) * 0x7feb352d) & U32
    x = ((x ^ (x >> 15)) * 0x846ca68b) & U32
    return x ^ (x >> 16)


@dataclass(frozen=True)
class FieldPattern:
    seed: int
    stride: int
    spacing: tuple[int, int]
    threshold: int
    window: int
    phase: tuple[int, int]
    bits: int

    @classmethod
    def from_document(cls, data, shape):
        if len(data) != 8 or len(shape) != 3:
            raise ValueError("XOR fields require a two-dimensional tile grid")
        _, seed, stride, spacing, threshold, window, phase, bits = data
        if any(not isinstance(axis, list) or len(axis) != 2 or any(type(x) is not int for x in axis)
               for axis in (spacing, phase)):
            raise ValueError("Invalid XOR field axes")
        if any(type(x) is not int for x in (seed, stride, threshold, window, bits)):
            raise ValueError("Invalid XOR field parameters")
        width = shape[-1] * 16
        if (not 0 <= seed <= U32 or not 1 <= stride <= prod(shape[:-1])
                or not all(1 <= step <= 1 << 24 for step in spacing) or not 0 <= threshold < _FRACTION
                or not 0 <= window < width or not all(0 <= step < width for step in phase)
                or not 1 <= bits < _FRACTION):
            raise ValueError("Invalid XOR field parameters")
        return cls(seed, stride, tuple(spacing), threshold, window, tuple(phase), bits)


def field_values(coords, pattern):
    """Interpolate a repeating lattice with fixed-point arithmetic."""
    row, col = coords
    step_r, step_c = pattern.spacing
    r, y = np.divmod(row, step_r)
    c, x = np.divmod(col, step_c)
    y = y * _FRACTION // step_r
    x = x * _FRACTION // step_c

    def knot(dy, dx):
        index = (r + dy) % _KNOTS * _KNOTS + (c + dx) % _KNOTS
        # Use a separate hash stream from the sparse carrier.
        return (mix32(index, pattern.seed ^ 0x9e3779b9) & 0xffff).astype(np.int64)

    top = (knot(0, 0) * (_FRACTION - x) + knot(0, 1) * x) // _FRACTION
    bottom = (knot(1, 0) * (_FRACTION - x) + knot(1, 1) * x) // _FRACTION
    return (top * (_FRACTION - y) + bottom * y) // _FRACTION
