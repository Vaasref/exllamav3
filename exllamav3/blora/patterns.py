"""Portable, seeded XOR recipes over multidimensional packed word arrays."""

from dataclasses import dataclass
from math import prod

import numpy as np

from .pattern_field import FieldPattern, U32, field_values, mix32


MAX_PATTERNS = 8


@dataclass(frozen=True)
class Pattern:
    seed: int
    stride: int
    origin: tuple[int, ...]
    extent: tuple[int, ...]
    window: int
    phase: tuple[int, ...]
    bits: int

    @classmethod
    def from_document(cls, data, shape):
        if not isinstance(data, list) or len(data) != 7:
            raise ValueError("Invalid XOR pattern recipe")
        seed, stride, origin, extent, window, phase, bits = data
        axes, width_bits = shape[:-1], shape[-1] * 16
        if any(not isinstance(values, list) or len(values) != len(axes)
               or any(type(value) is not int for value in values) for values in (origin, extent, phase)):
            raise ValueError("Invalid XOR pattern axes")
        if any(not 0 <= start < width or not 1 <= length <= width - start or not 0 <= offset < width_bits
               for start, length, offset, width in zip(origin, extent, phase, axes, strict=True)):
            raise ValueError("XOR pattern region exceeds the packed tensor")
        if (any(type(value) is not int for value in (seed, stride, window, bits))
                or not 0 <= seed <= U32 or not 1 <= stride <= prod(extent)
                or not 0 <= window < width_bits or not 1 <= bits <= 0xffff):
            raise ValueError("Invalid XOR pattern parameters")
        return cls(seed, stride, tuple(origin), tuple(extent), window, tuple(phase), bits)


def decode_patterns(document, dtype, shape, size, *, allow_fields=True):
    if not isinstance(document, list) or not 1 <= len(document) <= MAX_PATTERNS:
        raise ValueError("Invalid XOR pattern list")
    if (dtype not in {"I16", "U16"} or not 2 <= len(shape) <= 8 or not all(shape)
            or shape[-1] > 65536 or prod(shape) * 2 != size or size >= 1 << 63):
        raise ValueError("XOR patterns require a multidimensional packed 16-bit tensor")
    patterns = []
    for recipe in document:
        if isinstance(recipe, list) and recipe and recipe[0] == "field":
            if not allow_fields:
                raise ValueError("XOR fields require BLoRA version 3")
            patterns.append(FieldPattern.from_document(recipe, shape))
        else:
            patterns.append(Pattern.from_document(recipe, shape))
    return tuple(patterns)


def _slot(group, pattern):
    return (mix32(group, pattern.seed) % pattern.stride).astype(np.int64)


def _windows(coords, pattern, width_bits):
    starts = np.full(len(coords[0]), pattern.window, dtype=np.int64)
    for axis, offset in zip(coords, pattern.phase, strict=True):
        if offset:
            starts = (starts + axis % width_bits * offset) % width_bits
    return starts


def window_words(windows, bits, width):
    words, offset = np.divmod(windows, 16)
    shifted = np.uint32(bits) << offset.astype(np.uint32)
    return words, shifted.astype(np.uint16), (words + 1) % width, (shifted >> 16).astype(np.uint16)


def pattern_bytes(shape, patterns, tiles):
    """Expand only the requested flat tiles, in little-endian packed byte order."""
    coords = np.unravel_index(tiles, shape[:-1])
    words = np.zeros((len(tiles), shape[-1]), dtype="<u2")
    for pattern in patterns:
        if isinstance(pattern, FieldPattern):
            chosen = np.flatnonzero(tiles % pattern.stride == _slot(tiles // pattern.stride, pattern))
            chosen = chosen[field_values(tuple(axis[chosen] for axis in coords), pattern) >= pattern.threshold]
        else:
            inside = np.ones(len(tiles), dtype=np.bool_)
            ranks = np.zeros(len(tiles), dtype=np.int64)
            for axis, start, extent in zip(coords, pattern.origin, pattern.extent, strict=True):
                local = axis - start
                inside &= (local >= 0) & (local < extent)
                ranks = ranks * extent + np.clip(local, 0, extent - 1)
            chosen = np.flatnonzero(inside & (ranks % pattern.stride == _slot(ranks // pattern.stride, pattern)))
        windows = _windows(tuple(axis[chosen] for axis in coords), pattern, shape[-1] * 16)
        first, low, second, high = window_words(windows, pattern.bits, shape[-1])
        words[chosen, first] ^= low
        words[chosen, second] ^= high
    return words.view(np.uint8)
