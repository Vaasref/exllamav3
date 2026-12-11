"""Patch-trained motif frequencies and a byte-aligned range ANS stream."""

import numpy as np


_SCALE_BITS = 12
_TOTAL = 1 << _SCALE_BITS
_LOWER = 1 << 23
_MAX_MODELS = 8


class MotifModel:
    def __init__(self, weights):
        self.frequencies = tuple(map(int, weights))
        starts = np.r_[0, np.cumsum(weights[:-1], dtype=np.int64)]
        self.starts = tuple(map(int, starts))
        self.lookup = tuple(np.repeat(np.arange(len(weights)), weights).tolist())

    def decode(self, data, count):
        if not isinstance(data, bytes) or len(data) < 4:
            raise ValueError("Invalid shared XOR motif entropy stream")
        state = int.from_bytes(data[:4], "little")
        if not _LOWER <= state < _LOWER << 8:
            raise ValueError("Invalid shared XOR motif entropy state")
        position = 4
        symbols = []
        for _ in range(count):
            slot = state & (_TOTAL - 1)
            symbol = self.lookup[slot]
            symbols.append(symbol)
            state = self.frequencies[symbol] * (state >> _SCALE_BITS) + slot - self.starts[symbol]
            while state < _LOWER:
                if position == len(data):
                    raise ValueError("Truncated shared XOR motif entropy stream")
                state = (state << 8) | data[position]
                position += 1
        if state != _LOWER or position != len(data):
            raise ValueError("Invalid shared XOR motif entropy termination")
        return np.asarray(symbols, dtype=np.uint16)

def read_models(data, symbol_count):
    if not isinstance(data, list) or not 1 <= len(data) <= _MAX_MODELS or not 2 <= symbol_count < _TOTAL:
        raise ValueError("Invalid shared XOR motif frequency models")
    models = []
    for raw in data:
        if not isinstance(raw, bytes) or len(raw) != symbol_count * 2:
            raise ValueError("Invalid shared XOR motif frequencies")
        weights = np.frombuffer(raw, dtype="<u2")
        if not weights.all() or weights.sum() != _TOTAL:
            raise ValueError("Invalid shared XOR motif frequency total")
        models.append(MotifModel(weights))
    return models
