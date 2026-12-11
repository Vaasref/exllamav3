"""Learn shared XOR motifs and encode where they recur in packed weights."""

import numpy as np


_MAX_TAG_BITS = 8
_GAP_BLOCK = 64
_GAP_ORDERS = np.array([0, -1, 1, -2, 2, -3, 3, -4, 4], dtype=np.int64)


def _unpack_fixed(data, length, width):
    if not isinstance(data, bytes) or len(data) != (length * width + 7) // 8:
        raise ValueError("Invalid shared XOR bit stream length")
    if not width:
        return np.zeros(length, dtype=np.uint64)
    count = length * width
    if count % 8 and data[-1] >> (count % 8):
        raise ValueError("Invalid shared XOR padding")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=count, bitorder="little")
    lanes = np.arange(width, dtype=np.uint64)
    return np.sum(bits.reshape(length, width).astype(np.uint64) << lanes, axis=1, dtype=np.uint64)


def _adaptive_remainders(count, base_order, tags, low):
    blocks = (count + _GAP_BLOCK - 1) // _GAP_BLOCK
    choices = _unpack_fixed(tags, blocks, 4)
    if np.any(choices >= len(_GAP_ORDERS)) or not isinstance(low, bytes):
        raise ValueError("Invalid shared XOR gap orders")
    orders = np.repeat(np.clip(base_order + _GAP_ORDERS[choices], 0, 62), _GAP_BLOCK)[:count]
    remainders = np.empty(count, dtype=np.uint64)
    cursor = 0
    for order in np.unique(orders):
        matching = orders == order
        length = int(matching.sum())
        stop = cursor + (length * int(order) + 7) // 8
        remainders[matching] = _unpack_fixed(low[cursor:stop], length, int(order))
        cursor = stop
    if cursor != len(low):
        raise ValueError("Invalid shared XOR gap remainder length")
    return orders.astype(np.uint64), remainders


def _placement_positions(count, order, high, low, size, predictive=False):
    if type(count) is not int or not 1 <= count <= size // 2 or type(order) is not int or not 0 <= order <= 62:
        raise ValueError("Invalid shared XOR placement metadata")
    unary = high[-1] if isinstance(high, list) and len(high) == 2 else high
    if not isinstance(unary, bytes) or len(unary) < (count + 7) // 8:
        raise ValueError("Invalid shared XOR placement stream")
    if isinstance(high, list):
        if not predictive or len(high) != 2:
            raise ValueError("Invalid shared XOR adaptive gap stream")
        orders, remainders = _adaptive_remainders(count, order, high[0], low)
        high = high[1]
        minimum = int(orders.min())
    else:
        orders, remainders = np.uint64(order), _unpack_fixed(low, count, order)
        minimum = order
    if len(high) > ((size // 2 >> minimum) + count + 7) // 8:
        raise ValueError("Invalid shared XOR placement stream")
    markers = np.flatnonzero(np.unpackbits(np.frombuffer(high, dtype=np.uint8), bitorder="little"))
    if len(markers) != count or len(high) != (int(markers[-1]) + 8) // 8:
        raise ValueError("Invalid shared XOR placement count")
    quotients = np.diff(markers, prepend=-1).astype(np.uint64) - 1
    if np.any(quotients > (np.uint64(size // 2) >> orders)):
        raise ValueError("Shared XOR placement exceeds tensor")
    positions = np.cumsum((quotients << orders) + remainders + 1, dtype=np.uint64) - 1
    if int(positions[-1]) >= size // 2 or np.any(positions[1:] <= positions[:-1]):
        raise ValueError("Shared XOR placement exceeds tensor")
    return positions.astype(np.int64)


def read_tables(data):
    if not isinstance(data, list) or not 1 <= len(data) <= 2:
        raise ValueError("Invalid shared XOR motif table")
    tables = []
    seen = {0}
    for raw in data:
        if not isinstance(raw, bytes) or len(raw) % 2 or not 2 <= len(raw) < 2 * (1 << _MAX_TAG_BITS):
            raise ValueError("Invalid shared XOR motif table")
        motifs = np.frombuffer(raw, dtype="<u2")
        values = set(map(int, motifs))
        if len(values) != len(motifs) or values & seen:
            raise ValueError("Duplicate or zero shared XOR motif")
        seen.update(values)
        tables.append(motifs)
    return tables


def unpack_noise(data, tables, size, models=(), predictive=False):
    if not isinstance(data, list) or len(data) != 6:
        raise ValueError("Invalid shared XOR entry")
    count, order, high, low, tags, literals = data
    if not tables or not isinstance(tags, list):
        raise ValueError("Missing shared XOR motif table")
    positions = _placement_positions(count, order, high, low, size, predictive)
    words = np.empty(count, dtype=np.uint16)
    if tags and type(tags[0]) is int:
        if not predictive or len(tags) != 2 or not 0 <= tags[0] < len(models):
            raise ValueError("Invalid shared XOR motif frequency model")
        codes = models[tags[0]].decode(tags[1], count)
        matched = codes != 0
        words[matched] = np.concatenate(tables)[codes[matched] - 1]
        pending = np.flatnonzero(~matched)
    else:
        if len(tags) != len(tables):
            raise ValueError("Missing shared XOR motif table")
        pending = np.arange(count)
        for stream, table in zip(tags, tables, strict=True):
            codes = _unpack_fixed(stream, len(pending), len(table).bit_length())
            if np.any(codes > len(table)):
                raise ValueError("Invalid shared XOR motif reference")
            matched = codes != 0
            words[pending[matched]] = table[codes[matched] - 1]
            pending = pending[~matched]
    if not isinstance(literals, bytes) or len(literals) != 2 * len(pending):
        raise ValueError("Invalid shared XOR motif literals")
    literal_words = np.frombuffer(literals, dtype="<u2")
    if np.any(literal_words == 0):
        raise ValueError("Invalid zero shared XOR motif")
    words[pending] = literal_words
    offsets = (2 * positions[:, None] + np.arange(2)).ravel()
    values = words.astype("<u2", copy=False).view(np.uint8)
    kept = values != 0
    return offsets[kept], values[kept]
