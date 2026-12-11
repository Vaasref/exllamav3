"""Portable XOR masks over the raw payloads of named SafeTensors entries."""

import hashlib
from dataclasses import dataclass, replace
from functools import cached_property
from struct import Struct

import numpy as np

from .pattern_field import FieldPattern
from .patterns import Pattern, decode_patterns, pattern_bytes
from .xor_codec import PACKED_XOR, pack_explicit_runs, packed_spans, read_uint as _uint


FORMAT = "exllamav3-blora"
VERSION = 7
_SHARED_NOISE_VERSION = 6
_PACKED_VERSION = 5
_INDEX_VERSION = 4
_FIELD_VERSION = 3
_WINDOW_VERSION = 2
XOR_RUNS_PER_GROUP = 128
_XOR_RESTART = Struct("<QQ")
_PATTERN_CHUNK_BYTES = 1 << 20
_BIT_VALUES = tuple(memoryview(bytes((1 << bit,))) for bit in range(8))


def _cbor():
    try:
        import cbor2
    except ImportError as exc:
        raise RuntimeError("BLoRA requires cbor2. Reinstall ExLlamaV3 with its dependencies.") from exc
    return cbor2


def _run_spans(data, size, base=0):
    position = 0
    end = base
    while position < len(data):
        gap, position = _uint(data, position)
        length, position = _uint(data, position)
        start = end + gap
        end = start + length
        stop = position + length
        if not length or end > size or stop > len(data) or not data[position] or not data[stop - 1]:
            raise ValueError("Invalid XOR run")
        yield start, position, length
        position = stop


def runs(data, size):
    """Yield byte offsets and XOR values without copying the run payloads."""
    data = memoryview(data)
    if data[:len(PACKED_XOR)] == PACKED_XOR:
        for start, position, length, bit in packed_spans(data, size):
            yield start, _BIT_VALUES[bit] if bit >= 0 else data[position:position + length]
    else:
        for start, position, length in _run_spans(data, size):
            yield start, data[position:position + length]


def _build_xor_index(data, size):
    index = bytearray()
    tensor_end = 0
    if data.startswith(PACKED_XOR):
        encoded_end = len(PACKED_XOR)
        ends = ((payload if bit >= 0 else payload + length, start + length)
                for start, payload, length, bit in packed_spans(data, size))
    else:
        encoded_end = 0
        ends = ((payload + length, start + length) for start, payload, length in _run_spans(data, size))
    for number, ends_after_run in enumerate(ends):
        if number and number % XOR_RUNS_PER_GROUP == 0:
            index.extend(_XOR_RESTART.pack(encoded_end, tensor_end))
        encoded_end, tensor_end = ends_after_run
    return bytes(index)


def sparse_breaks(offsets):
    return np.flatnonzero(np.diff(offsets) > 3) + 1


def sparse_runs(offsets, values):
    """Write runs from sorted nonzero XOR byte locations."""
    starts = [0, *sparse_breaks(offsets).tolist()]
    for left, right in zip(starts, [*starts[1:], len(offsets)], strict=True):
        if right == left:
            continue
        begin = int(offsets[left])
        if right - left == 1:
            yield begin, bytes((values[left],))
        else:
            chunk = np.zeros(int(offsets[right - 1]) - begin + 1, dtype=np.uint8)
            chunk[offsets[left:right] - begin] = values[left:right]
            yield begin, chunk.tobytes()


_VARINT_LIMITS = np.array([1 << shift for shift in range(7, 64, 7)], dtype=np.uint64)
_BIT_TAGS = np.array([value.bit_length() - 1 if value.bit_count() == 1 else 8
                      for value in range(256)], dtype=np.uint64)


def _varint_width(values):
    return 1 + np.searchsorted(_VARINT_LIMITS, values, side="right")


def _scatter_varints(output, positions, values, widths):
    for byte in range(int(widths.max(initial=0))):
        used = widths > byte
        previous = ((values[used] >> (7 * byte)) & 127).astype(np.uint8)
        output[positions[used] + byte] = previous | np.where(widths[used] > byte + 1, 128, 0)


def pack_sparse_explicit(offsets, values):
    """Encode sorted nonzero XOR bytes directly into packed runs."""
    if len(offsets) < 32 or int(offsets[-1]) >= 1 << 60:
        return pack_explicit_runs(sparse_runs(offsets, values))
    breaks = sparse_breaks(offsets)
    starts = np.r_[0, breaks]
    stops = np.r_[breaks, len(offsets)]
    locations = offsets[starts]
    ends = offsets[stops - 1] + 1
    lengths = ends - locations
    gaps = (locations - np.r_[0, ends[:-1]]).astype(np.uint64)
    multiple = lengths > 1
    tags = np.where(multiple, np.uint64(9), _BIT_TAGS[values[starts]])
    tokens = (gaps << 4) | tags
    token_widths = _varint_width(tokens)
    length_widths = np.where(multiple, _varint_width(lengths.astype(np.uint64)), 0)
    body_widths = np.where(tags < 8, 0, lengths)
    sizes = token_widths + length_widths + body_widths
    positions = np.cumsum(sizes) - sizes + len(PACKED_XOR)
    data = np.zeros(int(positions[-1] + sizes[-1]), dtype=np.uint8)
    data[:len(PACKED_XOR)] = np.frombuffer(PACKED_XOR, dtype=np.uint8)
    _scatter_varints(data, positions, tokens, token_widths)
    lengths_start = positions + token_widths
    if multiple.any():
        _scatter_varints(data, lengths_start[multiple], lengths[multiple].astype(np.uint64), length_widths[multiple])
    groups = np.repeat(np.arange(len(starts)), stops - starts)
    stored = body_widths[groups] != 0
    if stored.any():
        groups = groups[stored]
        payload = lengths_start + length_widths
        data[payload[groups] + offsets[stored] - locations[groups]] = values[stored]
    return data.tobytes()


@dataclass(frozen=True)
class TensorMask:
    dtype: str
    shape: tuple[int, ...]
    size: int
    sha256: bytes
    xor: bytes
    patterns: tuple[Pattern | FieldPattern, ...] = ()

    @cached_property
    def xor_index(self):
        return _build_xor_index(self.xor, self.size)

def mask_runs(mask):
    """Yield the effective XOR, expanding recipes in chunks of whole packed tiles."""
    explicit = iter(runs(mask.xor, mask.size))
    if not mask.patterns:
        yield from explicit
        return
    tile_bytes = 2 * mask.shape[-1]
    chunk_tiles = max(1, _PATTERN_CHUNK_BYTES // tile_bytes)
    total_tiles = mask.size // tile_bytes
    correction = next(explicit, None)
    for first in range(0, total_tiles, chunk_tiles):
        begin = first * tile_bytes
        tiles = np.arange(first, min(first + chunk_tiles, total_tiles), dtype=np.int64)
        data = pattern_bytes(mask.shape, mask.patterns, tiles).reshape(-1)
        end = begin + len(data)
        while correction is not None and correction[0] < end:
            offset, values = correction
            start = max(begin, offset)
            stop = min(end, offset + len(values))
            data[start - begin:stop - begin] ^= np.frombuffer(values[start - offset:stop - offset], dtype=np.uint8)
            if stop < offset + len(values):
                break
            correction = next(explicit, None)
        if data.any():
            yield begin, memoryview(data)


def decode(data):
    from io import BytesIO

    stream = BytesIO(data)
    try:
        document = _cbor().load(stream)
    except (ValueError, EOFError) as exc:
        raise ValueError("Invalid BLoRA CBOR document") from exc
    if (
        stream.read(1) or not isinstance(document, dict) or document.get("format") != FORMAT
        or type(document.get("version")) is not int or document["version"] not in (1, _WINDOW_VERSION,
                                                                                 _FIELD_VERSION, _INDEX_VERSION,
                                                                                 _PACKED_VERSION,
                                                                                 _SHARED_NOISE_VERSION, VERSION)
        or not isinstance(document.get("tensors"), dict)
    ):
        raise ValueError("Unsupported BLoRA mask format or version")
    tables, shared_recipes, models = (), [], ()
    predictive = document["version"] == VERSION
    if document["version"] >= _SHARED_NOISE_VERSION:
        from .shared_noise import read_tables

        if "noise_motifs" in document:
            tables = read_tables(document["noise_motifs"])
        shared_recipes = document.get("noise_recipes", [])
        if not isinstance(shared_recipes, list) or not all(isinstance(recipe, list) for recipe in shared_recipes):
            raise ValueError("Invalid shared seeded recipe table")
        if predictive and "noise_frequencies" in document:
            from .noise_entropy import read_models

            models = read_models(document["noise_frequencies"], 1 + sum(map(len, tables)))
    entries = {}
    for key, value in document["tensors"].items():
        try:
            if not isinstance(value, dict):
                raise ValueError("Invalid tensor metadata")
            value = value.copy()
            patterned = "patterns" in value
            recipe = value.pop("patterns", None)
            indexed = "xor_index" in value
            index = value.pop("xor_index", b"")
            noise_encoded = "noise_xor" in value
            if noise_encoded:
                from .shared_noise import unpack_noise

                if (document["version"] < _SHARED_NOISE_VERSION or "xor" in value or indexed
                        or value.get("dtype") not in {"I16", "U16"} or type(value.get("size")) is not int
                        or not 0 < value["size"] < 1 << 63 or value["size"] % 2):
                    raise ValueError("Invalid shared XOR tensor metadata")
                offsets, bits = unpack_noise(value.pop("noise_xor"), tables, value["size"], models, predictive)
                value["xor"] = pack_sparse_explicit(offsets, bits)
            if indexed and (document["version"] < _INDEX_VERSION or not isinstance(index, bytes) or not index):
                raise ValueError("Invalid XOR restart index")
            if patterned and document["version"] == 1:
                raise ValueError("XOR patterns require BLoRA version 2")
            entry = TensorMask(**value)
            if (
                not isinstance(key, str) or not key or not isinstance(entry.dtype, str) or not entry.dtype
                or not isinstance(entry.shape, list) or any(type(dim) is not int or dim < 0 for dim in entry.shape)
                or type(entry.size) is not int or not 0 <= entry.size < 1 << 64
                or not isinstance(entry.sha256, bytes) or len(entry.sha256) != 32
                or not isinstance(entry.xor, bytes) or not (entry.xor or patterned)
            ):
                raise ValueError("Invalid tensor metadata")
            if document["version"] < _PACKED_VERSION and entry.xor.startswith(PACKED_XOR):
                raise ValueError("Packed XOR runs require BLoRA version 5")
            if patterned and shared_recipes and isinstance(recipe, list):
                resolved = []
                for item in recipe:
                    if type(item) is int:
                        if not 0 <= item < len(shared_recipes):
                            raise ValueError("Invalid shared seeded recipe reference")
                        item = shared_recipes[item]
                    resolved.append(item)
                recipe = resolved
            patterns = (decode_patterns(recipe, entry.dtype, entry.shape, entry.size,
                                        allow_fields=document["version"] >= _FIELD_VERSION) if patterned else ())
            entry = replace(entry, shape=tuple(entry.shape), patterns=patterns)
            if not noise_encoded and document["version"] >= _INDEX_VERSION and index != entry.xor_index:
                raise ValueError("Invalid XOR restart index")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key!r}: {exc}") from exc
        entries[key] = entry
    return entries


def digest(buffer):
    return hashlib.sha256(buffer).digest()
