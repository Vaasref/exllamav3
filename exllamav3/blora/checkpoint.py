"""Read and patch SafeTensors payloads without decoding their tensor dtypes."""

import hashlib
import json
import mmap
import os
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .format import decode, digest, mask_runs


_CHUNK = 8 << 20
_MAX_HEADER = 100_000_000


@dataclass(frozen=True)
class TensorSource:
    file: Path
    offset: int
    dtype: str
    shape: tuple[int, ...]
    size: int

    def digest(self):
        digest = hashlib.sha256()
        with self.file.open("rb") as file:
            file.seek(self.offset)
            remaining = self.size
            while remaining:
                data = file.read(min(remaining, _CHUNK))
                if not data:
                    raise ValueError(f"{self.file}: truncated tensor payload")
                digest.update(data)
                remaining -= len(data)
        return digest.digest()

def _read_shard(file):
    with file.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        length = int.from_bytes(handle.read(8), "little")
        if not 0 < length <= min(_MAX_HEADER, size - 8):
            raise ValueError(f"{file}: invalid SafeTensors header length")
        header = json.loads(handle.read(length), object_pairs_hook=_unique)
    if not isinstance(header, dict):
        raise ValueError(f"{file}: invalid SafeTensors header")
    offset = 8 + length
    entries = {}
    intervals = []
    for key, value in header.items():
        if key == "__metadata__":
            continue
        try:
            begin, end = value["data_offsets"]
            dtype, shape = value["dtype"], value["shape"]
            if (
                type(begin) is not int or type(end) is not int or not 0 <= begin <= end <= size - offset
                or not isinstance(dtype, str) or not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)
            ):
                raise ValueError("Invalid SafeTensors tensor metadata")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{file}, tensor {key}: {exc}") from exc
        entries[key] = TensorSource(file, offset + begin, dtype, tuple(shape), end - begin)
        intervals.append((begin, end))
    cursor = 0
    for begin, end in sorted(intervals):
        if begin != cursor:
            raise ValueError(f"{file}: overlapping or gapped tensor offsets")
        cursor = end
    if cursor != size - offset:
        raise ValueError(f"{file}: unclaimed tensor payload")
    return entries


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate SafeTensors header key {key!r}")
        result[key] = value
    return result


def tensor_sources(directory):
    directory = Path(directory)
    entries = {}
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"{directory}: no SafeTensors shards found")
    for file in shards:
        shard = _read_shard(file)
        duplicate = entries.keys() & shard.keys()
        if duplicate:
            raise ValueError(f"{file}: duplicate tensor {min(duplicate)!r}")
        entries.update(shard)
    return entries


def validate(directory, entries, *, sources=None):
    if sources is None:
        sources = tensor_sources(directory)
    for key, mask in entries.items():
        source = sources.get(key)
        if not source:
            raise ValueError(f"{key}: tensor not found in {directory}")
        for field in ("dtype", "shape", "size"):
            expected, actual = getattr(mask, field), getattr(source, field)
            if expected != actual:
                raise ValueError(f"{key}: expected {field} {expected!r}, found {actual!r}")
        if source.digest() != mask.sha256:
            raise ValueError(f"{key}: source payload SHA-256 does not match the mask")
    return sources


def _patch(directory, masks_by_tensor, sources):
    shards = {}
    for key, masks in masks_by_tensor.items():
        source = sources[key]
        shards.setdefault(source.file.name, []).append((key, source, masks))
    for name, changes in shards.items():
        file = directory / name
        mode = stat.S_IMODE(file.stat().st_mode)
        if not mode & stat.S_IWUSR:
            file.chmod(mode | stat.S_IWUSR)
        try:
            with file.open("r+b") as handle, mmap.mmap(handle.fileno(), 0) as mapped:
                for key, source, masks in changes:
                    with memoryview(mapped)[source.offset:source.offset + source.size] as original:
                        if digest(original) != masks[0].sha256:
                            raise ValueError(f"{key}: copied tensor payload does not match the mask")
                    for mask in masks:
                        for start, values in mask_runs(mask):
                            begin = source.offset + start
                            current = np.frombuffer(mapped, np.uint8, len(values), begin)
                            try:
                                current ^= np.frombuffer(values, np.uint8)
                            finally:
                                del current
                mapped.flush()
                os.fsync(handle.fileno())
        finally:
            if not mode & stat.S_IWUSR:
                file.chmod(mode)


def _is_sidecar(path):
    return path.name.endswith(".blora.cbor") or path.name == "patch.cbor"


def sidecars(model):
    """Find model-local patches without interpreting unrelated files as adapters."""
    return sorted(path for path in Path(model).iterdir() if _is_sidecar(path) and path.is_file())


def resolve_model_source(source, blora=None):
    """Resolve the load path and its temporary view for a directory or a shard."""
    source = Path(source)
    if blora is False:
        return os.fspath(source), None
    shard = source.suffix == ".safetensors" and source.is_file()
    directory = source.parent if shard else source
    if blora is not None:
        paths = (blora,)
    else:
        paths = sidecars(directory) if directory.is_dir() else ()
    if not paths:
        return os.fspath(source), None
    view = open_views(directory, paths, shard=source.name if shard else None)
    if view is None:
        return os.fspath(source), None
    path = Path(view.name) / source.name if shard else Path(view.name)
    return os.fspath(path), view


def open_views(model, paths, *, shard=None):
    """Load patches against the same base checkpoint and XOR their edits."""
    identities, masks_by_tensor = set(), {}
    for path in paths:
        document = Path(path).read_bytes()
        identity = digest(document)
        if identity in identities:
            continue
        try:
            entries = decode(document)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        identities.add(identity)
        for key, mask in entries.items():
            masks = masks_by_tensor.setdefault(key, [])
            if masks:
                base = masks[0]
                if (mask.dtype, mask.shape, mask.size, mask.sha256) != (base.dtype, base.shape, base.size, base.sha256):
                    raise ValueError(f"{path}, {key}: patches target different base tensor payloads")
            masks.append(mask)
    sources = tensor_sources(model)
    if shard is not None:
        missing = masks_by_tensor.keys() - sources.keys()
        if missing:
            raise ValueError(f"{min(missing)}: tensor not found in {model}")
        masks_by_tensor = {key: masks for key, masks in masks_by_tensor.items() if sources[key].file.name == shard}
        if not masks_by_tensor:
            return None
    entries = {key: masks[0] for key, masks in masks_by_tensor.items()}
    validate(model, entries, sources=sources)
    identity = next(iter(identities)) if len(identities) == 1 else digest(b"".join(sorted(identities)))
    return _prepare_view(model, masks_by_tensor, sources, identity, shard=shard)


def _prepare_view(model, masks, sources, identity, *, shard=None):
    model = Path(model).resolve()
    view = TemporaryDirectory(prefix="exllamav3-blora-")
    view.identity = identity
    try:
        directory = Path(view.name)
        affected = {sources[key].file.name for key in masks}
        files = (model / shard,) if shard is not None else model.iterdir()
        for source in files:
            if source.name == ".git" or _is_sidecar(source):
                continue
            destination = directory / source.name
            if source.name in affected:
                shutil.copyfile(source, destination)
            else:
                try:
                    destination.symlink_to(source, target_is_directory=source.is_dir())
                except OSError:
                    if source.is_dir():
                        shutil.copytree(source, destination)
                    else:
                        shutil.copyfile(source, destination)
        _patch(directory, masks, sources)
    except BaseException:
        view.cleanup()
        raise
    return view
