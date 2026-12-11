import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from exllamav3.architecture import architectures
from exllamav3.loader.safetensors import SafetensorsCollection
from exllamav3.model.config import Config


pytestmark = pytest.mark.nogpu
cbor2 = pytest.importorskip("cbor2")


def _entry(weights, dtype="U8", **fields):
    return dict(dtype=dtype, shape=list(weights.shape), size=weights.nbytes,
                sha256=hashlib.sha256(weights.numpy()).digest(), **fields)


def _write_patch(path, tensors, *, version=1, **fields):
    data = cbor2.dumps(dict(format="exllamav3-blora", version=version, tensors=tensors, **fields))
    path.write_bytes(data)


@pytest.mark.parametrize(("version", "encoded"), [(1, b"\x02\x01\x08"), (5, b"\x80\x00\x23")])
def test_model_config_loads_blora_mask(tmp_path, monkeypatch, version, encoded):
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"architectures": ["Fixture"]}), encoding="utf-8")
    weights = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
    save_file({"weight": weights}, source / "weights.safetensors")

    def config_class(directory, **kwargs):
        return SimpleNamespace(weights=load_file(Path(directory) / "weights.safetensors")["weight"])

    monkeypatch.setattr(architectures, "get_architectures", lambda: {"Fixture": {"config_class": config_class}})
    mask = tmp_path / "patch.cbor"
    _write_patch(mask, {"weight": _entry(weights, xor=encoded)}, version=version)

    config = Config.from_directory(str(source), blora=mask)
    try:
        assert config.weights.tolist() == [1, 2, 11, 4]
        assert torch.equal(load_file(source / "weights.safetensors")["weight"], weights)
    finally:
        config._blora_view.cleanup()


def test_safetensors_loads_predictive_motifs_and_shared_fields(tmp_path):
    weights = torch.arange(4, dtype=torch.int16).reshape(1, 1, 4)
    save_file({"weight": weights}, tmp_path / "weights.safetensors")
    # One entropy-coded motif at word 2 and a shared field that toggles bit 0 of word 0.
    code = (0x1000800).to_bytes(4, "little")
    entry = _entry(weights, "I16", noise_xor=[1, 0, b"\x04", b"", [0, code], b""], patterns=[0])
    _write_patch(tmp_path / "weights.blora.cbor", {"weight": entry}, version=7,
                 noise_motifs=[b"\x00\x10"], noise_frequencies=[b"\x00\x08\x00\x08"],
                 noise_recipes=[["field", 0, 1, [1, 1], 0, 0, [0, 0], 1]])
    collection = SafetensorsCollection(tmp_path, "python")
    try:
        assert collection.get_tensor("weight").flatten().tolist() == [1, 1, 4098, 3]
        assert torch.equal(load_file(tmp_path / "weights.safetensors")["weight"], weights)
    finally:
        collection.close()


def test_model_config_discovers_and_composes_local_blora_sidecars(tmp_path, monkeypatch):
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"architectures": ["Fixture"]}), encoding="utf-8")
    weights = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
    save_file({"weight": weights}, source / "weights.safetensors")

    def config_class(directory, **kwargs):
        return SimpleNamespace(weights=load_file(Path(directory) / "weights.safetensors")["weight"])

    monkeypatch.setattr(architectures, "get_architectures", lambda: {"Fixture": {"config_class": config_class}})
    first, second = source / "weights.blora.cbor", source / "patch.cbor"
    for path, values in ((first, b"\x01\x02\x03\x04"), (second, b"\x01\x03\x03\x00\x08")):
        _write_patch(path, {"weight": _entry(weights, xor=values)})
    (source / "duplicate.blora.cbor").write_bytes(first.read_bytes())
    (source / "ignored.blora.cbor.gz").write_bytes(b"ignored")
    (source / "unrelated.cbor").write_bytes(b"unrelated data")

    automatic = Config.from_directory(source)
    explicit = Config.from_directory(source, blora=first)
    try:
        assert automatic.weights.tolist() == [1, 2, 7, 12]
        assert explicit.weights.tolist() == [1, 1, 7, 4]
        assert Config.from_directory(source, blora=False).weights.tolist() == weights.tolist()
        assert load_file(source / "weights.safetensors")["weight"].tolist() == weights.tolist()
    finally:
        automatic._blora_view.cleanup()
        explicit._blora_view.cleanup()


@pytest.mark.parametrize("single_shard", [False, True])
def test_safetensors_collection_loads_sidecars_without_model_config(tmp_path, single_shard):
    from exllamav3.blora.checkpoint import sidecars

    shard = tmp_path / "weights.safetensors"
    weights = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
    save_file({"weight": weights}, shard)
    other = tmp_path / "other.safetensors"
    save_file({"other_weight": weights}, other)
    mask = _entry(weights, xor=b"\x01\x02\x03\x04")
    _write_patch(tmp_path / "weights.blora.cbor", {"weight": mask, "other_weight": mask})
    source = shard if single_shard else tmp_path

    patched = SafetensorsCollection(source, "python")
    base = SafetensorsCollection(source, "python", blora=False)
    try:
        assert patched.get_tensor("weight").tolist() == [1, 1, 7, 4]
        assert base.get_tensor("weight").tolist() == weights.tolist()
        assert sidecars(patched._blora_view.name) == []
        assert (Path(patched._blora_view.name) / other.name).exists() == (not single_shard)
        # A collection can close and reopen its handles while its view lives.
        patched.close()
        assert patched.get_tensor("weight").tolist() == [1, 1, 7, 4]
    finally:
        patched.close()
        base.close()
        patched._blora_view.cleanup()
