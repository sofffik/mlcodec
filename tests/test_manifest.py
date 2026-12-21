"""Extended MLCVERS1 metadata, selective reads, and compatibility with old files."""
import hashlib
import json
import struct

import pytest
import torch

import mlcodec_writer as writer
from mlcodec_versions import VersionError, VersionStore


def model():
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.ones(2, 4, dtype=torch.float16))
    m.scale = torch.nn.Parameter(torch.tensor(2., dtype=torch.bfloat16))
    m.bias = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float32))
    m.empty = torch.nn.Parameter(torch.empty(0, 3, dtype=torch.float64))
    m.tied = m.w
    return m.eval()


@pytest.fixture
def archive(tmp_path):
    s = VersionStore(model())
    s.add("w", {"w": torch.full_like(s.model.w, 2.)})
    s.add("scale", {"scale": torch.tensor(3.)})
    s.add_pair("w", "scale")
    path = tmp_path / "partial.mlcv"
    s.save(path, include_pairs=True)
    return path


@pytest.mark.parametrize("mapped", [True, False])
def test_missing_names_and_counts_survive_selection_and_resave(archive, tmp_path, mapped):
    s = VersionStore.load(model(), archive, strict_base=True, names=["w"], mapped=mapped)
    assert s.info("w")["missing"] == 1
    assert s.versions["w"]["missing"] == ["scale"]
    s.use("w", verify=True)
    assert s.model.w is s.model.tied and s.model.scale.item() == 2.
    s.use(None)
    copy = tmp_path / "selected.mlcv"
    s.save(copy)
    r = VersionStore.load(model(), copy, strict_base=True)
    assert r.versions["w"]["missing"] == ["scale"]


@pytest.mark.parametrize("change", [
    "shape", "bias", "bias dtype", "missing", "extra", "missing alias", "empty shape",
])
@pytest.mark.parametrize("verify", [True, False])
def test_manifest_required_when_present_even_for_base_only(archive, change, verify):
    m = model()
    if change == "shape":
        m.w.data = m.w.data.view(4, 2)
    elif change == "bias":
        m.bias.data.fill_(100.)
    elif change == "bias dtype":
        m.bias.data = m.bias.data.double()
    elif change == "missing":
        del m.bias
    elif change == "extra":
        m.new = torch.nn.Parameter(torch.ones(()))
    elif change == "missing alias":
        del m.tied
    elif change == "empty shape":
        m.empty.data = m.empty.data.view(3, 0)
    with pytest.raises(VersionError, match="manifest"):
        VersionStore.load(m, archive, verify=verify, names=[])


def test_extra_digest_uses_exact_bytes_and_bounded_logical_order(tmp_path, monkeypatch):
    original = writer._tensor_chunks
    monkeypatch.setattr(writer, "_CHUNK_BYTES", 16)
    chunks = []

    def inspect(t):
        for part in original(t):
            chunks.append(part.nbytes)
            yield part

    monkeypatch.setattr(writer, "_tensor_chunks", inspect)
    m = model()
    m.bias.data = torch.arange(105.).view(15, 7).t()
    m.bias.data[0, 1] = float("nan")
    m.scalar = torch.nn.Parameter(torch.tensor(-0., dtype=torch.float64))
    path = tmp_path / "empty.mlcv"
    VersionStore(m).save(path)
    assert max(chunks) <= 16
    m.bias.data = m.bias.data.contiguous()
    VersionStore.load(m, path, strict_base=True)
    m.scalar.data.zero_()  # a different bit pattern for zero
    with pytest.raises(VersionError, match="manifest"):
        VersionStore.load(m, path)


def test_legacy_compatibility_and_strict_opt_in(tmp_path, archive):
    s = VersionStore.load(model(), archive, strict_base=True)
    path = tmp_path / "old.mlcv"
    s.save(path, legacy=True, include_pairs=True)
    new, old = archive.read_bytes(), path.read_bytes()
    n, m = (struct.unpack_from("<I", raw, 8)[0] for raw in (new, old))
    assert new[20 + n:] == old[20 + m:]
    assert "base_manifest" not in json.loads(old[12:12 + m])
    legacy = VersionStore.load(model(), path)
    assert legacy.info("w")["missing"] == 0
    legacy.use("w", verify=True)
    legacy.use("scale", verify=True)
    assert legacy.cache_info()["pair_switches"] == 1
    with pytest.raises(VersionError, match="strict_base"):
        VersionStore.load(model(), path, strict_base=True, verify=False)


@pytest.mark.parametrize("bad", [None, 0, "yes", 1])
def test_boolean_options_only(archive, bad):
    with pytest.raises(VersionError, match="strict_base"):
        VersionStore.load(model(), archive, strict_base=bad)
    with pytest.raises(VersionError, match="legacy"):
        VersionStore(model()).save(archive, legacy=bad)


@pytest.mark.parametrize("field, value", [
    ("manifest", None), ("dimension", True), ("missing", None), ("missing", {}),
    ("missing", ["bias"]), ("missing", ["scale", "scale"]), ("missing", [["scale"]]),
])
def test_invalid_metadata_rejected_even_for_unselected_versions(archive, field, value):
    data = archive.read_bytes()
    n = struct.unpack_from("<I", data, 8)[0]
    head = json.loads(data[12:12 + n])
    if field == "manifest":
        head["base_manifest"] = value
    elif field == "dimension":
        head["base_manifest"]["shapes"]["bias"] = [value]
    else:
        head["versions"][0]["missing"] = value
    h = json.dumps(head).encode()
    archive.write_bytes(data[:8] + struct.pack("<I", len(h)) + h +
                        hashlib.blake2b(h, digest_size=8).digest() + data[20 + n:])
    with pytest.raises(VersionError, match="manifest|missing parameter"):
        VersionStore.load(model(), archive, names=["scale"], verify=False)
