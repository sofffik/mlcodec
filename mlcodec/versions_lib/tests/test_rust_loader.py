"""Lifecycle, integrity and CPU/Rust parity of the mapped MLCVERS1 reader."""
import hashlib
import json
import struct

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import mlcodec_loader as reader
from mlcodec_versions import VersionError, VersionStore


def model():
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.arange(4099, dtype=torch.float32).to(torch.float16))
    m.bias = torch.nn.Parameter(torch.zeros(3))
    return m


@pytest.fixture(params=["python", "rust"])
def backend(request):
    if request.param == "rust" and reader._validator("auto") is None:
        pytest.skip("build the optional reader with python rust/build.py")
    return request.param


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "test.mlcv"
    m = model()
    store = VersionStore(m)
    w = m.w.detach().clone()
    w.view(torch.int16)[::17] += 1
    w.view(torch.int16)[::257] -= 129
    store.add("packed", {"w": w, "bias": torch.ones(3)})
    store.add("whole", {"w": -m.w.detach().clone()})
    assert store.info("whole")["ladder"] == "whole"
    store.save(path)
    return path, w


def test_map_lifetime_and_bit_parity(archive, backend, monkeypatch):
    path, expected = archive
    actual = model()
    original = VersionStore._parse
    observed = []

    def inspect(self, v, payload, **kwargs):
        assert isinstance(payload, memoryview) and payload.readonly
        observed.append(payload.obj)
        return original(self, v, payload, **kwargs)

    monkeypatch.setattr(VersionStore, "_parse", inspect)
    store = VersionStore.load(actual, path, loader=backend)
    assert store.loader_backend == backend
    assert len(observed) == 2 and observed[0] is observed[1] and observed[0].closed
    path.unlink()
    for name, target in (("packed", expected), ("whole", -model().w), (None, model().w)):
        store.use(name, verify=True)
        assert torch.equal(actual.w.view(torch.int16), target.view(torch.int16))
        assert actual.bias.tolist() == [float(name == "packed")] * 3


def test_explicit_mode_and_fallback(archive, tmp_path, monkeypatch):
    path, _ = archive
    monkeypatch.setattr(reader, "__file__", str(tmp_path / "mlcodec_loader.py"))
    monkeypatch.delenv("MLCODEC_VERSIONS_RUST_LIB", raising=False)
    assert VersionStore.load(model(), path).loader_backend == "python"
    with pytest.raises(VersionError, match="optional Rust"):
        VersionStore.load(model(), path, loader="rust")
    with pytest.raises(VersionError, match="loader"):
        VersionStore.load(model(), path, loader="unknown")
    monkeypatch.setenv("MLCODEC_VERSIONS_RUST_LIB", "relative-path.dll")
    with pytest.raises(VersionError, match="absolute"):
        VersionStore.load(model(), path)
    assert VersionStore.load(model(), path, loader="python").loader_backend == "python"


@pytest.mark.parametrize("damage", ["truncated", "extra", "digest", "offset", "shape", "size"])
def test_reject_bad_files_without_gpu_or_optional_verification(archive, backend, damage):
    path, _ = archive
    buf = bytearray(path.read_bytes())
    size = struct.unpack_from("<I", buf, 8)[0]
    if damage == "truncated":
        buf.pop()
    elif damage == "extra":
        buf.extend(b"trailing")
    elif damage == "digest":
        buf[-1] ^= 1
    else:
        # Structural checks have to work even with internally consistent digests.
        header = json.loads(buf[12:12 + size])
        payload = buf[20 + size:]
        record = header["versions"][0]
        if damage == "offset":
            payload[record["levels"][0][2]] = 1
            record["digest"] = hashlib.blake2b(payload[:record["bytes"]], digest_size=16).hexdigest()
        elif damage == "shape":
            record["other"][0][2] = [1, 3]
        else:
            record["levels"][0][1] = -1
        raw = json.dumps(header).encode()
        buf = b"MLCVERS1" + struct.pack("<I", len(raw)) + raw
        buf += hashlib.blake2b(raw, digest_size=8).digest() + payload
    path.write_bytes(buf)
    with pytest.raises(VersionError):
        VersionStore.load(model(), path, verify=False, loader=backend)


def test_packed_counts_against_reference():
    validate = reader._validator("auto")
    if validate is None:
        pytest.skip("requires Rust reader")
    import mlcodec_versions as v

    rng = np.random.default_rng(90)
    for width in (1, 2, 4, 8):
        for length in (0, 1, 1023, 1024, 1025, 17005):
            d = rng.integers(-130, 130, size=length, dtype=np.int16)
            codes, offsets, escapes = v._pack_level(d, width)
            assert validate(codes, offsets, length, width) == len(escapes)
            if len(offsets):
                offsets[-1] = -1
                with pytest.raises(VersionError):
                    validate(codes, offsets, length, width)


def test_bounded_cache_after_mapping_closes(archive, backend):
    path, expected = archive
    m = model()
    budget = m.w.numel() * m.w.element_size()
    store = VersionStore.load(m, path, loader=backend, verify=False, cache_bytes=budget)
    path.unlink()
    assert store.cache_info()["resident_bytes"] == 0
    for name in ("packed", "whole", "packed"):
        store.use(name, verify=True)
        assert store.cache_info()["resident_bytes"] <= budget
    assert torch.equal(m.w.view(torch.int16), expected.view(torch.int16))
    assert store.cache_info()["evictions"] >= 2
