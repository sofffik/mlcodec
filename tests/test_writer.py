"""Streaming and failure behavior of the MLCVERS1 writer."""
import hashlib
import json
import os
import stat
import struct

import pytest
import torch

import mlcodec_writer as writer
from mlcodec_versions import VersionError, VersionStore


def _model():
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.zeros(4099, dtype=torch.float16))
    model.bias = torch.nn.Parameter(torch.zeros(11, 19).t())
    model.scale = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    return model


def _store():
    store = VersionStore(_model())
    light = torch.zeros_like(store.model.w)
    light.view(torch.int16)[::71] = 1
    light[-1] = -1
    bias = torch.arange(209).float().view(11, 19).t()
    bias[0, 0] = -0.0
    store.add("лёгкая", {"w": light, "bias": bias, "scale": torch.tensor(1.0)})
    store.add(2, {"w": torch.ones_like(light)})
    store.add("same", {})
    store.add_pair("лёгкая", 2)
    store.add_pair(2, "same", exclusive=False)
    return store


def _legacy_bytes(store):
    """Independent reference for the original header order and concatenation."""
    layout = [[key, n, str(p.dtype).split(".")[-1]] for key, p, _, n in store._layout]
    head = dict(format=1, n=store.n, layout=layout, base_check=list(store.base_check), versions=[])
    payloads = []
    for name, rec in store.versions.items():
        levels, parts, other = [], [], []
        for width, n, codes, offsets in rec["levels"]:
            parts.extend([codes.tobytes(), offsets.tobytes()])
            levels.append([width, n, codes.size, offsets.size])
        parts.append(rec["top"].tobytes())
        for key, tensor in rec["other"].items():
            raw = tensor.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes()
            parts.append(raw)
            other.append([key, str(tensor.dtype).split(".")[-1], list(tensor.shape), len(raw)])
        payload = b"".join(parts)
        payloads.append(payload)
        head["versions"].append(dict(name=name, ladder=rec["ladder"], check=list(rec["check"]),
                                     levels=levels, top=rec["top"].size, other=other, bytes=len(payload),
                                     digest=hashlib.blake2b(payload, digest_size=16).hexdigest()))
    h = json.dumps(head, separators=(",", ":")).encode()
    return (b"MLCVERS1" + struct.pack("<I", len(h)) + h +
            hashlib.blake2b(h, digest_size=8).digest() + b"".join(payloads))


@pytest.mark.parametrize("empty", [True, False])
def test_legacy_bytes_and_load(tmp_path, monkeypatch, empty):
    monkeypatch.setattr(writer, "_CHUNK_BYTES", 32)
    store = VersionStore(_model()) if empty else _store()
    path = tmp_path / "версии.mlcv"
    path.write_bytes(b"old content" * 2048)
    path.chmod(0o640)
    store.save(path, legacy=True)
    assert path.read_bytes() == _legacy_bytes(store)
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
    restored = VersionStore.load(_model(), path, loader="python")
    assert not restored._pairs
    for name in [*store.versions, None]:
        store.use(name)
        restored.use(name)
        for left, right in zip(store.model.parameters(), restored.model.parameters()):
            assert torch.equal(left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8))


@pytest.mark.parametrize("mapped", [False, True])
def test_opt_in_pairs_append_payloads(tmp_path, mapped):
    store = _store()
    path = tmp_path / "pairs.mlcv"
    store.save(path, include_pairs=True)
    data = path.read_bytes()
    end = 12 + struct.unpack_from("<I", data, 8)[0]
    head = json.loads(data[12:end])
    assert hashlib.blake2b(data[12:end], digest_size=8).digest() == data[end:end + 8]
    start = end + 8
    assert len(head["pairs"]) == len(store._pairs) == 2
    for version in head["versions"]:
        start += version["bytes"]
    for entry, rec in zip(head["pairs"], store._pairs.values()):
        parts = [buf.tobytes() for _, _, c, o in rec["levels"] for buf in (c, o)]
        payload = b"".join(parts + [rec["top"].tobytes()])
        assert entry == dict(path=list(rec["path"]), exclusive=rec["exclusive"],
                             ladder=rec["ladder"], other=[], top=rec["top"].size,
                             levels=[[w, n, c.size, o.size] for w, n, c, o in rec["levels"]],
                             bytes=len(payload), digest=hashlib.blake2b(payload, digest_size=16).hexdigest())
        assert data[start:start + entry["bytes"]] == payload
        start += entry["bytes"]
    assert start == len(data)
    restored = VersionStore.load(_model(), path, mapped=mapped, loader="python")
    for name in ("лёгкая", 2, "same", 2, "лёгкая", None):
        restored.use(name, verify=True)
    assert restored.cache_info()["pair_switches"] == 4
    copy = tmp_path / "again.mlcv"
    restored.save(copy, include_pairs=True)
    assert copy.read_bytes() == data


@pytest.mark.parametrize("fail_at", ["payload", "fsync", "replace"])
def test_failed_save_preserves_destination(tmp_path, monkeypatch, fail_at):
    store = _store()
    path = tmp_path / "existing.mlcv"
    writer.save_versions(store, path)
    original = path.read_bytes()

    def fail(*args):
        assert path.read_bytes() == original
        raise OSError("simulated disk failure")

    if fail_at == "payload":
        write_payload = writer._write_payload

        def fail_after_write(*args):
            write_payload(*args)
            fail()

        monkeypatch.setattr(writer, "_write_payload", fail_after_write)
    else:
        monkeypatch.setattr(writer.os, fail_at, fail)
    with pytest.raises(OSError, match="simulated"):
        writer.save_versions(store, path, include_pairs=True)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original


def test_active_version_refused_before_io(tmp_path):
    store = _store()
    store.use(2)
    with pytest.raises(VersionError, match="base"):
        writer.save_versions(store, tmp_path / "new.mlcv", include_pairs=True)
    assert not list(tmp_path.iterdir())
    assert store.current == 2


def test_payload_writes_are_bounded_views(monkeypatch):
    store = _store()
    rec = store.versions["лёгкая"]
    assert not rec["other"]["bias"].is_contiguous()
    monkeypatch.setattr(writer, "_CHUNK_BYTES", 32)

    class Sink:
        position = 0

        def tell(self):
            return self.position

        def write(self, chunk):
            assert isinstance(chunk, memoryview) and 0 < len(chunk) <= 32
            if self.position == 0:
                assert chunk.obj is rec["levels"][0][2]
            self.position += len(chunk)
            return len(chunk)

    sink = Sink()
    meta = writer._metadata(rec)
    writer._write_payload(sink, rec, meta)
    assert sink.position == meta["bytes"]
    assert all(a.nbytes <= 32 for a in writer._tensor_chunks(rec["other"]["bias"]))


@pytest.mark.parametrize("value", [0, 1, None, "yes"])
def test_sparse_flag_requires_boolean(tmp_path, value):
    with pytest.raises(VersionError, match="sparse_file"):
        writer.save_versions(VersionStore(_model()), tmp_path / "new.mlcv", sparse_file=value)
    assert not list(tmp_path.iterdir())


def test_sparse_stream_skips_only_long_zero_runs(tmp_path):
    block = writer._HOLE_BYTES
    data = bytearray(9 * block + 21)
    data[2 * block] = 255
    data[4 * block - 1] = 1
    data[6 * block + 1] = 127
    path = tmp_path / "ranges"
    gaps = []
    with path.open("wb") as f:
        class Sink:
            write = f.write

            def seek(self, length, whence):
                assert whence == os.SEEK_CUR
                gaps.append((f.tell(), length))
                return f.seek(length, whence)

        writer._write_sparse(Sink(), memoryview(data))
        f.truncate(f.tell())
    assert gaps == [(0, 2 * block), (4 * block, 2 * block), (7 * block, 2 * block + 21)]
    assert path.read_bytes() == data


@pytest.mark.parametrize("kind", ["empty", "pairs", "trailing"])
def test_sparse_file_is_byte_identical_and_loadable(tmp_path, monkeypatch, kind):
    # Exercise many seams between chunks, packed streams and pair records.
    monkeypatch.setattr(writer, "_CHUNK_BYTES", 256)
    monkeypatch.setattr(writer, "_HOLE_BYTES", 64)
    store = _store() if kind == "pairs" else VersionStore(_model())
    if kind == "trailing":
        # The final payload ends in a zero offset table and has no literals.
        store.add("same", {})
        monkeypatch.setattr(writer, "_HOLE_BYTES", 16)
    expected, actual = tmp_path / "plain.mlcv", tmp_path / "sparse.mlcv"
    include_pairs = kind == "pairs"
    store.save(expected, include_pairs=include_pairs)
    actual.write_bytes(b"previous file" * 4096)
    store.save(actual, include_pairs=include_pairs, sparse_file=True)
    assert actual.read_bytes() == expected.read_bytes()
    restored = VersionStore.load(_model(), actual, loader="python", mapped=True)
    assert list(restored.versions) == list(store.versions)
    assert list(restored._pairs) == list(store._pairs)
    for name in [*store.versions, None]:
        restored.use(name, verify=True)
