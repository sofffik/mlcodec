"""File-backed packed streams and opt-in persistence of direct pairs."""
import gc
import hashlib
import json
import mmap
import struct
import weakref

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import mlcodec_loader as reader
from mlcodec_versions import VersionError, VersionStore


def state(name):
    w = torch.ones(4103, dtype=torch.float16)  # ragged blocks and unaligned offsets
    bias = torch.zeros(3)
    if name == "whole":
        w.neg_()
    elif name is not None:
        i = "abc".index(name)
        w.view(torch.int16)[i:4096:16] += 1  # leave the last block unchanged
        w[i] = i + 2
        if name != "c":
            bias[:] = torch.tensor([-0.0, i + 1, -i - 1])
    return {"w": w, "bias": bias}


def model():
    m = torch.nn.Module()
    for k, t in state(None).items():
        m.register_parameter(k, torch.nn.Parameter(t))
    return m.eval()


def check(m, name):
    for k, t in state(name).items():
        assert torch.equal(getattr(m, k).view(torch.uint8), t.view(torch.uint8))


@pytest.fixture(params=["python", "rust"])
def backend(request):
    if request.param == "rust" and reader._validator("auto") is None:
        pytest.skip("optional Rust reader not built")
    return request.param


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "pairs.mlcv"
    store = VersionStore(model())
    for name in "abc":
        store.add(name, state(name), verify=False)
    store.add_pair("a", "b", sparse=True)
    assert store.pair_info()[0]["indexed_cuda"]
    store.add_pair("b", "c", exclusive=False)
    store.save(path, include_pairs=True)
    return path


def split_archive(path):
    raw = path.read_bytes()
    length = struct.unpack_from("<I", raw, 8)[0]
    return json.loads(raw[12:12 + length]), bytearray(raw[20 + length:])


def backing(array):
    obj = array
    while isinstance(obj, (np.ndarray, memoryview)):
        obj = obj.base if isinstance(obj, np.ndarray) else obj.obj
    assert isinstance(obj, mmap.mmap) and not obj.closed
    return obj


def test_legacy_archive_is_private_and_lives_until_last_view(tmp_path, backend):
    path = tmp_path / "legacy.mlcv"
    host = VersionStore(model())
    for name in ("a", "whole"):
        host.add(name, state(name))
    assert host.info("whole")["ladder"] == "whole"
    host.add_pair("a", "whole")
    host.save(path, legacy=True)
    assert "pairs" not in split_archive(path)[0]
    saved = path.read_bytes()
    store = VersionStore.load(model(), path, mapped=True, loader=backend)
    assert store.loader_backend == backend
    assert store.cache_info()["packed_bytes"] == store.memory_bytes()
    codes = store.versions["whole"]["levels"][0][2]
    owner = weakref.ref(backing(codes))
    assert backing(store.versions["a"]["levels"][0][2]) is owner()
    # ACCESS_COPY allows writable PyTorch views without modifying the archive.
    codes[0] ^= 1
    assert path.read_bytes() == saved
    codes[0] ^= 1
    replica = store.copy_to("cpu")
    del store
    gc.collect()
    for name in ("whole", "a", None):
        replica.use(name, verify=True)
        check(replica.model, name)
    del replica
    gc.collect()
    assert backing(codes) is owner()
    del codes
    gc.collect()
    assert owner() is None


@pytest.mark.parametrize("mapped", [False, True])
def test_pairs_round_trip_and_return_to_base(archive, backend, mapped):
    head, _ = split_archive(archive)
    assert [(p["path"], p["exclusive"]) for p in head["pairs"]] == [
        (["a", "b"], True), (["b", "c"], False)]
    transient = {"runs", "index", "changed_blocks", "sparse"}
    assert all(p["other"] == [] and transient.isdisjoint(p) for p in head["pairs"])
    store = VersionStore.load(model(), archive, loader=backend, mapped=mapped)
    assert store.current is None and store.mapped is mapped
    assert not any(p["indexed_cuda"] or p["sparse_cpu"] for p in store.pair_info())
    check(store.model, None)
    info = store.cache_info()
    assert info["packed_bytes"] == store.memory_bytes() + sum(p["bytes"] for p in head["pairs"])
    if mapped:
        owner = backing(store.versions["a"]["levels"][0][2])
        for pair in store._pairs.values():
            for _, _, codes, offsets in pair["levels"]:
                assert backing(codes) is owner
                assert backing(offsets) is owner
            assert backing(pair["top"]) is owner
    store.prepare_pair("b", "a")
    check(store.model, "b")
    assert store.cache_info()["resident_versions"] == ["c"]
    for name in ("a", "b", "c", "b", None):
        store.use(name, verify=True)
        check(store.model, name)
    assert store.cache_info()["pair_switches"] == info["pair_switches"] + 4
    assert store.cache_info()["resident_pairs"] == [("b", "c")]


def test_mapped_pair_eviction_copy_and_fp32_rollback(archive, backend):
    # One direct pair fits, or one ordinary stream, but never both endpoints.
    limit = split_archive(archive)[0]["pairs"][0]["bytes"]
    store = VersionStore.load(model(), archive, loader=backend, mapped=True,
                              cache_bytes=limit, verify=False)
    assert store.cache_info()["resident_bytes"] == 0
    store.prepare_pair("a", "b")
    assert store.cache_info()["resident_bytes"] == limit
    replica = store.copy_to("cpu")
    del store
    gc.collect()
    for name in ("b", "c", "a", "b"):
        replica.use(name, verify=True)
        check(replica.model, name)
        assert replica.cache_info()["resident_bytes"] <= limit
    assert replica.cache_info()["via_base"] == 1
    assert replica.cache_info()["resident_pairs"] == [("a", "b")]
    replica.versions["a"]["check"] = (-1, -1)
    with pytest.raises(VersionError, match="checksum mismatch"):
        replica.use("a", verify=True)
    assert replica.current is None and not replica.cache_info()["resident_pairs"]
    check(replica.model, None)


@pytest.mark.parametrize("damage", [
    "truncated", "digest", "offset", "same", "unknown", "duplicate", "flag", "extra", "levels",
    "wrong_endpoints", "wrong_literals",
])
def test_reject_invalid_pairs_even_with_recomputed_header(archive, damage):
    head, data = split_archive(archive)
    pair = head["pairs"][0]
    start = sum(v["bytes"] for v in head["versions"])
    end = start + pair["bytes"]
    if damage == "truncated":
        data.pop()
    elif damage == "digest":
        data[start] ^= 1
    elif damage == "same":
        pair["path"] = ["b", "b"]
    elif damage == "unknown":
        pair["path"] = ["a", "absent"]
    elif damage == "duplicate":
        head["pairs"][1]["path"] = ["b", "a"]
    elif damage == "flag":
        pair["exclusive"] = "false"
    elif damage == "extra":
        pair["other"] = head["versions"][0]["other"]
        # Well-sized FP32 copies are allowed for versions, never for pairs.
        size = pair["other"][0][3]
        data[end:end] = bytes(size)
        pair["bytes"] += size
        pair["digest"] = hashlib.blake2b(data[start:end + size], digest_size=16).hexdigest()
    elif damage == "levels":
        pair["levels"][0][1] -= 1
    elif damage == "wrong_endpoints":
        pair["path"] = ["a", "c"]
    else:
        # Recompute the digest to isolate structural and endpoint validation.
        pos = start + pair["levels"][0][2] if damage == "offset" else end - 1
        data[pos] ^= 1
        pair["digest"] = hashlib.blake2b(data[start:end], digest_size=16).hexdigest()
    raw = json.dumps(head).encode()
    archive.write_bytes(b"MLCVERS1" + struct.pack("<I", len(raw)) + raw
                        + hashlib.blake2b(raw, digest_size=8).digest() + data)
    m = model()
    verify = damage in ("wrong_endpoints", "wrong_literals")
    with pytest.raises(VersionError, match="endpoints" if verify else None):
        VersionStore.load(m, archive, loader="python", mapped=True, verify=verify)
    check(m, None)
