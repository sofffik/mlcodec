"""Compare streamed output with the original in-memory packer and archive reader."""
import gc
import weakref
import numpy as np
import pytest
import torch

import mlcodec_versions as v
from mlcodec_packing import pack_chunks


def model():
    m = torch.nn.Module()
    m.a = torch.nn.Parameter(torch.ones(129, dtype=torch.float16))
    m.b = torch.nn.Parameter(torch.ones(8203, dtype=torch.bfloat16))
    m.skip = torch.nn.Parameter(torch.ones(10, dtype=torch.float16))
    m.bias = torch.nn.Parameter(torch.ones(4))
    return m.eval()


def equal(a, b):
    assert a["ladder"] == b["ladder"]
    for x, y in zip(a["levels"], b["levels"]):
        assert x[:2] == y[:2]
        np.testing.assert_array_equal(x[2], y[2])
        np.testing.assert_array_equal(x[3], y[3])
    np.testing.assert_array_equal(a["top"], b["top"])


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("mode", ["all-zero", "sparse", "dense", "mixed"])
def test_incomplete_blocks_across_levels(monkeypatch, compiled, mode):
    if not compiled:
        monkeypatch.setattr(v, "_native", None)
    monkeypatch.setattr(v, "CH", v.BLK)
    rng = np.random.default_rng(178)
    store = v.VersionStore(model())
    n = store.n
    d = np.zeros(n, np.int16)
    if mode == "sparse":
        d[::71] = -32768
    if mode == "dense":
        d[:] = rng.integers(-32768, 32768, n, dtype=np.int16)
    if mode == "mixed":
        d[:] = rng.choice(np.array([0, 1, -1, 5, -120, 32767], np.int16), n,
                          p=[0.75, 0.1, 0.08, 0.05, 0.015, 0.005])
    counts = {w: int(v._far(d, w).sum()) for w in v._LIM}
    for single in [False, True]:
        slow = store._pack(d.copy(), counts, single_level=single)
        for size in [99, 1025, n]:
            fast = pack_chunks(lambda: (d[i:i + size] for i in range(0, n, size)),
                               n, single_level=single)
            equal(slow, fast)
            np.testing.assert_array_equal(np.concatenate(list(v._host_chunks(fast, n))), d)


@pytest.mark.parametrize("exclusive", [False, True])
def test_streaming_archive_identical(exclusive, tmp_path, monkeypatch):
    monkeypatch.setattr(v, "CH", v.BLK)
    a, b = model(), model()
    a.a.data.view(torch.int16)[::37] += 1
    b.b.data.view(torch.int16)[::17] -= 2
    b.bias.data.zero_()
    for streamed in (False, True):
        s = v.VersionStore(model(), cpu_threads=2)
        for k, state in enumerate([a, b]):
            sd = state.state_dict()
            del sd["skip"]
            assert s.add(k, sd, streaming=streamed)["missing"] == 1
        s.add_pair(0, 1, exclusive=exclusive, streaming=streamed)
        for name, ref in [(0, a), (1, b), (0, a), (None, model())]:
            s.use(name, verify=True)
            for p, q in zip(s.model.parameters(), ref.parameters()):
                assert torch.equal(p.view(torch.uint8), q.view(torch.uint8))
        s.save(tmp_path / str(streamed), include_pairs=True)
    assert (tmp_path / "True").read_bytes() == (tmp_path / "False").read_bytes()


def test_input_must_be_replayable():
    with pytest.raises(v.VersionError, match="incomplete"):
        pack_chunks(lambda: iter([np.ones(2, np.int16)]), 4)
    with pytest.raises(v.VersionError, match="too long"):
        pack_chunks(lambda: iter([np.ones(5, np.int16)]), 4)
    with pytest.raises(v.VersionError, match="int16"):
        pack_chunks(lambda: iter([np.ones(4, np.float16)]), 4)
    calls = iter([torch.ones(129), torch.full((129,), 2.)])
    class Changing:
        def _mlcv_tensors(self):
            return {"a": lambda: next(calls)}
    s = v.VersionStore(model())
    with pytest.raises(v.VersionError, match="changed"):
        s.add("x", Changing(), streaming=True)
    assert s.versions == {} and s.current is None


def test_packer_does_not_retain_payload_without_gc():
    ref = weakref.ref(pack_chunks(lambda: [np.zeros(8192, np.int16)], 8192)["levels"][0][2])
    # CPython should release the packed bytes at once. Other runtimes can collect later.
    import sys
    if sys.implementation.name != "cpython":
        gc.collect()
    assert ref() is None


@pytest.mark.parametrize("mapped", [True, False])
@pytest.mark.parametrize("verify", [True, False])
def test_rebuild_sparse_indices_on_load(mapped, verify, tmp_path, monkeypatch):
    monkeypatch.setattr(v, "CH", 2 * v.BLK)
    def make():
        return torch.nn.Embedding.from_pretrained(torch.ones(256, 1024, dtype=torch.float16))
    s = v.VersionStore(make())
    w = s.model.weight.detach().clone()
    w[1:4] *= -1
    w[-1] *= -1
    s.add("a", {}, streaming=True)
    s.add("b", {"weight": w}, streaming=True)
    s.add_pair("a", "b", streaming=True)
    path = tmp_path / "pair.mlcv"
    s.save(path, include_pairs=True)
    for sparse in ["auto", True, False]:
        r = v.VersionStore.load(make(), path, sparse=sparse, mapped=mapped, verify=verify, cpu_threads=2)
        info, = r.pair_info()
        assert info["sparse_cpu"] == (sparse is not False)
        assert info["indexed_cuda"] == (sparse is True)
        if sparse is not False:
            assert info["changed_blocks"] == 4
            pair = next(iter(r._pairs.values()))
            assert pair["runs"].tolist() == [[1024, 4096], [255 * 1024, 256 * 1024]]
        r.prepare_pair("a", "b")
        r.use("b", verify=True)
        assert torch.equal(r.model.weight, w)
        r.use("a", verify=True)
        assert torch.equal(r.model.weight, s.model.weight)


def test_bad_options():
    for workers in (0, 257, "4", False):
        with pytest.raises(v.VersionError):
            v.VersionStore(model(), cpu_threads=workers)
    with pytest.raises(v.VersionError):
        v.VersionStore(model()).add("a", {}, streaming=1)


def test_stream_strided_layers_in_c_order(monkeypatch):
    monkeypatch.setattr(v, "CH", v.BLK)
    src = torch.arange(3 * 41 * 107, dtype=torch.float32).view(41, 107, 3).permute(2, 1, 0)
    assert not src.is_contiguous()
    tiles = list(v._tensor_tiles(src))
    assert max(t.numel() for _, t in tiles) <= v.BLK
    assert torch.equal(torch.cat([t for _, t in tiles]), src.flatten())
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.ones(src.shape, dtype=torch.float16))
    s = v.VersionStore(m)
    s.add("x", {"w": src}, streaming=True)
    s.use("x")
    assert torch.equal(m.w, src.half())
    with pytest.raises(v.VersionError):
        s.add("y", {}, streaming=1)
    assert s.current == "x"
