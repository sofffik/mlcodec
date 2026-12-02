"""Direct test: python tests/test_torch_ckpt.py (torch optional)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec
from mlcodec import torch_ckpt as tc


class Marker:
    def __init__(self, x):
        self.x = x


def _state(seed=0, scale=1.0):
    r = np.random.default_rng(seed)
    return {
        "model": {
            "w": (r.standard_normal((257, 1031)) * 0.02 * scale).astype(np.float32),
            "h": (r.standard_normal(300001) * 0.02 * scale).astype(np.float16),
        },
        "optimizer": {
            "step": 1000,
            "m": [(r.standard_normal(4096) * 0.01 * scale).astype(np.float32) for _ in range(2)],
            "names": ("layer0", "layer1"),
        },
        "config": {"lr": 0.0003, "done": False, "note": "round trip"},
    }


def _bytes(v):
    return mlcodec._as_numpy(v)[0].tobytes()


def _assert_same(a, b):
    ta, oa, sa = tc._flatten(a)
    tb, ob, sb = tc._flatten(b)
    assert sa == sb
    assert oa == ob
    assert set(ta) == set(tb)
    for k in ta:
        assert _bytes(ta[k]) == _bytes(tb[k]), k


def _run():
    old = _state(0)
    new = _state(0, 1.0007)
    with tempfile.TemporaryDirectory() as d:
        p1 = os.path.join(d, "single.fdls")
        p2 = os.path.join(d, "delta.fdls")
        single, _ = tc.torch_save(p1, new)
        delta, _ = tc.torch_save(p2, new, prev=old)
        assert delta < single, (delta, single)
        _assert_same(tc.torch_load(p1), new)
        _assert_same(tc.torch_load(p2, prev=old), new)
        try:
            tc.torch_load(p2)
            raise AssertionError("delta file loaded without prev")
        except ValueError:
            pass
        wrong = _state(1)
        try:
            tc.torch_load(p2, prev=wrong)
            raise AssertionError("delta file loaded with wrong prev")
        except ValueError:
            pass

        w = tc.TorchCheckpointWriter()
        a, b = os.path.join(d, "a.fdls"), os.path.join(d, "b.fdls")
        w.save(a, old)
        w.save(b, new)
        _assert_same(tc.torch_load(b, prev=old), new)

        info = tc.info(p2)
        assert info["version"] == tc.VERSION
        assert info["tensors"] >= 4
        assert info["delta_tensors"] >= 1
        assert info["coded_bytes"] < info["raw_bytes"]
        assert info["metadata_codec"] == "json"

        paths = tc.list_tensors(p2)
        assert paths
        p0 = paths[0]["path"]
        t0 = tc.load_tensor(p2, p0, prev=old)
        assert _bytes(t0) == _bytes(tc._flatten(new)[0][tc._key(p0)])
        try:
            tc.load_tensor(p2, "does.not.exist", prev=old)
            raise AssertionError("missing tensor path did not raise")
        except KeyError:
            pass

        p3 = os.path.join(d, "pickle.fdls")
        custom = {"w": new["model"]["w"], "custom": Marker(7)}
        tc.torch_save(p3, custom, allow_pickle=True)
        assert tc.info(p3)["metadata_codec"] == "pickle"
        try:
            tc.torch_load(p3)
            raise AssertionError("pickle metadata loaded without allow_pickle")
        except ValueError:
            pass
        g3 = tc.torch_load(p3, allow_pickle=True)
        assert g3["custom"].x == 7
        assert _bytes(g3["w"]) == _bytes(custom["w"])

    try:
        import torch
    except ImportError:
        return
    t = {"w": torch.arange(12, dtype=torch.float32).reshape(3, 4),
         "bf": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
         "scalar": torch.tensor(1.5, dtype=torch.float32),
         "bfscalar": torch.tensor(2.0, dtype=torch.bfloat16),
         "step": 7}
    t2 = {"w": t["w"] + 1, "bf": t["bf"], "scalar": torch.tensor(2.5),
          "bfscalar": t["bfscalar"].clone(), "step": 8}
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = os.path.join(d, "t1.fdls"), os.path.join(d, "t2.fdls")
        tc.torch_save(p1, t)
        tc.torch_save(p2, t2, prev=t)
        g1 = tc.torch_load(p1)
        g2 = tc.torch_load(p2, prev=t)
        _assert_same(g1, t)
        _assert_same(g2, t2)
        assert g1["bf"].dtype == torch.bfloat16
        for key in ("scalar", "bfscalar"):
            assert g1[key].shape == t[key].shape == (), (key, g1[key].shape)
            assert _bytes(g1[key]) == _bytes(t[key]), key

        g1m = tc.torch_load(p1, map_location="cpu")
        _assert_same(g1m, t)
        assert isinstance(g1m["w"], torch.Tensor)
        assert g1m["bf"].dtype == torch.bfloat16
        for key in ("scalar", "bfscalar"):
            assert g1m[key].shape == t[key].shape == (), (key, g1m[key].shape)
            assert torch.equal(g1m[key], t[key]), key
        single = tc.load_tensor(p1, ("w",), map_location="cpu")
        assert isinstance(single, torch.Tensor)
        assert torch.equal(single, t["w"])
        try:
            tc.torch_load(p1, map_location="not-a-device")
            raise AssertionError("invalid map_location did not raise")
        except ValueError:
            pass


def test_reference_on_disk():
    """ref_dir=: the reference lives in a raw scratch file; the files written are the same bytes as with the reference in memory."""
    import glob, gc
    import numpy as np
    from mlcodec import torch_ckpt, as_bf16
    r = np.random.default_rng(5)
    def state(k):
        g = np.random.default_rng(100 + k)
        return {"model": {"w": (base_w + k * 1e-4 * g.standard_normal(base_w.shape)).astype(np.float32),
                          "h": as_bf16((base_h.astype(np.int32) + (g.random(base_h.shape) < 0.3 * k)).astype(np.int16)),
                          "i": np.arange(7, dtype=np.int64) + k, "e": np.zeros((0, 3), np.float32), "s": np.float32(k)},
                "opt": [{"v": np.abs(base_w[:1000]) * (0.999 ** k)}, ("tag", k)], "step": k}
    base_w = (r.standard_normal(70000) * 0.02).astype(np.float32); base_h = r.integers(-3000, 3000, 5000).astype(np.int16)
    with tempfile.TemporaryDirectory() as d:
        ref_dir = os.path.join(d, "scratch")
        wm = torch_ckpt.TorchCheckpointWriter(level=1); wd = torch_ckpt.TorchCheckpointWriter(level=1, ref_dir=ref_dir)
        prev = None
        for k in range(4):
            st = state(k) if k < 3 else {"model": {"w": state(3)["model"]["w"][:100]}, "step": 3}      # the last one changes the layout
            pm, pd = os.path.join(d, "m%d.fdls" % k), os.path.join(d, "d%d.fdls" % k)
            wm.save(pm, st); wd.save(pd, st)
            assert open(pm, "rb").read() == open(pd, "rb").read(), "save %d: bytes differ from the in-memory reference" % k
            assert len(glob.glob(os.path.join(ref_dir, "mlcodec-ref-*.raw"))) == 1      # one scratch file, rewritten in place or replaced
            got = torch_ckpt.torch_load(pd, prev=prev if k < 3 else None) if k != 3 else torch_ckpt.torch_load(pd, prev=prev)
            assert np.array_equal(np.asarray(got["model"]["w"]), st["model"]["w"]) and got["step"] == st["step"]
            prev = got
        assert torch_ckpt.info(os.path.join(d, "d1.fdls"))["delta_tensors"] >= 2
        wd.close(); gc.collect()
        assert glob.glob(os.path.join(ref_dir, "mlcodec-ref-*.raw")) == [], "scratch file left behind"
        # a writer that is simply dropped also removes its file
        w2 = torch_ckpt.TorchCheckpointWriter(ref_dir=ref_dir); w2.save(os.path.join(d, "x.fdls"), state(0)); del w2; gc.collect()
        assert glob.glob(os.path.join(ref_dir, "mlcodec-ref-*.raw")) == []


def test_tied_tensors_stored_once():
    """One tensor under two names (tied weights share memory) is stored once and every way of reading gives it back."""
    r = np.random.default_rng(3)
    w = (r.standard_normal((2048, 256)) * 0.02).astype(np.float32)
    raw = w.tobytes()
    obj = {"model": {"embed.weight": w, "lm_head.weight": w}, "bias": np.zeros(256, np.float32)}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tied.fdlc")
        tc.torch_save(p, obj)
        rows = {".".join(str(x) for x in e["path"]): e for e in tc.list_tensors(p)}
        link = rows["model.lm_head.weight"]
        assert link["kind"] == "same", link["kind"]
        assert link["coded_bytes"] == 0
        assert link["same_as"] == ("model", "embed.weight"), link["same_as"]
        assert rows["model.embed.weight"]["kind"] == "fdl4"
        assert os.path.getsize(p) < len(raw), "the tied tensor was stored twice"

        back = tc.torch_load(p)
        for name in ("embed.weight", "lm_head.weight"):
            assert _bytes(back["model"][name]) == raw, name
        assert _bytes(tc.load_tensor(p, ("model", "lm_head.weight"))) == raw, "load_tensor on the linked name"
        a, b = back["model"]["embed.weight"], back["model"]["lm_head.weight"]
        assert np.asarray(a).ctypes.data != np.asarray(b).ctypes.data, "the two names share memory after loading"

        # a link that points at nothing is refused, never silently wrong
        real = tc._read_meta
        meta = real(p)
        for m in meta["tensors"]:
            if m["kind"] == "same":
                m["src"] = "[\"s\",\"gone\"]"
        tc._read_meta = lambda _p, _m=meta: _m
        try:
            for fn in (lambda: tc.torch_load(p), lambda: tc.load_tensor(p, ("model", "lm_head.weight"))):
                try:
                    fn()
                except ValueError:
                    pass
                else:
                    raise AssertionError("a broken link was accepted")
        finally:
            tc._read_meta = real


def test_integer_tensors_are_coded():
    """Integer tensors used to be stored at their full size; every width now goes through the integer coder, exactly."""
    r = np.random.default_rng(5)
    ids = (r.zipf(1.1, 200_000) % 151936)
    obj = {
        "ids64": ids.astype(np.int64),
        "ids32": ids.astype(np.int32),
        "ids16": (ids % 65536).astype(np.uint16),
        "mask": r.integers(0, 2, 200_000, dtype=np.int32),
        "flags": (np.arange(1000) % 7).astype(np.int8),          # one byte: raw before the integer coder
        "pos": np.arange(4096, dtype=np.int64).reshape(1, 4096),
        "tril": np.tril(np.ones((256, 256), dtype=bool)),
        "wide": np.array([-2 ** 63, 2 ** 63 - 1, 0, -1], dtype=np.int64),
        "f64": r.standard_normal(100),                           # float64: neither coder takes it, stays raw
        "scalar": np.array(7, dtype=np.int64),
        "w": (r.standard_normal(10_000) * 0.02).astype(np.float32),
    }
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ints.fdlc")
        tc.torch_save(p, obj)
        rows = {".".join(str(x) for x in e["path"]): e for e in tc.list_tensors(p)}
        for name in ("ids64", "ids32", "ids16", "mask", "flags", "pos", "tril"):
            assert rows[name]["kind"] == "fdli", (name, rows[name]["kind"])
            assert rows[name]["coded_bytes"] < rows[name]["raw_bytes"], name
        # measured bars (lzma on the same tensors: 22.6 / 44.8 / 3.7 % of raw); the position ids and the triangle are structure, not data
        for name, most in (("ids64", 0.215), ("ids32", 0.43), ("mask", 0.035), ("pos", 0.01), ("tril", 0.03), ("flags", 0.40)):
            assert rows[name]["coded_bytes"] <= most * rows[name]["raw_bytes"], (name, rows[name]["coded_bytes"], rows[name]["raw_bytes"])
        assert rows["f64"]["kind"] == "raw"
        back = tc.torch_load(p)
        for name, v in obj.items():
            got = np.asarray(back[name])
            assert got.dtype == v.dtype and got.shape == v.shape, (name, got.dtype, got.shape)
            assert _bytes(got) == _bytes(v), name
        # one tensor at a time must give the same
        for name in ("ids64", "mask", "flags", "scalar", "tril", "wide", "f64"):
            assert _bytes(tc.load_tensor(p, name)) == _bytes(obj[name]), name


if __name__ == "__main__":
    _run()
    test_reference_on_disk()
    test_tied_tensors_stored_once()
    test_integer_tensors_are_coded()
    print("torch checkpoint tests passed")
