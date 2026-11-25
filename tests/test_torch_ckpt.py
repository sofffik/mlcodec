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


if __name__ == "__main__":
    _run()
    print("torch checkpoint tests passed")
