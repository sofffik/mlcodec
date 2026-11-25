"""Direct test: python tests/test_integrations.py (torch optional, safetensors optional)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec
from mlcodec import integrations as ix


def _bytes(v):
    if hasattr(v, "detach"):
        v = v.detach().cpu()
        if hasattr(v, "numpy"):
            v = v.numpy()
    return np.ascontiguousarray(v).tobytes()


def _assert_state(a, b):
    assert set(a) == set(b)
    for k in a:
        assert _bytes(a[k]) == _bytes(b[k]), k


def _changed_state(rng, base=None):
    if base is None:
        return {
            "weight": (rng.standard_normal((257, 1031)) * 0.02).astype(np.float32),
            "bias": (rng.standard_normal(4096) * 0.01).astype(np.float32),
        }
    out = {k: v.copy() for k, v in base.items()}
    for v in out.values():
        flat = v.ravel()
        idx = rng.choice(flat.size, max(1, flat.size // 100), replace=False)
        flat[idx] += (rng.standard_normal(idx.size) * 0.001).astype(np.float32)
    return out


def _run():
    try:
        import torch
    except ImportError:
        print("integrations tests skipped: torch is not installed")
        return

    rng = np.random.default_rng(0)
    base = _changed_state(rng)
    new = _changed_state(rng, base)

    with tempfile.TemporaryDirectory() as d:
        single = os.path.join(d, "single.fdls")
        delta = os.path.join(d, "delta.fdls")

        state = {k: torch.from_numpy(v.copy()) for k, v in new.items()}
        base_state = {k: torch.from_numpy(v.copy()) for k, v in base.items()}
        s, raw = ix.save_pretrained(_FakeModel(state), single)
        dsize, draw = ix.save_pretrained(_FakeModel(state), delta, base=base_state)
        assert dsize < s, (dsize, s)
        assert draw == raw

        m1 = ix.load_pretrained(_FakeModel({k: torch.zeros_like(v) for k, v in state.items()}), single)
        m2 = ix.load_pretrained(_FakeModel({k: torch.zeros_like(v) for k, v in state.items()}),
                                delta, base=base_state)
        _assert_state(m1.state_dict(), state)
        _assert_state(m2.state_dict(), state)
        m_cpu = ix.load_pretrained(
            _FakeModel({k: torch.zeros_like(v) for k, v in state.items()}),
            single, map_location="cpu")
        _assert_state(m_cpu.state_dict(), state)

        # 0-D tensors must not be promoted to shape (1,) by the tree converter.
        scalars = {"fscalar": torch.tensor(3.0),
                   "bfscalar": torch.tensor(2.0, dtype=torch.bfloat16)}
        sp = os.path.join(d, "scalars.fdls")
        ix.save_pretrained(_FakeModel(scalars), sp)
        for loc in (None, "cpu"):
            got_scalars = ix.load_pretrained(
                _FakeModel({k: torch.zeros_like(v) for k, v in scalars.items()}),
                sp, map_location=loc)
            for name, value in scalars.items():
                restored = got_scalars.state_dict()[name]
                assert restored.shape == value.shape == (), (loc, name, restored.shape)
                assert torch.equal(restored, value), (loc, name)

        ckpt = {
            "state_dict": state,
            "optimizer_states": [{"state": {"exp_avg": [v.detach().clone() for v in state.values()]},
                                  "param_groups": [{"lr": 0.001}]}],
            "lr_schedulers": [{"base_lrs": [0.001], "step": 3}],
            "epoch": 1,
            "global_step": 3,
        }
        lp = os.path.join(d, "lightning.fdls")
        ix.save_lightning_checkpoint(ckpt, lp)
        got = ix.load_lightning_checkpoint(lp)
        _assert_state(got["state_dict"], state)
        assert got["epoch"] == 1 and got["global_step"] == 3
        assert got["lr_schedulers"] == ckpt["lr_schedulers"]
        got_cpu = ix.load_lightning_checkpoint(lp, map_location="cpu")
        _assert_state(got_cpu["state_dict"], state)

        try:
            import safetensors
        except ImportError:
            safetensors = None
        if safetensors is not None:
            src = os.path.join(d, "model.fdlt")
            out, sz, raw_sz = ix.save_safetensors_model(_FakeModel(state), src)
            assert out == src and sz < raw_sz
            m3 = ix.load_safetensors_model(
                _FakeModel({k: torch.zeros_like(v) for k, v in state.items()}), src)
            _assert_state(m3.state_dict(), state)

        # Generic sharded directory adapter works without torch.
        sdir, bdir, cdir, odir = (os.path.join(d, x) for x in ("src", "base", "coded", "out"))
        os.makedirs(os.path.join(sdir, "shards"))
        os.makedirs(os.path.join(bdir, "shards"))
        with open(os.path.join(sdir, "config.json"), "wb") as f:
            f.write(b'{"layers": 2}')
        np.save(os.path.join(sdir, "shards", "data.npy"), new["weight"])
        from mlcodec.integrations import _safetensors_bytes
        raw_st = _safetensors_bytes({"w": new["weight"]})
        with open(os.path.join(sdir, "shards", "weights.safetensors"), "wb") as f:
            f.write(raw_st)
        with open(os.path.join(bdir, "shards", "weights.safetensors"), "wb") as f:
            f.write(_safetensors_bytes({"w": base["weight"]}))
        manifest = ix.compress_checkpoint_dir(sdir, cdir, base_dir=bdir, threads=1)
        assert len(manifest["files"]) == 3
        assert any(e["base"] for e in manifest["files"])
        assert ix.decompress_checkpoint_dir(cdir, odir, base_dir=bdir) == odir
        with open(os.path.join(odir, "shards", "weights.safetensors"), "rb") as f:
            assert f.read() == raw_st


class _FakeModel:
    """Minimal object with a state_dict/load_state_dict, so no torch.nn dependency is needed."""

    def __init__(self, state):
        self._state = state

    def state_dict(self):
        return self._state

    def load_state_dict(self, state, strict=True):
        if strict and set(state) != set(self._state):
            raise KeyError("state dict keys do not match")
        self._state = {k: v.clone() for k, v in state.items()}


if __name__ == "__main__":
    _run()
    print("integrations tests passed")
