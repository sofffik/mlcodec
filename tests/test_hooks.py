"""Direct test: python tests/test_hooks.py. Uses torch if available, no framework install needed."""
import os
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec
from mlcodec import hooks, integrations as ix


def _bytes(v):
    return mlcodec._as_numpy(v)[0].tobytes()


def _state(seed=0, scale=1.0):
    r = np.random.default_rng(seed)
    return {
        "model": {
            "w": (r.standard_normal((257, 1031)) * 0.02 * scale).astype(np.float32),
            "h": (r.standard_normal(20000) * 0.02 * scale).astype(np.float16),
        },
        "step": 1000,
    }


def _assert_state(a, b):
    ta, oa, sa = mlcodec.torch_ckpt._flatten(a)
    tb, ob, sb = mlcodec.torch_ckpt._flatten(b)
    assert sa == sb and oa == ob
    for k in ta:
        assert _bytes(ta[k]) == _bytes(tb[k]), k


def run():
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = os.path.join(d, "one.fdls"), os.path.join(d, "two.fdls")
        old, new = _state(0), _state(0, 1.0007)

        cb = hooks.LightningMLCodecCallback(p1)
        cb.on_save_checkpoint(None, None, old)
        cb.on_save_checkpoint(None, None, new)
        assert 0 < cb.last_result[0] == os.path.getsize(p1)

        cb2 = hooks.LightningMLCodecCallback(p2)
        cb2.on_save_checkpoint(None, None, old)
        cb2.on_save_checkpoint(None, None, new)
        fresh = os.path.join(d, "fresh.fdls")
        mlcodec.torch_ckpt.torch_save(fresh, new)
        assert os.path.getsize(p2) < os.path.getsize(fresh)  # delta against the first save

        restored = {}
        cb2.on_load_checkpoint(None, None, restored)
        assert restored == {}              # restore is opt-in
        cb2.restore = True                 # too late: the reference of the last save was released to save memory
        try:
            cb2.on_load_checkpoint(None, None, {})
            raise AssertionError("restore switched on after a delta save must be refused")
        except ValueError as e:
            assert "restore=True must be set before" in str(e)
        assert cb2.last_prev is None and cb2.prev is not None      # one copy held, not two
        cb2r = hooks.LightningMLCodecCallback(p2, restore=True)
        cb2r.on_save_checkpoint(None, None, old)
        cb2r.on_save_checkpoint(None, None, new)
        restored = {}
        cb2r.on_load_checkpoint(None, None, restored)
        _assert_state(restored, new)

        # references on disk: same files as with references in memory; with restore two scratch files, without one
        import glob
        for rs in (False, True):
            sd = os.path.join(d, "scratch%d" % rs); pa, pb = os.path.join(d, "a%d.fdls" % rs), os.path.join(d, "b%d.fdls" % rs)
            ca = hooks.LightningMLCodecCallback(pa, restore=rs); cd = hooks.LightningMLCodecCallback(pb, restore=rs, ref_dir=sd)
            for st in (old, new, old):
                ca.on_save_checkpoint(None, None, st); cd.on_save_checkpoint(None, None, st)
                assert open(pa, "rb").read() == open(pb, "rb").read()
            assert len(glob.glob(os.path.join(sd, "*.raw"))) == (2 if rs else 1)
            if rs:
                restored = {}
                cd.on_load_checkpoint(None, None, restored)
                _assert_state(restored, old)
            cd.close()
            assert glob.glob(os.path.join(sd, "*.raw")) == []

        named = os.path.join(d, "named")
        cb3 = hooks.LightningMLCodecCallback(
            path_fn=lambda t, p, c: os.path.join(named, "step%d.fdls" % c["step"]))
        cb3.on_save_checkpoint(None, None, old)
        assert os.path.getsize(os.path.join(named, "step1000.fdls")) > 0
        cb3.restore = True
        restored3 = {}
        cb3.on_load_checkpoint(None, None, restored3)
        _assert_state(restored3, old)

        for bad in (lambda t, p, c: None,):
            try:
                hooks.LightningMLCodecCallback(path_fn=bad).on_save_checkpoint(None, None, old)
                raise AssertionError("None from path_fn did not raise")
            except ValueError:
                pass

        try:
            cb2.on_save_checkpoint(None, None, [1, 2])
            raise AssertionError("non-mapping checkpoint accepted")
        except TypeError:
            pass

    try:
        import torch
    except ImportError:
        print("hook tests: torch not installed, skipped model parts")
        return

    with tempfile.TemporaryDirectory() as d:
        base = {k: torch.from_numpy(v.copy()) for k, v in _state(1)["model"].items()}
        state = {k: torch.from_numpy(v.copy()) for k, v in _state(1, 1.0007)["model"].items()}
        model = _FakeModel(state)
        args = SimpleNamespace(output_dir=os.path.join(d, "run"))
        hcb = hooks.HuggingFaceMLCodecCallback(base=base)
        out = hcb._output(args)
        hcb.on_save(args, SimpleNamespace(), SimpleNamespace(), model=model)
        assert os.path.getsize(out) > 0
        assert hcb.base is not base             # next save will be delta against this state

        fixed = hooks.HuggingFaceMLCodecCallback(
            path=os.path.join(d, "fixed.fdls"), base=base, update_base=False)
        fixed.on_save(args, None, None, model=model)
        assert fixed.base is base

        empty = _FakeModel({k: torch.zeros_like(v) for k, v in state.items()})
        hcb.load_model(empty, path=out, base=base)
        _assert_state(empty.state_dict(), state)

        cb = hooks.HuggingFaceMLCodecCallback(path=os.path.join(d, "explicit.fdls"))
        cb.on_save(args, None, None, model=model)
        assert cb.last_result[0] == os.path.getsize(cb.path)

        step_args = SimpleNamespace(output_dir=os.path.join(d, "hfsteps"))
        hcb2 = hooks.HuggingFaceMLCodecCallback(base=base)
        hcb2.on_save(step_args, SimpleNamespace(global_step=7), None, model=model)
        expected = os.path.join(d, "hfsteps", "checkpoint-7", "model.fdls")
        assert os.path.getsize(expected) == hcb2.last_result[0]

    _test_resharded_state()
    _test_deepspeed_resharded_model()


def _test_resharded_state():
    """CPU validation of the official reshardable model + optimizer state API."""
    try:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions, get_state_dict)
    except ImportError:
        print("resharded state test skipped: torch DCP state_dict API unavailable")
        return

    import torch

    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    model = torch.nn.Linear(5, 4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    x = torch.randn(3, 5)
    optimizer.zero_grad()
    model(x).sum().backward()
    optimizer.step()
    try:
        before = get_state_dict(model, optimizer, options=options)
    except ValueError as e:                        # torch 2.2, the last one for Intel Macs, needs a process group even for one process
        if "process group" not in str(e): raise
        print("resharded state test skipped: this torch needs an initialised process group (%s)" % torch.__version__)
        return

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "resharded.fdls")
        delta_path = os.path.join(d, "resharded-delta.fdls")
        result = hooks.save_resharded_state(model, optimizer, path, threads=1)
        assert 0 < result[0] == os.path.getsize(path)

        # Simulated non-zero rank with CPU offload must not write an empty file.
        skipped = os.path.join(d, "rank1.fdls")
        with patch.object(hooks, "_distributed_rank", return_value=1):
            assert hooks.save_resharded_state(model, optimizer, skipped) == (0, 0)
        assert not os.path.exists(skipped)

        # A second save against the first file must still restore exactly.
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(1.0001)
        hooks.save_resharded_state(model, optimizer, delta_path, base=path, threads=1)
        assert os.path.getsize(delta_path) <= os.path.getsize(path)

        target = torch.nn.Linear(5, 4)
        target_optim = torch.optim.Adam(target.parameters(), lr=0.01)
        hooks.load_resharded_state(target, target_optim, delta_path, prev=path)
        after = get_state_dict(target, target_optim, options=options)

        for name in before[0]:
            assert torch.equal(before[0][name], after[0][name]), name
        for name, state in before[1]["state"].items():
            for key, value in state.items():
                got = after[1]["state"][name][key]
                assert torch.is_tensor(got) == torch.is_tensor(value), (name, key)
                assert torch.equal(got, value), (name, key)
        # DCP itself normalises tuple-valued optimizer fields (e.g. betas) to
        # lists on set_state_dict; compare their values, not the container type.
        def norm(value):
            if isinstance(value, (list, tuple)):
                return tuple(norm(v) for v in value)
            if isinstance(value, dict):
                return {k: norm(v) for k, v in value.items()}
            return value
        assert norm(before[1]["param_groups"]) == norm(after[1]["param_groups"])
        print("resharded model/optimizer state round trip passed")


def _test_deepspeed_resharded_model():
    """Duck-typed DeepSpeed test; no DeepSpeed installation is needed."""
    import torch

    model = torch.nn.Linear(3, 2)
    original = {k: v.detach().clone() for k, v in model.state_dict().items()}
    calls = []

    def fake_converter(checkpoint_dir, tag=None, exclude_frozen_parameters=False):
        calls.append((checkpoint_dir, tag, exclude_frozen_parameters))
        return original

    deepspeed = ModuleType("deepspeed")
    utils = ModuleType("deepspeed.utils")
    zero_to_fp32 = ModuleType("deepspeed.utils.zero_to_fp32")
    zero_to_fp32.get_fp32_state_dict_from_zero_checkpoint = fake_converter
    utils.zero_to_fp32 = zero_to_fp32
    deepspeed.utils = utils
    modules = {
        "deepspeed": deepspeed,
        "deepspeed.utils": utils,
        "deepspeed.utils.zero_to_fp32": zero_to_fp32,
    }

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "deepspeed.fdls")
        with patch.dict(sys.modules, modules):
            result = hooks.save_deepspeed_resharded_model(
                d, path, tag="global_step7", exclude_frozen_parameters=True)
            assert calls == [(d, "global_step7", True)]
        assert 0 < result[0] == os.path.getsize(path)

        model.load_state_dict({k: torch.zeros_like(v) for k, v in original.items()})
        hooks.load_deepspeed_resharded_model(model, path)
        for name, value in original.items():
            assert torch.equal(model.state_dict()[name], value), name

    with patch.dict(sys.modules, {"deepspeed": None}):
        try:
            hooks._deepspeed_zero_to_fp32_api()
            raise AssertionError("missing DeepSpeed did not raise")
        except ImportError:
            pass
    print("DeepSpeed ZeRO consolidation adapter passed (duck-typed)")


class _FakeModel:
    def __init__(self, state):
        self._state = state

    def state_dict(self):
        return self._state

    def load_state_dict(self, state, strict=True):
        if strict and set(state) != set(self._state):
            raise KeyError("state dict keys do not match")
        self._state = {k: v.clone() for k, v in state.items()}


if __name__ == "__main__":
    run()
    print("hook tests passed")
