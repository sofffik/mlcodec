"""Checks for the experimental sequential layer streamer."""
from collections import OrderedDict
from copy import deepcopy

import pytest
import torch
from torch import nn

from mlcodec_streaming import LayerStreamer
from mlcodec_versions import VersionError


def fixture(device="cpu"):
    torch.manual_seed(41)
    model = nn.Sequential(OrderedDict([
        ("first", nn.Linear(16, 32)),
        ("activation", nn.ReLU()),
        ("middle", nn.Sequential(nn.Linear(32, 32), nn.Tanh())),
        ("last", nn.Linear(32, 8)),
    ])).half().eval()
    base = deepcopy(model.state_dict())
    a = deepcopy(base)
    for value in a.values():
        value.view(torch.int16).flatten()[::23] += 1
    b = {k: -v for k, v in base.items()}
    return model.to(device), {None: base, "a": a, "b": b}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_first_forward_matches_independent_weights(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model, states = fixture(device)
    reference = deepcopy(model)
    x = torch.randn(8, 16, device=device, dtype=torch.float16)
    runner = LayerStreamer(model)
    for name in ("a", "b"):
        assert runner.add(name, states[name])["layers"] == 3
    ptrs = [p.data_ptr() for p in model.parameters()]
    for overlap in (True, False):
        for name in ("a", "b", "b", "a", None):
            reference.load_state_dict(states[name])
            y = runner(name, x, overlap=overlap)
            assert runner.current == name
            assert torch.equal(y, reference(x))
            for k, p in model.named_parameters():
                assert torch.equal(p.cpu().view(torch.int16), states[name][k].view(torch.int16))
            assert ptrs == [p.data_ptr() for p in model.parameters()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_requests_ordered_across_streams():
    model, states = fixture("cuda")
    runner = LayerStreamer(model)
    runner.add("a", states["a"])
    runner.add("b", states["b"])
    x = torch.randn(8, 16, dtype=torch.float16, device="cuda")
    expected = {name: runner(name, x, overlap=False) for name in ("a", "b")}
    runner.use(None)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    actual = []
    for i in range(16):
        name = "a" if i % 2 else "b"
        with torch.cuda.stream(streams[i % 2]):
            actual.append((name, runner(name, x)))
    for name, out in actual:
        assert torch.equal(out, expected[name])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward_failure_restores_previous_state(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model, states = fixture(device)
    runner = LayerStreamer(model)
    runner.add("a", states["a"])
    runner.add("b", states["b"])
    runner.use("a")
    # During overlapped execution, the next stage has already been queued.
    with pytest.raises(RuntimeError):
        runner("b", torch.empty(1, 17, device=device, dtype=torch.float16))
    assert runner.current == "a"
    for k, p in model.named_parameters():
        assert torch.equal(p.cpu(), states["a"][k])
    runner.use(None)
    for k, p in model.named_parameters():
        assert torch.equal(p.cpu(), states[None][k])


def test_validate_before_switching():
    model, states = fixture()
    model.first.register_buffer("scale", torch.tensor(1.0))
    runner = LayerStreamer(model)
    a = states["a"]
    with pytest.raises(VersionError, match="keys"):
        runner.add("a", a)
    a["first.scale"] = torch.tensor(2.0)
    with pytest.raises(VersionError, match="buffer"):
        runner.add("a", a)
    a["first.scale"] = torch.tensor(1.0)
    runner.add("a", a)
    runner.use("a")
    with pytest.raises(VersionError, match="unknown"):
        runner("missing", torch.ones(4, 16).half())
    with pytest.raises(VersionError, match="base active"):
        runner.add("x", a)
    assert runner.current == "a"


def test_reject_graph_and_shared_storage():
    with pytest.raises(VersionError, match="Sequential"):
        LayerStreamer(nn.Linear(8, 8).eval())
    with pytest.raises(VersionError, match="eval"):
        LayerStreamer(nn.Sequential(nn.Linear(8, 8)).half())
    a = nn.Linear(8, 8).half()
    original = a.weight.data_ptr()
    for b in (a, nn.Linear(8, 8).half()):
        if b is not a:
            b.weight = nn.Parameter(a.weight.detach().T)
        with pytest.raises(VersionError, match="shared"):
            LayerStreamer(nn.Sequential(a, b).eval())
    assert a.weight.data_ptr() == original
    with pytest.raises(VersionError, match="FP16 or BF16"):
        LayerStreamer(nn.Sequential(a, nn.Linear(8, 8)).eval())


def test_switch_failure_blocks_reuse(monkeypatch):
    model, states = fixture()
    runner = LayerStreamer(model)
    runner.add("a", states["a"])

    def fail(name):
        raise RuntimeError("simulated interrupted switch")

    monkeypatch.setattr(runner._stores["middle"], "use", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.use("a")
    with pytest.raises(VersionError, match="fresh base"):
        runner.use(None)


def test_pipeline_enqueues_next_weighted_stage_before_computing(monkeypatch):
    """Check enqueue order without claiming GPU concurrency on a CPU-only runner."""
    from contextlib import nullcontext

    model, states = fixture()
    runner = LayerStreamer(model)
    runner.add("a", states["a"])
    calls = []

    class Updates:
        def wait_stream(self, compute):
            calls.append("start")

        def record_event(self):
            key = next(weighted)
            calls.append(f"queued {key}")
            return key

    class Compute:
        def wait_event(self, key):
            calls.append(f"wait {key}")

        def wait_stream(self, updates):
            calls.append("joined")

    weighted = iter(("first", "middle", "last"))
    for key, layer in model.named_children():
        layer.register_forward_pre_hook(lambda *_, stage=key: calls.append(f"run {stage}"))
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(runner, "_updates", Updates())
    runner._pipeline("a", torch.ones(4, 16).half(), Compute())
    assert calls == [
        "start", "queued first", "wait first", "queued middle", "run first",
        "run activation", "wait middle", "queued last", "run middle",
        "wait last", "run last", "joined",
    ]
