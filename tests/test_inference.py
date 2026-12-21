"""Exercise the standalone API with a small mixed-precision inference model."""
import pytest
torch = pytest.importorskip("torch")
from torch import nn

from mlcodec_versions import VersionError, VersionStore


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(4, 8, dtype=torch.float16))
        self.bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))

    def forward(self, x):
        return nn.functional.linear(x, self.weight).float() + self.bias


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inference_and_reload(device, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = Projection().to(device).eval()
    store = VersionStore(model)
    a = Projection().state_dict()
    a["weight"][0, 0] = 2
    b = Projection().state_dict()
    b["weight"][1, 1] = -1
    b["bias"].fill_(3)
    store.add("a", a)
    store.add("b", b)
    b["bias"].zero_()  # A stored version must own its FP32 copies.

    def check_switches(model, store):
        params = [(p, p.data_ptr()) for p in model.parameters()]
        x = torch.arange(1, 9, dtype=torch.float16, device=device)
        with torch.inference_mode():
            for name, expected in [("a", [2, 2, 3, 4]), ("b", [4, 1, 6, 7]), (None, [1, 2, 3, 4])]:
                store.use(name, verify=True)
                assert model(x).tolist() == expected
                for p, (original, ptr) in zip(model.parameters(), params):
                    assert p is original and p.data_ptr() == ptr

    check_switches(model, store)
    path = tmp_path / "versions.mlcv"
    store.save(path)
    restored = Projection().to(device).eval()
    check_switches(restored, VersionStore.load(restored, path))


@pytest.mark.parametrize("case", ["reserved", "transposed", "broadcast"])
def test_reject_invalid_version(case):
    model = Projection()
    store = VersionStore(model)
    state = model.state_dict()
    if case == "transposed":
        state["weight"] = state["weight"].T  # Same number of elements.
    if case == "broadcast":
        state["bias"] = torch.ones(1)
    with pytest.raises(VersionError):
        store.add(None if case == "reserved" else case, state)


def test_safetensors_shards(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    state = Projection().state_dict()
    save_file({"weight": state["weight"] * 2}, tmp_path / "01.safetensors")
    save_file({"bias": state["bias"] + 1}, tmp_path / "02.safetensors")
    model = Projection().eval()
    store = VersionStore(model)
    store.add("sharded", tmp_path)
    store.use("sharded")
    assert model(torch.ones(8, dtype=torch.float16)).tolist() == [3] * 4


def test_verification_failure_restores_previous_extras():
    model = Projection()
    store = VersionStore(model)
    store.add("a", {"weight": torch.ones_like(model.weight), "bias": torch.ones_like(model.bias)})
    store.add("b", {"weight": -torch.ones_like(model.weight)})
    store.use("a")
    store.versions["b"]["check"] = (-1, -1)
    with pytest.raises(VersionError, match="checksum mismatch"):
        store.use("b", verify=True)
    assert store.current is None
    assert torch.equal(model.weight, torch.eye(4, 8, dtype=torch.float16))
    assert torch.equal(model.bias, torch.zeros(4))


@pytest.mark.parametrize("numpy_only", [True, False])
def test_frozen_mlcv_v1(numpy_only, monkeypatch, tmp_path):
    """The original mlcodec.versions writer at ac0cc51 produced this exact file."""
    import hashlib
    import mlcodec_versions as v

    if numpy_only:
        monkeypatch.setattr(v, "_native", None)

    def base():
        model = nn.Module()
        model.weight = nn.Parameter(torch.arange(2049).half())
        model.bias = nn.Parameter(torch.zeros(2))
        return model

    model = base()
    store = VersionStore(model)
    a = model.weight.detach().clone()
    a.view(torch.int16)[::13] += 1
    b = -model.weight.detach().clone()
    store.add("a", {"weight": a, "bias": torch.ones(2)})
    store.add("b", {"weight": b})
    file = tmp_path / "versions.mlcv"
    store.save(file, legacy=True)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == (
        "2b0e2bab7534555fd6066ebf083d6c67ed71b0afbdc9dbaea90b4af509055552"
    )
    model = base()
    store = VersionStore.load(model, file)
    for name, expected in [("b", b), ("a", a), (None, base().weight)]:
        store.use(name)
        assert torch.equal(model.weight.view(torch.int16), expected.view(torch.int16))
