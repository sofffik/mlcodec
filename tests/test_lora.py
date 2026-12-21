"""A merged LoRA must behave like the corresponding dense checkpoint."""
import json

import pytest
import torch
from torch import nn

from mlcodec_lora import add_lora
from mlcodec_versions import VersionError, VersionStore


def model(dtype=torch.float16):
    m = nn.Module()
    m.encoder = nn.Sequential(nn.Linear(5, 7, dtype=dtype), nn.Linear(7, 3, bias=False, dtype=dtype))
    m.extra = nn.Parameter(torch.arange(3, dtype=torch.float32))
    with torch.no_grad():
        m.encoder[0].weight.fill_(0.125)
        m.encoder[0].bias.fill_(0.25)
        m.encoder[1].weight.fill_(-0.75)
    return m.eval()


def factors():
    return {
        "encoder.0.lora_A.weight": torch.arange(10).reshape(2, 5).float() / 8,
        "encoder.0.lora_B.weight": torch.arange(-7, 7).reshape(7, 2).half() / 4,
        "encoder.1.lora_A.weight": torch.arange(14).reshape(2, 7).bfloat16() / 8,
        "encoder.1.lora_B.weight": -torch.arange(6).reshape(3, 2).float() / 2,
    }


def reference(dtype):
    result = model(dtype)
    f = factors()
    for i in (0, 1):
        a = f[f"encoder.{i}.lora_A.weight"].float()
        b = f[f"encoder.{i}.lora_B.weight"].float()
        w = result.encoder[i].weight
        with torch.no_grad():
            w.copy_(w.float() + (b @ a) * (3 / 2))
    return result


def same_bits(actual, expected):
    for key, tensor in actual.state_dict().items():
        assert torch.equal(tensor.view(torch.uint8), expected.state_dict()[key].view(torch.uint8)), key


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("streaming", [False, True])
def test_merge_chunked_and_reload(tmp_path, monkeypatch, dtype, streaming):
    store = VersionStore(model(dtype))
    expected = reference(dtype)
    events = []
    original = torch.mm

    def mm(b, a):
        assert b.shape[0] <= 2
        assert b.device.type == "cpu" and b.dtype == a.dtype == torch.float32
        events.append(b.shape[0])
        return original(b, a)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "mm", mm)
        info = add_lora(store, "x", factors(), alpha=3, rank=2, chunk_rows=2, streaming=streaming)
    assert events and set(events) == {1, 2}
    assert info["name"] == "x" and info["missing"] == 1  # untouched FP16/BF16 bias
    same_bits(store.model, model(dtype))
    store.use("x", verify=True)
    same_bits(store.model, expected)
    ids = torch.arange(15, dtype=dtype).reshape(3, 5) / 8
    assert torch.equal(store.model.encoder(ids), expected.encoder(ids))
    store.use(None, verify=True)
    same_bits(store.model, model(dtype))
    store.save(tmp_path / "model.mlcv")
    other = VersionStore.load(model(dtype), tmp_path / "model.mlcv", mapped=True)
    other.use("x", verify=True)
    same_bits(other.model, expected)


def test_from_active_version_always_merges_against_base():
    store = VersionStore(model())
    state = model().state_dict()
    state["encoder.0.weight"].fill_(7)
    state["extra"].fill_(8)
    store.add(1, state)
    store.use(1)
    adapter = {k.replace(".weight", ".default.weight"): t for k, t in factors().items()}
    add_lora(store, 2, adapter, alpha=3)
    assert store.current == 1
    assert store.model.encoder[0].weight[0, 0] == 7 and store.model.extra[0] == 8
    store.add_pair(1, 2)
    store.use(2, verify=True)
    same_bits(store.model, reference(torch.float16))
    store.use(None, verify=True)
    same_bits(store.model, model())


def test_plain_linear_and_peft_directory(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    adapter = {"base_model.model." + k: t for k, t in factors().items()}
    save_file(adapter, str(tmp_path / "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "r": 2, "lora_alpha": 3, "bias": "none"}
    (tmp_path / "adapter_config.json").write_text(json.dumps(cfg))
    store = VersionStore(model())
    add_lora(store, 1, tmp_path)
    store.use(1, verify=True)
    same_bits(store.model, reference(torch.float16))
    with pytest.raises(VersionError, match="alpha"):
        add_lora(store, 2, tmp_path / "adapter_model.safetensors", alpha=4)
    with pytest.raises(VersionError, match="rank"):
        add_lora(store, 2, tmp_path, rank=3)
    assert store.current == 1
    for key in ("use_dora", "rank_pattern", "use_rslora", "lora_bias", "fan_in_fan_out"):
        (tmp_path / "adapter_config.json").write_text(json.dumps(dict(cfg, **{key: True})))
        with pytest.raises(VersionError, match=key):
            add_lora(store, 2, tmp_path)
    assert store.current == 1 and set(store.versions) == {1}

    m = nn.Linear(4, 3, bias=False, dtype=torch.float16)
    base = m.weight.detach().float().clone()
    root = VersionStore(m)
    raw = {"lora_A.weight": torch.ones(2, 4), "lora_B.weight": torch.ones(3, 2)}
    save_file(raw, str(tmp_path / "direct.safetensors"))
    add_lora(root, "x", tmp_path / "direct.safetensors", alpha=2)
    root.use("x")
    assert torch.equal(m.weight, (base + 2).half())


@pytest.mark.parametrize("kwargs", [
    {}, {"alpha": 0}, {"alpha": True}, {"alpha": float("nan")}, {"alpha": float("inf")},
    {"alpha": 1, "chunk_rows": 0}, {"alpha": 1, "rank": -1}, {"alpha": 1, "rank": 1},
    {"alpha": 1, "chunk_rows": True}, {"alpha": 1, "streaming": "yes"},
])
def test_bad_options(kwargs):
    s = VersionStore(model())
    with pytest.raises(VersionError):
        add_lora(s, 1, factors(), **kwargs)
    assert s.current is None and not s.versions
    same_bits(s.model, model())


@pytest.mark.parametrize("problem", [
    "extra", "empty", "missing", "duplicate", "unknown", "shape", "dtype", "mixed", "inf", "overflow",
])
def test_bad_adapter_preserves_prior_selection(problem):
    s = VersionStore(model())
    s.add("before", {"encoder.0.weight": torch.ones(7, 5)})
    s.use("before")
    a = factors()
    key = "encoder.1.lora_B.weight"
    if problem == "extra":
        a["encoder.0.bias"] = torch.zeros(7)
    elif problem == "empty":
        a = {}
    elif problem == "missing":
        del a[key]
    elif problem == "duplicate":
        a.update({"base_model.model." + k: t for k, t in a.items()})
    elif problem == "unknown":
        a = {"foo." + k: t for k, t in a.items()}
    elif problem == "shape":
        a[key] = a[key].t()
    elif problem == "dtype":
        a[key] = a[key].long()
    elif problem == "mixed":
        a["encoder.1.lora_B.shop.weight"] = a.pop(key)
    elif problem == "inf":
        a[key][-1, -1] = float("inf")
    else:
        a[key][-1, -1] = 1e8
    with pytest.raises(VersionError):
        add_lora(s, "bad", a, alpha=3, chunk_rows=1)
    assert set(s.versions) == {"before"} and s.current == "before"
    assert torch.equal(s.model.encoder[0].weight, torch.ones(7, 5))
    s.use(None, verify=True)
    same_bits(s.model, model())


def test_no_pickle_or_tied_weights(tmp_path):
    m = model()
    m.other_weight = m.encoder[0].weight
    s = VersionStore(m)
    with pytest.raises(VersionError, match="untied"):
        add_lora(s, 1, factors(), alpha=3)
    file = tmp_path / "adapter.bin"
    file.write_bytes(b"ignored")
    with pytest.raises(VersionError, match="safetensors"):
        add_lora(s, 1, file, alpha=3)


def test_outer_autocast_does_not_reduce_merge_precision():
    m = nn.Linear(2, 1, bias=False, dtype=torch.float16)
    m.weight.data.zero_()
    s = VersionStore(m)
    a = torch.tensor([[1.001, 2.003]])
    b = torch.ones(1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        add_lora(s, 1, {"lora_A.weight": a, "lora_B.weight": b}, alpha=1)
    s.use(1, verify=True)
    assert torch.equal(m.weight, a.half())
