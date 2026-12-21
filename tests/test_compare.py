"""Smoke-test the benchmark on a real forward pass and local HF checkpoints."""
import gc
import importlib.util
import json
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
path = Path(__file__).resolve().parents[1] / "benchmarks" / "compare.py"
spec = importlib.util.spec_from_file_location("compare", path)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)

SMOKE = ["--device", "cpu", "--warmup", "0", "--repeats", "1", "--prompt-length", "4"]


def test_offline_benchmark(tmp_path, capsys):
    out = tmp_path / "results.json"
    compare.main(SMOKE + ["--output", str(out)])
    report = json.loads(out.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["workload"]["synthetic_deltas"] is True
    methods = {"upload", "resident", "via_base", "fused"}
    if hasattr(compare.versions.VersionStore, "add_pair"):
        methods.add("pair")
    assert set(report["results"]) == methods
    if "pair" in methods:
        pair = report["results"]["pair"]
        assert pair["pair_mode"] == "exclusive"
        assert pair["cache"]["pair_switches"] == 6
        assert pair["cache"]["resident_versions"] == []
        assert pair["cache"]["resident_bytes"] == pair["pair_bytes"]
        assert pair["cache"]["packed_bytes"] == pair["pair_bytes"] + sum(pair["delta_bytes"].values())
    assert report["results"]["resident"]["working_copies"] == 2
    assert report["results"]["upload"]["pinned_host"] is False
    for result in report["results"].values():
        assert result["verified"]
        assert result["setup_peak_allocated_bytes"] is None
        assert result["preflight_peak_allocated_bytes"] is None
        assert not result["host_staged"]
        for key in ("switch", "ttft"):
            stats = result[key]
            assert stats["p95_ms"] >= stats["p50_ms"] >= 0
            assert stats["samples"] == 2
            assert stats["peak_allocated_bytes"] is None


@pytest.mark.parametrize("method", ["pair", "upload"])
@torch.inference_mode()
def test_host_staging_transfers_once_and_releases_original(monkeypatch, method):
    # Exercise the CUDA route's staging logic with a real store-to-store CPU copy.
    cls = compare.versions.VersionStore
    copy_to = cls.copy_to
    base = compare.TinyLM().half().eval()
    targets = {name: compare.TinyLM().half().eval() for name in ("a", "b")}
    source_refs = []
    copied = {}

    def copy_on_cpu(self, device):
        assert device == "cuda" and self.device.type == "cpu"
        if method == "pair":
            assert self.current == "a"
            assert self.cache_info()["resident_versions"] == []
            assert self.cache_info()["resident_pairs"] == [("a", "b")]
        source_refs.extend([weakref.ref(self), weakref.ref(self.model)])
        other = copy_to(self, "cpu")
        copied["model"] = weakref.ref(other.model)
        copied["ptr"] = other.flat.data_ptr()
        return other

    monkeypatch.setattr(cls, "copy_to", copy_on_cpu)
    switch, details, _ = compare._route(method, base, targets, "cuda", "exclusive")
    assert details["host_staged"]
    gc.collect()
    assert len(source_refs) == 2 and all(ref() is None for ref in source_refs)
    ids = torch.tensor([[1, 2, 3]])
    for name in ("a", "b", "a"):
        model = switch(name)
        assert model is copied["model"]()
        assert {p.untyped_storage().data_ptr() for p in model.parameters()} == {copied["ptr"]}
        compare._check(model, targets[name], ids, compare._logits(targets[name], ids))


def test_reverse_order_and_shared_pair(capsys):
    compare.main(SMOKE + ["--methods", "pair", "fused", "--reverse-order",
                          "--pair-mode", "shared", "--repeats", "2"])
    report = json.loads(capsys.readouterr().out)
    assert report["workload"]["method_order"] == ["fused", "pair"]
    assert list(report["results"]) == ["fused", "pair"]
    pair = report["results"]["pair"]
    assert pair["pair_mode"] == "shared"
    assert pair["cache"]["resident_bytes"] == pair["pair_bytes"] + sum(pair["delta_bytes"].values())
    assert pair["ttft"]["samples"] == pair["switch"]["samples"] == 4


def test_first_token_projects_only_last_position_when_supported():
    prompt = torch.tensor([[1, 2, 3]])

    class LastToken(torch.nn.Module):
        def forward(self, input_ids, use_cache, logits_to_keep=0):
            assert use_cache and logits_to_keep == 1
            assert torch.equal(input_ids, prompt)
            return SimpleNamespace(logits=input_ids.float()[:, -logits_to_keep:, None])

    class Legacy(torch.nn.Module):
        def forward(self, input_ids, use_cache, **kwargs):
            assert use_cache and not kwargs
            return SimpleNamespace(logits=input_ids.float()[:, :, None])

    expected = torch.tensor([[3.0]])
    for model in (LastToken(), Legacy()):
        assert torch.equal(compare._logits(model, prompt), expected)


def test_local_hf_checkpoints(tmp_path, capsys):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    config = transformers.LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128, rope_theta=100000)
    model = transformers.AutoModelForCausalLM.from_config(config)
    for name in ("base", "a", "b"):
        with torch.no_grad():
            model.lm_head.weight[0, 0] += 0.01
        model.save_pretrained(tmp_path / name, safe_serialization=True)
        if name == "b":
            path = tmp_path / name / "config.json"
            config = json.loads(path.read_text())
            config.pop("rope_theta", None)
            config["rope_parameters"] = {"rope_type": "default", "rope_theta": 100000}
            path.write_text(json.dumps(config))
    compare.main(SMOKE + [
        "--base", str(tmp_path / "base"), "--a", str(tmp_path / "a"),
        "--b", str(tmp_path / "b"), "--local-files-only", "--dtype", "bfloat16",
        "--methods", "fused", "via_base",
    ])
    report = json.loads(capsys.readouterr().out)
    assert report["workload"]["synthetic_deltas"] is False
    assert report["workload"]["fresh_kv_cache"] is True
    assert report["workload"]["projection"] in ("logits_to_keep", "num_logits_to_keep")
    assert set(report["results"]) == {"fused", "via_base"}
    assert all(row["verified"] for row in report["results"].values())


def test_refuse_incompatible_model():
    base, other = compare.TinyLM(), compare.TinyLM()
    other.projection = torch.nn.Linear(32, 65)
    with pytest.raises(ValueError, match="architecture"):
        compare._compatible(base, other)
    base.register_buffer("offset", torch.ones(5))
    with pytest.raises(ValueError, match="buffers"):
        compare._compatible(base, compare.TinyLM())


def test_refuse_incomplete_pair():
    with pytest.raises(SystemExit):
        compare.main(["--a", "missing-second-checkpoint"])


def test_preflight_rejects_signed_zero_weight_change():
    model, ref = compare.TinyLM(), compare.TinyLM()
    with torch.no_grad():
        model.embedding.weight[0, 0] = 0.0
        ref.load_state_dict(model.state_dict())
        ref.embedding.weight[0, 0] = -0.0
    assert torch.equal(model.embedding.weight, ref.embedding.weight)
    with pytest.raises(AssertionError, match="weight mismatch"):
        compare._check(model, ref, None, None)


def test_shared_control_and_exclusive_pair(capsys):
    compare.main(SMOKE + ["--methods", "pair_shared", "pair"])
    pair_data = json.loads(capsys.readouterr().out)["results"]
    pair, shared = pair_data["pair"], pair_data["pair_shared"]
    assert pair["verified"] and shared["verified"]
    assert pair["pair_levels"] == 1
    assert pair["cache"]["resident_versions"] == []
    assert shared["pair_mode"] == "shared"
    assert pair["cache"]["resident_bytes"] < shared["cache"]["resident_bytes"]
    with pytest.raises(SystemExit):
        compare.main(SMOKE + ["--cuda-graph"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_and_eager_are_verified_separately(capsys):
    compare.main(["--device", "cuda", "--cuda-graph", "--methods", "resident", "pair",
                  "--repeats", "1", "--warmup", "1"])
    results = json.loads(capsys.readouterr().out)["results"]
    for route in results.values():
        assert route["verified"] and route["graph_ttft"]["verified"]
        assert route["graph_ttft"]["graphs"] == route["working_copies"]
        assert route["graph_ttft"]["samples"] == route["ttft"]["samples"] == 2
