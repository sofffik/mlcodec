"""Smoke-test the benchmark on a real forward pass and local HF checkpoints."""
import importlib.util
import json
from pathlib import Path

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
        assert pair["cache"]["pair_switches"] == 6
        assert pair["cache"]["packed_bytes"] == pair["pair_bytes"] + sum(pair["delta_bytes"].values())
    assert report["results"]["resident"]["working_copies"] == 2
    assert report["results"]["upload"]["pinned_host"] is False
    for result in report["results"].values():
        assert result["verified"]
        for key in ("switch", "ttft"):
            stats = result[key]
            assert stats["p95_ms"] >= stats["p50_ms"] >= 0
            assert stats["samples"] == 2
            assert stats["peak_allocated_bytes"] is None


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
