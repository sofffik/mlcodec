"""Check CPU timing boundaries, independent references and compact lifetime."""
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import cpu
    return cpu


SMOKE = ["--warmup", "0", "--repeats", "1", "--prompt-length", "4"]


def test_offline_threads_and_per_request_clocks(cpu, tmp_path, monkeypatch, capsys):
    # Four blocks, each with two warmup and two measured requests.
    ticks = iter(i * 10_000_000 + phase for i in range(16)
                 for phase in (0, 2_000_000, 5_000_000))
    monkeypatch.setattr(cpu, "time", SimpleNamespace(perf_counter_ns=lambda: next(ticks)))
    rng = torch.random.get_rng_state()
    previous = torch.get_num_threads()
    out = tmp_path / "test.json"
    cpu.main(["--threads", "1", "2", "--switch-threads", "3", "--warmup", "1",
              "--repeats", "1", "--seed", "31", "--output", str(out)])
    assert torch.get_num_threads() == previous and torch.equal(rng, torch.random.get_rng_state())
    report = json.loads(out.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["workload"]["thread_order"] == [1, 2, 2, 1]
    assert report["workload"]["seed"] == 31
    assert report["environment"]["switch_threads"] == 3
    assert report["environment"]["transformers"] is None
    storage = report["storage"]
    assert storage["packed_bytes"] == sum(storage["source_delta_bytes"].values()) + storage["pair_bytes"]
    assert storage["working_plus_packed_bytes"] == storage["weight_bytes"] + storage["packed_bytes"]
    assert set(report["results"]) == {"1", "2"}
    for row in report["results"].values():
        assert row["verified"] and set(row["tokens"]) == {"a", "b"}
        for metric, ms in (("switch", 2), ("prefill", 3), ("ttft", 5)):
            assert row[metric] == {"p50_ms": ms, "p95_ms": ms, "samples": 4}
    assert next(ticks, None) is None


def test_compact_releases_original_before_measurement(cpu, monkeypatch, capsys):
    original_route, original_measure = cpu.compare._route, cpu._measure
    refs = []

    def route(*args, **kwargs):
        switch, details, source = original_route(*args, **kwargs)
        refs.extend((weakref.ref(source), weakref.ref(source.model)))
        return switch, details, source

    def measure(*args, **kwargs):
        assert len(refs) == 2 and all(ref() is None for ref in refs)
        return original_measure(*args, **kwargs)

    monkeypatch.setattr(cpu.compare, "_route", route)
    monkeypatch.setattr(cpu, "_measure", measure)
    cpu.main(SMOKE + ["--compact", "--threads", "1", "--dtype", "bfloat16"])
    report = json.loads(capsys.readouterr().out)
    assert report["results"]["1"]["verified"]
    storage = report["storage"]
    assert storage["packed_bytes"] == storage["compact"]["packed_bytes"]
    assert storage["packed_bytes"] < storage["source_packed_bytes"]


def test_reject_changed_logits_after_preflight(cpu, monkeypatch):
    original, previous = cpu.compare._logits, torch.get_num_threads()
    calls = 0

    def changed(model, ids):
        nonlocal calls
        calls += 1
        logits = original(model, ids)
        # Two references and three switch checks precede the first request.
        return logits + 1 if calls > 5 else logits

    monkeypatch.setattr(cpu.compare, "_logits", changed)
    with pytest.raises(AssertionError, match="first-token mismatch"):
        cpu.main(SMOKE + ["--threads", "2"])
    assert torch.get_num_threads() == previous


@pytest.mark.parametrize("flags", [
    ["--a", "orphan"], ["--threads", "0"], ["--threads", "1", "1"],
    ["--switch-threads", "257"], ["--warmup", "-1"], ["--repeats", "0"],
])
def test_reject_invalid_workload(cpu, flags):
    with pytest.raises(SystemExit) as exc:
        cpu.main(flags)
    assert exc.value.code == 2
