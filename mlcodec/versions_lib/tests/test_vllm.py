"""Exercise the adapter with real PyTorch weights and an in-process vLLM API double."""
from types import SimpleNamespace as Namespace

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")

from mlcodec_versions import VersionError
from mlcodec_vllm import OfflineVersions, export_worker_weights


class InprocClient:
    pass


class LlamaForCausalLM(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.qkv_proj = torch.nn.Linear(3, 9, dtype=torch.float16, bias=False)
        self.qkv_proj.weight.data.fill_(value)
        self.proj = torch.nn.Linear(9, 1, dtype=torch.float16, bias=False)
        self.proj.weight.data.fill_(1)
        self.eval()

    def forward(self, x):
        return self.proj(self.qkv_proj(x))


class EngineDouble:
    def __init__(self, value):
        self.model = LlamaForCausalLM(value)
        self.busy = False
        self.finished = True
        self.callbacks = 0
        self.config = Namespace(
            model_config=Namespace(enforce_eager=True, quantization=None,
                                   hf_config=Namespace(model_type="llama", vocab_size=512)),
            parallel_config=Namespace(world_size_across_dp=1, distributed_executor_backend="uni"),
            cache_config=Namespace(enable_prefix_caching=False),
            offload_config=Namespace(uva=Namespace(cpu_offload_gb=0),
                                     prefetch=Namespace(offload_group_size=0)),
            lora_config=None, speculative_config=None, kv_transfer_config=None)
        self.llm_engine = Namespace(engine_core=InprocClient(), vllm_config=self.config,
                                    has_unfinished_requests=lambda: self.busy)

    def apply_model(self, fn):
        self.callbacks += 1
        return [fn(self.model)]

    def generate(self, prompts, *, sampling_params, use_tqdm):
        assert use_tqdm is False
        with torch.inference_mode():
            output = self.model(torch.tensor(prompts, dtype=torch.float16))
        return [Namespace(finished=self.finished, value=y.item()) for y in output]


def test_worker_snapshot_cycle(tmp_path):
    engine = EngineDouble(1)
    versions = OfflineVersions(engine)
    with pytest.raises(VersionError, match="already attached"):
        OfflineVersions(engine)
    for k, value in (("a", 2), ("b", -1)):
        path = tmp_path / (k + ".safetensors")
        export_worker_weights(EngineDouble(value), path)
        assert versions.add(k, path)["missing"] == 0
    with pytest.raises(VersionError, match="fresh engine"):
        export_worker_weights(engine, tmp_path / "mixed")
    for name, expected in [(None, 27), ("a", 54), ("b", -27), (None, 27)]:
        result = versions.generate(name, [[1, 1, 1]], None, verify=True)
        assert result[0].value == expected


@pytest.mark.parametrize("reason", ["eager", "cache", "parallel", "offload", "lora", "worker", "busy"])
def test_rejects_unsupported_execution_before_worker_access(reason):
    llm = EngineDouble(1)
    cfg = llm.config
    if reason == "eager":
        cfg.model_config.enforce_eager = False
    elif reason == "cache":
        cfg.cache_config.enable_prefix_caching = True
    elif reason == "parallel":
        cfg.parallel_config.world_size_across_dp = 2
    elif reason == "offload":
        cfg.offload_config.uva.cpu_offload_gb = 1
    elif reason == "lora":
        cfg.lora_config = object()
    elif reason == "worker":
        llm.llm_engine.engine_core = object()
    else:
        llm.busy = True
    with pytest.raises(VersionError):
        OfflineVersions(llm)
    assert llm.callbacks == 0


def test_rejects_incompatible_weights(tmp_path):
    engine = EngineDouble(1)
    adapter = OfflineVersions(engine)
    path = tmp_path / "test.safetensors"
    source = EngineDouble(2)
    source.config.model_config.hf_config.vocab_size += 1
    export_worker_weights(source, path)
    with pytest.raises(VersionError, match="incompatible snapshot"):
        adapter.add("bad", path)
    for kind in ("packed parameter names", "shape or dtype"):
        state = source.model.state_dict()
        if kind == "packed parameter names":
            state["q_proj.weight"] = state.pop("qkv_proj.weight")
        else:
            state["qkv_proj.weight"] = state["qkv_proj.weight"].float()
        safetensors.save_file(state, str(path), metadata=adapter._signature)
        with pytest.raises(VersionError, match=kind):
            adapter.add("bad", path)
    with pytest.raises(VersionError, match="unknown version"):
        adapter.generate("bad", [[1, 1, 1]], None)


def test_rejects_mutation_during_generation_and_unfinished_outputs():
    llm = EngineDouble(1)
    worker = OfflineVersions(llm)
    prompts = [[1, 1, 1]]
    original = llm.generate

    def generate(*args, **kwargs):
        with pytest.raises(VersionError, match="another operation"):
            worker.generate(None, prompts, None)
        return original(*args, **kwargs)
    llm.generate = generate
    worker.generate(None, prompts, None)
    llm.busy = True
    with pytest.raises(VersionError, match="unfinished requests"):
        worker.generate(None, prompts, None)
    llm.busy = False
    llm.finished = False
    with pytest.raises(VersionError, match="unfinished outputs"):
        worker.generate(None, prompts, None)
    llm.finished = True
    with pytest.raises(VersionError, match="restart"):
        worker.generate(None, prompts, None)


def test_live_vllm(tmp_path):
    """Opt in with two local, matching checkpoints and a vLLM CUDA environment."""
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    base = os.environ.get("MLCV_VLLM_BASE")
    tuned = os.environ.get("MLCV_VLLM_TUNED")
    if not base or not tuned:
        pytest.skip("set MLCV_VLLM_BASE and MLCV_VLLM_TUNED for the real vLLM check")
    example = Path(__file__).resolve().parents[1] / "examples" / "vllm_offline.py"

    def run(action, model):
        cmd = [sys.executable, str(example), action, model, str(tmp_path / "worker.safetensors")]
        out = subprocess.check_output(cmd, text=True, timeout=900)
        return [json.loads(line.split("=", 1)[1]) for line in out.splitlines()
                if line.startswith("GREEDY_TOKEN_IDS=")]

    reference, = run("export", tuned)
    before, switched, restored = run("run", base)
    assert switched == reference
    assert restored == before
