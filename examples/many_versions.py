"""Build 100 tiny versions on CPU and route requests using only three of them."""
import json
from pathlib import Path
import tempfile

import torch

from mlcodec_batching import VersionBatcher
from mlcodec_planner import plan_switches
from mlcodec_serving import prepare_serving
from mlcodec_versions import VersionStore


def base():
    # The first eight rows form a single block of 1024 values.
    return torch.nn.Embedding.from_pretrained(torch.ones(512, 128, dtype=torch.float16)).eval()


def build_archive(path):
    store = VersionStore(base(), cache_bytes=32 * 1024)
    for name in range(100):
        w = store.model.weight.detach().clone()
        w[:8].fill_(name + 2)
        store.add(name, {"weight": w}, verify=False)
    # A short trace from a previous run. The current model stays on the base.
    plan = plan_switches(store, [0, 1, 0, 1, 2, 0, 1], max_pairs=1)
    report = plan.apply(store)
    assert report["pair_count"] == 1
    store.save(path, include_pairs=True)
    return store.pair_info()[0]


@torch.inference_mode()
def predict(model, ids):
    index = torch.tensor(ids, device=model.weight.device)
    return model(index)[:, 0].tolist()


def run(path, *, lookahead, replicas=0):
    model = base()
    store = VersionStore.load(model, path, names=[0, 1, 2], cache_bytes=32 * 1024, mapped=True)
    assert len(store.versions) == 3 and len(store.pair_info()) == 1
    if replicas:
        policy = prepare_serving(store, [0, 1, 0, 2, 0, 1], max_pairs=1,
                                 extra_model_bytes=replicas * model.weight.nbytes)
    else:
        policy = store
    worker = VersionBatcher(policy, predict, lookahead=lookahead, max_batch_size=3)
    trace = [0, 1, 0, 2, 1, 0]
    outputs = worker.run(zip(trace, range(len(trace))))
    assert outputs == [float(name + 2) for name in trace]
    assert store.cache_info()["resident_bytes"] <= store.cache_bytes
    return {"outputs": outputs, "version_selections": worker.switches,
            "batches": worker.batches, "replicas": policy.summary()["replicas"] if replicas else []}


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "many.mlcv"
        pair = build_archive(path)
        fifo = run(path, lookahead=1)
        grouped = run(path, lookahead=6)
        replica = run(path, lookahead=6, replicas=1)
        assert fifo["outputs"] == grouped["outputs"] == replica["outputs"]
        assert (fifo["version_selections"], grouped["version_selections"]) == (6, 3)
        print(json.dumps(dict(versions=100, loaded=3, archive_bytes=path.stat().st_size,
                              pair_before_save=pair, fifo=fifo, grouped=grouped, replica=replica),
                         indent=2))


if __name__ == "__main__":
    main()
