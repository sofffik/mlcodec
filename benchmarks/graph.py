"""Compare the direct star and a version tree on two local checkpoints."""
import argparse
import json
import time

import torch

from compare import _models, _check, _logits
from mlcodec_versions import VersionStore
from mlcodec_graph import VersionGraph


@torch.no_grad()
def compare_graph(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    base, targets, ids = _models(args)
    store = VersionStore(base)
    for name, model in targets.items():
        store.add(name, dict(model.named_parameters()), verify=False, streaming=True)
    start = time.perf_counter()
    graph = VersionGraph.from_store(store)
    elapsed = time.perf_counter() - start
    sources = {None: base, **targets}
    references = {k: _logits(model, ids) for k, model in sources.items()}
    route = ["a", "b", None, "b", "a", None]
    for name in route:
        graph.use(name, verify=True)
        _check(graph.model, sources[name], ids, references[name])
    assert store.current is None
    return dict(verified=True, dtype=args.dtype, values=store.n, build_seconds=elapsed,
                route=route, graph=graph.summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base")
    parser.add_argument("--a")
    parser.add_argument("--b")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.set_defaults(seed=17, prompt_length=32, tiny_hf=False, local_files_only=True)
    args = parser.parse_args()
    if any((args.base, args.a, args.b)) and not all((args.base, args.a, args.b)):
        parser.error("use --base, --a, and --b together")
    print(json.dumps(compare_graph(args), indent=2))
