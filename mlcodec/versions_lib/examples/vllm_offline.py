"""Export and run in separate processes. See docs/vllm.md."""
import argparse
import json
import os

# Set this before importing vLLM. Model access must stay in this process.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "run"])
    parser.add_argument("model", help="fine-tune to export or base model to serve")
    parser.add_argument("snapshots", nargs="+")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--memory", type=float, default=0.45)
    args = parser.parse_args()
    if args.action == "export" and len(args.snapshots) != 1:
        parser.error("export expects exactly one output file")

    from vllm import LLM, SamplingParams
    from mlcodec_vllm import OfflineVersions, export_worker_weights

    llm = LLM(model=args.model, enforce_eager=True, enable_prefix_caching=False,
              tensor_parallel_size=1, distributed_executor_backend="uni",
              dtype="float16", gpu_memory_utilization=args.memory,
              max_model_len=1024, seed=0, trust_remote_code=False)
    params = SamplingParams(temperature=0, max_tokens=16)
    if args.action == "export":
        export_worker_weights(llm, args.snapshots[0])
        ref = llm.generate([args.prompt], sampling_params=params, use_tqdm=False)[0].outputs[0]
        print("GREEDY_TOKEN_IDS=" + json.dumps(list(ref.token_ids)))
        return

    worker = OfflineVersions(llm)
    for path in args.snapshots:
        print(worker.add(path, path))
    base_ids = None
    for version in [None, *args.snapshots, None]:
        output = worker.generate(version, [args.prompt], params, verify=True)[0].outputs[0]
        print(version or "base", output.text)
        print("GREEDY_TOKEN_IDS=" + json.dumps(list(output.token_ids)))
        if version is None:
            if base_ids is not None and list(output.token_ids) != base_ids:
                raise RuntimeError("greedy base output changed after restoration")
            base_ids = list(output.token_ids)


if __name__ == "__main__":
    main()
