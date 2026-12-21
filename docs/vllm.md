# Offline generation with vLLM

Use this experimental adapter to serve a batch with one set of weights, finish
it, then switch the same worker to another fine-tune. It targets the vLLM 0.30
[offline LLM API](https://docs.vllm.ai/en/v0.30.0/api/vllm/entrypoints/llm/#vllm.entrypoints.llm.LLM.apply_model).
The integration tests exercise real PyTorch layers through a small engine
double. A live vLLM GPU run is still required to validate a particular setup.

## Before you start

Use a separate Python environment with vLLM 0.30 and its compatible PyTorch
build. From the root of the checkout, install the package with safetensors.

```sh
python -m pip install 'vllm>=0.30,<0.31' '.[safetensors,test]'
```

Use two or more dense Llama or Qwen2 text checkpoints with the **same
architecture, tokenizer, vocabulary, non-parameter buffers and serving dtype**.
Use one GPU. Leave space outside vLLM's KV cache for a temporary copy of the
weights during construction, packed deltas and decoding scratch space. The
example starts with a 0.45 vLLM memory fraction. Tune it for the model and GPU.

## Try two fine-tunes

Run each export in its own process so the export engine releases the GPU.
Replace the paths below with local model directories.

```sh
python examples/vllm_offline.py export /models/tuned-a a.safetensors
python examples/vllm_offline.py export /models/tuned-b b.safetensors
python examples/vllm_offline.py run /models/base a.safetensors b.safetensors
```

vLLM may fuse Q, K and V projections and pad the vocabulary. The exporter uses
`LLM.apply_model` to read the **actual worker layout** after vLLM loads the
checkpoint. The resulting file contains full parameter tensors in this layout.
The adapter checks version metadata, selected architecture fields, every
parameter name, shape and dtype before adding a snapshot to `VersionStore`.
An ordinary Hugging Face safetensors file will be rejected. The checks cannot
establish tokenizer compatibility or verify non-parameter buffers.

The example switches from the base through both fine-tunes and back. It prints
greedy token IDs for comparison with the independent exports and checks that
the restored base produces the original output. To run the two-process check
for one fine-tune automatically, use matching local checkpoints.

```sh
MLCV_VLLM_BASE=/models/base MLCV_VLLM_TUNED=/models/tuned-a \
  python -m pytest -q tests/test_vllm.py -k live_vllm
```

This check compares one prompt. For a real evaluation, compare a representative
set of prompts with independently loaded models on the same hardware.

## Execution contract

- Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` before importing vLLM. Use one
  in-process worker, `distributed_executor_backend="uni"`, `enforce_eager=True`
  and `enable_prefix_caching=False`. The [example](../examples/vllm_offline.py)
  sets these options. The adapter checks vLLM's engine configuration and
  [in-process client](https://docs.vllm.ai/en/v0.30.0/api/vllm/v1/engine/core_client/#vllm.v1.engine.core_client.InprocClient).
  These details may change in other vLLM versions.
- Attach `OfflineVersions(llm)` once to a fresh base engine. Construction
  repacks its 16-bit parameters into a flat allocation. Keep CUDA graphs,
  weight offload, speculation, quantization, LoRA and KV transfer disabled.
  Never run external weight reloads, sleep/wake cycles or direct calls to
  the engine after attachment.
- Register each snapshot with `worker.add(name, path)`. Submit every batch
  through `worker.generate(name, prompts, sampling_params)`. Pass `None` for
  the base. The adapter refuses overlapping calls, checks for unfinished
  requests and synchronizes CUDA across switch boundaries. The lock only
  covers calls through this adapter.
- No request can straddle a switch. If generation or a weight update fails,
  restart the engine. This adapter excludes API servers, asynchronous or
  streaming requests and distributed workers.
