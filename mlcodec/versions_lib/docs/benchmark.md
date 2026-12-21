# Measuring five ways to serve two fine-tunes

Install the PyTorch build for the test machine. In the package directory run
`python -m pip install ".[benchmark,test]"`. Use an otherwise idle GPU and the
same dtype and prompt IDs for every route.

| Route | What changes between requests | Memory tradeoff |
|---|---|---|
| `upload` | Copy a contiguous full checkpoint into a single model. CUDA uses pinned host RAM. | One model on the card, two full CPU sources. |
| `via_base` | Undo A and then apply B. | Two weight passes, one decoded delta at a time. |
| `fused` | Subtract A and add B in one pass over the weights. | Both decoded overflow streams can be live together. |
| `resident` | Select the model already holding the requested weights. | Two complete working models. |
| `pair` | Add or subtract the precomputed difference between A and B. | One extra compressed stream in addition to the ordinary deltas. |

## Quick check

```sh
python benchmarks/compare.py --device cpu --tiny-hf --warmup 1 --repeats 3
```

This checks an offline Llama with random weights and synthetic changes. Omitting
`--tiny-hf` runs a tiny causal attention model without Transformers. Passing only
`--base` uses a pretrained model with synthetic changes.

## Two real fine-tunes

```sh
python benchmarks/compare.py --device cuda --dtype float16 \
  --base HuggingFaceTB/SmolLM2-360M \
  --a trantam31/smollm2-360m-e2-pilot-lr1e-5 \
  --b trantam31/smollm2-360m-e2-pilot-lr5e-5 \
  --prompt-length 32 --warmup 3 --repeats 25 --output comparison.json
```

Use local directories and `--local-files-only` to repeat a fixed revision.
Each run uses a seeded 32-token prompt by default. Both independent checkpoint
loads and switch paths cast weights to the requested serving dtype. They must
agree on model configuration, parameter layout, tying and buffer contents.
The benchmark reads default Llama RoPE settings from nested checkpoint metadata
when using Transformers 4.57.

The preflight compares every parameter byte and the finite first-token logits
to the independent checkpoints for A, B and A again. Timed steps alternate
B and A. Each cycle yields two samples per metric. Timing starts after packing,
allocation and preflight. Switch latency and time to first token use separate
runs. TTFT includes the switch, forward pass, greedy selection and token
transfer to the host. Tokenization, queueing and network latency are excluded.
The prompt IDs already reside on the device. No attention cache crosses requests.

CUDA synchronizes at sample boundaries. The report gives p50 and p95 wall time
and peak allocated CUDA bytes during the measured runs. The latter includes
the live working set and PyTorch scratch allocations. It excludes host RAM,
unused allocator reservations and library allocations outside PyTorch.
An out-of-memory route is marked unverified. Reduce the workload or select
a subset using `--methods fused pair`. CPU reports leave the GPU memory fields
empty. Small sample counts are useful for correctness and rough comparisons
only. Repeat the experiment under representative request load before sizing a
service.
