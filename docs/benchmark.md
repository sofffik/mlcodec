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
| `pair` | Add or subtract the precomputed difference between A and B. | One active shortcut replaces the two ordinary streams. |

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
allocation and preflight. Each cycle alternates which metric runs first. TTFT includes the switch, forward pass, greedy selection and token
transfer to the host. Tokenization, queueing and network latency are excluded.
The prompt IDs already reside on the device. No attention cache crosses requests.

A switch waits for the current CUDA stream. Reading the chosen token on the host finishes a TTFT sample. The report gives p50 and p95 wall time
and peak allocated CUDA bytes during the measured runs. The latter includes
the live working set and PyTorch scratch allocations. It excludes host RAM,
unused allocator reservations and library allocations outside PyTorch.
An out-of-memory route is marked unverified. Reduce the workload or select
a subset using `--methods fused pair`. CPU reports leave the GPU memory fields
empty. Small sample counts are useful for correctness and rough comparisons
only. Repeat the experiment under representative request load before sizing a
service.


## Measure an exclusive pair

The Colab comparison selects an additional `pair_shared` control. The control
uses the older compact shortcut and retains both ordinary deltas. Both modes
use the same optimized forward. To repeat the comparison on two local fine-tunes
with the same base and dtype, run the following from the package directory.

```sh
python benchmarks/compare.py --device cuda --dtype float16 \
  --base models/base --a models/a --b models/b --local-files-only \
  --methods pair_shared pair resident --cuda-graph --repeats 25 --output pair.json
```

Repeat with `--reverse-order` to check for drift. Without the extra control,
`--pair-mode shared` selects the old storage policy for the `pair` route.
In 0.2.2 the CUDA `pair` route in exclusive mode and the `upload` baseline
[prepare a flat model on CPU](cache.md#start-a-pair-with-one-gpu-weight-buffer)
and transfer it once. Check `host_staged` in the report. The shared control
and other routes retain their original setup. Compare setup peaks separately
from steady-state throughput. The CUDA peak counters reset between setup,
preflight correctness checks, warm switching and first-token measurements.
Each peak includes all live allocations during that phase. Host RAM and
allocator reservations are outside these CUDA allocation figures.

For the FP16 checkpoints in the notebook, the shared configuration keeps
236,842,741 + 332,053,222 + 300,269,956 bytes of deltas resident. The
single-level shortcut has 361,821,120 one-byte values, 1,413,364 bytes of
offsets and 6,878,804 two-byte exceptions. This totals 376,992,092 bytes.
The 723,642,240-byte working buffer is common to both configurations.
The prepared pair therefore transfers 1,100,634,332 bytes of weights and
packed data. This excludes buffers, activations, scratch, KV cache and
framework memory.
Only the CUDA measurements show the actual allocated peaks.

## First-token inference

`prefill` uses the full prompt and returns a fresh KV cache. Supported
causal language models apply the vocabulary projection only at the last
position. Older models retain their full projection. Use unpadded or
left-padded inputs and the appropriate attention mask. Compare routes with
the same projection setting and prompt.

```python
from mlcodec_first_token import prefill

store.add_pair("a", "b")
store.prepare_pair("a", "b")
store.use("b")
output = prefill(store.model, input_ids)
next_token = output.logits[:, -1, :].argmax(-1)
```

Keep the model on B until generation finishes. Never reuse the returned
cache for a different version. With an unpadded fixed-size batch and only
a greedy first token to return, try the experimental capture path.

```python
from mlcodec_first_token import FirstTokenGraph

predict = FirstTokenGraph(store.model, input_ids)
store.use("a")
first = predict(input_ids)
store.use("b")
second = predict(other_ids)  # same shape, dtype and device
```

Construct this helper after creating the store. Use an eval model with stable
tensor addresses on one stream. Replay recomputes the prompt and returns
independent token IDs. It does not expose a cache for continuing generation.
The benchmark's `--cuda-graph` option records graph TTFT separately after
eager measurements. It checks full final logits and greedy tokens for both
versions and an altered prompt. Failed captures are marked unverified. Graph
memory includes the private replay pool's live allocations. Capture time is
outside the warmed measurements.
