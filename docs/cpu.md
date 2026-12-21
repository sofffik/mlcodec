# Tune CPU time to the first token

Switching uses the native decoder when available. Processing the prompt
uses PyTorch. Give each stage a separate thread limit and measure the
complete request. A faster switch alone may have little impact on a long
prompt.

## Check the installation offline

After installing the package, run these commands from the repository
root. The default model has one tiny attention layer and needs no
downloads, GPU or Transformers installation.

```sh
python benchmarks/cpu.py --threads 1 2 --switch-threads 2 --repeats 1
python benchmarks/cpu.py --threads 1 2 --switch-threads 2 --repeats 1 --compact
```

Use the tiny model to check that both implementations run. To choose a
thread count for a service, measure the deployed model on its host with a
representative prompt length.

## Measure local fine-tunes

Install the benchmark dependencies with `python -m pip install ".[benchmark]"`.
Use local directories containing compatible configurations and complete
safetensors checkpoints. See the [pilot checkpoint revisions](results.md#reproduce-the-check)
to repeat the SmolLM2 workload.

```sh
python benchmarks/cpu.py --base models/SmolLM2-360M \
  --a models/smollm2-360m-e2-pilot-lr1e-5 \
  --b models/smollm2-360m-e2-pilot-lr5e-5 \
  --dtype bfloat16 --threads 1 4 2 8 --switch-threads 4 \
  --prompt-length 32 --seed 17 --warmup 1 --repeats 3 --output cpu.json
```

Repeat the same command with `--compact` and a different output path
to measure the [compact pair](compact.md). This run builds the ordinary
exclusive pair, constructs an independent compact model and releases
the source store before timing. Both runs retain two independent
reference models to check correctness. [Chunked preparation](packing.md)
is enabled by default. Use `--no-streaming` to prepare in one input pass.

| Option | Equivalent application setting |
|---|---|
| `--threads` | Try each value as `torch.set_num_threads(n)`. In a service, set it once at process startup. |
| `--switch-threads` | Pass `cpu_threads=n` to `VersionStore`. This limits workers for eligible [native updates](native.md). |

## Read the JSON

- For each thread count the benchmark checks the parameter bits and
  final-position logits against the matching target models. It checks
  logits and greedy tokens again after every timed request. A mismatch
  aborts the run. The field `same_logits_as_first_setting` separately
  records whether reference logits also agree across thread counts.
- Each thread count runs twice, first in the supplied order and then
  in reverse. Each block starts on A, warms up, then measures
  `--repeats` round trips A → B → A. Three measured round trips per block
  give twelve samples per setting. Each sample starts with the same
  seeded input IDs and a fresh forward pass.
- `results` groups medians and 95th percentiles by thread count.
  `switch` ends as the requested weights become active. `prefill`
  includes the prompt forward pass and greedy selection. `ttft` spans
  both stages of the same request. Compute percentiles of the complete
  request directly. Adding the two stage percentiles can give a different
  value. The timers exclude packing, tokenization, queueing and validation.
- `storage.source_packed_bytes` includes both ordinary deltas and the
  direct pair. `storage.packed_bytes` counts the retained streams.
  `storage.working_plus_packed_bytes` adds the working model's parameters.
  Buffers, additional high-precision copies, reference models, allocation
  overhead and temporary arrays are outside this figure. Measure peak
  process memory separately.

Increase the repeat count on an otherwise idle machine to estimate tail
latency. Validate the chosen setting under expected concurrency because
multiple workers can compete for the same cores.
