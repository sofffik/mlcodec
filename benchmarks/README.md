# Offline codec benchmark harness

Public-style, offline benchmark for `mlcodec` and optional lossless competitors.

There are two harnesses:

- `run_benchmark.py`: synthetic single tensors, deterministic and fully offline.
- `run_checkpoint_benchmark.py`: real `.safetensors` files, optional delta references,
  and generated Adam-like optimizer states derived from those files.

This directory is intentionally self-contained: the synthetic harness uses only the
standard library plus numpy (already required by `mlcodec`), and writes a small
JSON report under `benchmarks/results/`. Nothing is downloaded. The checkpoint
harness reads local files you supply and writes only its JSON report.

Status: prototype harness for a prototype package. The name is not
final (licence: LICENSE.md), so this is written to be shippable later with minimal edits.

---

## Quick start

From the checkout root:

```bash
python benchmarks/run_benchmark.py
```

That runs all five cases, 3 measured repetitions each, 4 threads, mlcodec fast
profile (`level=0`), default seed `20261124`, and writes
`benchmarks/results/benchmark_<UTC>.json`. A short table is printed to stdout;
use `--json-stdout` to print the full JSON instead.

Useful options:

```bash
python benchmarks/run_benchmark.py --help
python benchmarks/run_benchmark.py --cases fp32_single fp16_single --reps 5
python benchmarks/run_benchmark.py --scale 0.1 --threads 1 --level 1
python benchmarks/run_benchmark.py --output benchmarks/results/local.json
```

Optional competitors are detected with `importlib.util.find_spec` and skipped
when absent:

| codec | detection | if unavailable |
|---|---|---|
| `zstandard` (zstd) | local import | row has `status: "skipped"` with a local-install note |
| `zipnn` | local import | row has `status: "skipped"` with a local-install note |
| `openzl` | placeholder | `status: "unavailable"`; no stable Python API assumed |
| `fm_delta_ulpack` | placeholder | `status: "unavailable"`; research code, no stable package |

The harness never runs `pip` and does not need network access. Installing
optional packages beforehand is the user's responsibility. Note that `zipnn`
itself pulls torch/safetensors. The bf16 row decodes as real `bfloat16` and
compares the underlying `int16` bit view; torch is imported only if it owns the
decoded tensor.

---

## Clean Docker runner (with ZipNN)

`Dockerfile` builds a small Linux x86-64 runner with gcc, CPU-only torch and a
locally built `zipnn` wheel. It is for checks before publication, not a claimed
public benchmark runner.

```bash
docker build -t mlcodec-bench:local benchmarks
docker run --rm \
  -v "$PWD:/workspace:ro" \
  -v "$PWD/benchmarks/results:/results" \
  -e PYTHONPATH=/workspace \
  -e FDL4_LIB_DIR=/tmp/fdl4lib \
  mlcodec-bench:local sh -c \
  'mkdir -p /tmp/fdl4lib && \
   gcc -shared -O3 -fPIC -pthread -fvisibility=hidden -o /tmp/fdl4lib/libfdl4.so /workspace/src_c/fdl4.c && \
   python benchmarks/run_benchmark.py --cases fp32_single fp32_delta fp16_in_fp32 fp16_single bf16_finetune \
     --scale 0.1 --reps 3 --output /results/docker-zipnn.json'
```

The checkout is mounted read-only; `FDL4_LIB_DIR` points at a `.so` compiled
inside the container, so the Windows DLL in the checkout is untouched. CPU
torch keeps the image smaller than a CUDA wheel.

Local smoke result (`--scale 0.1`, 3 repetitions, 800,000-byte cases, all rows
`exact=true`); full report in `results/docker-zipnn.json`:

| case | mlcodec | zstd | ZipNN |
|---|---:|---:|---:|
| `fp32_single` | 0.8314 | 0.9262 | 0.8314 |
| `fp32_delta` | 0.5945 | 0.9261 | 0.6591 |
| `fp16_in_fp32` | 0.4233 | 0.5886 | 0.4251 |
| `fp16_single` | 0.8463 | 0.9193 | 0.8461 |
| `bf16_finetune` | 0.4748 | 0.7808 | 0.5486 |

These are smaller, shorter runs on the developer's machine; treat them as a
reproducibility check, not as a replacement for full-size published numbers.

---

## Decoder A/B (`READ8` and `SHORT8` experiments, withdrawn in 0.2.7)

> The two compile-time switches no longer exist in `src_c`; `run_decode_ab.py --switch` needs a 0.2.6 source tree.

`run_decode_ab.py` compiles `src_c/fdl4.c` with `-DREAD8=0/1/2` or
`-DSHORT8=0/1`, runs the bundled self-test on one raw tensor, and checks that
all variants produce the same compressed bytes (`code_hash`) and `BIT-EXACT`
output. The default build keeps `READ8=0` and uses `SHORT8=1` for single decode.
Use `--switch` to choose the compile-time switch under test; pass `--threads 1`
for byte-identity checks, because the multithreaded encoder writes block payloads
in completion order and its `code_hash` is not stable across runs.

```bash
docker run --rm \
  -v "$PWD:/workspace:ro" \
  -v "$PWD/benchmarks/results:/results" \
  mlcodec-bench:local \
  python benchmarks/run_decode_ab.py \
    --target /path/to/x_t16.bin \
    --variants 0 1 2 --threads 1 4 --launches 5 --reps 20 \
    --output /results/decode-ab.json
```

Local result on `t16.bin` (single/turbo, gcc 14.2.0, 5 launches x best-of-20,
alternating order): all variants had `identical_code=True` and
`code_hash=2b5f74d4fa59d1ce`. Median decode MB/s was 2258 / 2246 for `READ8=0`
at 1 / 4 threads, 1320 / 1354 for `READ8=1`, and 2322 / 2003 for `READ8=2`.
The eight-state variants were not adopted; see `../PERFORMANCE.md`.

The accepted `SHORT8` A/B used the same harness with `--switch SHORT8 --variants 0 1`.
On 70 M float16 values, 1 thread, 7 launches x best-of-20, alternating order,
`benchmarks/results/short8-ab-single.json` and `short8-ab-delta.json` both had
`identical_code=True`. Single decode median improved from 2375 to 2563 MB/s
(0.842 -> 0.780 ns/value). Delta decode used the unchanged path.

---

## Real checkpoints

```bash
python benchmarks/run_checkpoint_benchmark.py \
    --pair target.safetensors=base.safetensors \
    --output benchmarks/results/checkpoints-local.json

python benchmarks/run_checkpoint_benchmark.py \
    --discover path/to/checkpoints \
    --max-mb 64 --max-tensors 12 --steps 1000
```

`--pair` may be repeated. `--discover` pairs `*.safetensors` files that share a
prefix and have consecutive step numbers in their names. For each pair the script
times `st.compress_file`/`st.decompress_file` (bit-exact SHA-256 check) and zstd /
ZipNN byte-mode baselines. It also generates an Adam-like state (weights plus
`exp_avg` and `exp_avg_sq`) from the target model, capped by `--max-mb` and
`--max-tensors`, and times full `torch_save`/`torch_load` single and delta paths.
The generated optimizer state is not from the real training run; it exists to
measure the wrapper and delta behaviour across several models and spacings.

A local smoke run on Pythia-70m step 101000 against step 100000 produced
`benchmarks/results/checkpoints-local.json`: mlcodec 30.3% at 106/41 MB/s,
zstd level 3 58.5% at 63/329 MB/s, both bit-exact; generated optimizer state
single 83.0%, delta 61.3%, delta 174/343 MB/s.

### Torch checkpoint pairs (spacing study)

`--pt-pair TARGET[=BASE]` loads local `.pt` files with
`torch.load(..., weights_only=True)`, so no pickled code is executed. If `BASE`
is present, the target is delta-coded against it. Byte codecs still compress
the whole `.pt` file; mlcodec rates are over tensor bytes and that difference
is recorded in the report. One untimed warmup is used for every codec.

```bash
docker run --rm \
  -v "$PWD:/workspace:ro" \
  -v "C:/tmp/sm_wm:/sm_wm:ro" \
  -v "$PWD/benchmarks/results:/results" \
  -e PYTHONPATH=/workspace -e FDL4_LIB_DIR=/tmp/fdl4lib \
  mlcodec-bench:local sh -c \
  'mkdir -p /tmp/fdl4lib && \
   gcc -shared -O3 -fPIC -pthread -o /tmp/fdl4lib/libfdl4.so /workspace/src_c/fdl4.c && \
   python benchmarks/run_checkpoint_benchmark.py \
     --pt-pair "/sm_wm/train_v20c/wm_v19_ep01.pt=/sm_wm/train_v20c/wm_v19_ep00.pt" \
     --pt-pair "/sm_wm/train_v20c/wm_v19_ep08.pt=/sm_wm/train_v20c/wm_v19_ep00.pt" \
     --pt-pair "/sm_wm/train_v22_B/wm_v19_ep01.pt=/sm_wm/train_v22_B/wm_v19_ep00.pt" \
     --pt-pair "/sm_wm/train_v22_B/wm_v19_ep05.pt=/sm_wm/train_v22_B/wm_v19_ep00.pt" \
     --steps 1 --reps 3 --threads 4 --output /results/checkpoints-pt-multi.json'
```

`benchmarks/results/checkpoints-pt-multi.json` contains four bit-exact rows
(two model families, spacings 1, 8, 1 and 5 epochs; 3 repetitions) plus four
generated optimizer cases. Size ratios were stable; local encode timings were
noisy, so the table uses best encode and median decode.

| target vs base | spacing | mlcodec | zstd | ZipNN | generated optimizer single / delta |
|---|---:|---:|---:|---:|---:|
| v20c ep01 vs ep00 | 1 | 75.6% | 91.9% | 82.8% | 93.6% / 71.7% |
| v20c ep08 vs ep00 | 8 | 82.5% | 92.4% | 83.2% | 94.1% / 71.6% |
| v22_B ep01 vs ep00 | 1 | 81.0% | 92.3% | 83.1% | 94.1% / 71.8% |
| v22_B ep05 vs ep00 | 5 | 83.5% | 92.6% | 83.4% | 93.7% / 71.7% |

ZipNN is byte-mode (`bytearray_dtype=float32`, method `AUTO`) on the `.pt` file
bytes, with private input buffers because ZipNN 0.5.4 mutates its input. It is
not a tensor-aware delta baseline. OpenZL and FM-Delta/ULPack remain explicit
unavailable columns: no stable Python package was installed. This is one
machine, two local model families and generated optimizer states, not an
independent public study.

---

## Cases

All cases are deterministic. `--seed` is the base seed; per-case seeds are
`seed + offset` (and `seed + delta_offset` for the fine-tune draw) and are
recorded in the JSON. Default shapes use about 32 MB per measured case and
about 40 MB across the whole run.

| case | dtype | elements at `scale=1` | raw bytes | reference tensor | what it models |
|---|---|---:|---:|---|---|
| `fp32_single` | float32 | 2,000,000 | 8,000,000 | no | plain base weights, `N(0, 0.02)` |
| `fp32_delta` | float32 | 2,000,000 | 8,000,000 | yes | fine-tune `base*1.0003 + N(0,1e-4)` against the base |
| `fp16_in_fp32` | float32 | 2,000,000 | 8,000,000 | no | fp16-representable values stored in fp32 containers |
| `fp16_single` | float16 | 4,000,000 | 8,000,000 | no | true 16-bit weights |
| `bf16_finetune` | bfloat16 (compared as int16 bits) | 4,000,000 | 8,000,000 | yes | bf16 fine-tune of `N(0,0.02)` base: `base*1.05 + N(0,0.002)` |

`fp16_in_fp32` is an extra diagnostic case; it is not one of the published
rows in `../README.md`.

---

## Methodology

1. **Bit-exact round trip.** Every measured codec must return exactly the
   source bytes. For byte codecs this is `bytes` equality; for `mlcodec` the
   decoded array is converted with `.tobytes()` and compared to the same
   pre-built byte view of the source. `exact` is a boolean in every measured
   row; a mismatch is reported, not hidden. A harness-level BLAKE2b-128 digest
   of the input is recorded per case so runs can be compared.

2. **Input copies are excluded and inputs are isolated.** Target arrays and
   their `.tobytes()` views (and reference arrays/views for delta cases) are
   created *before* any timer starts. Each codec gets its own deep copy, so a
   competitor cannot modify another codec's input. ZipNN 0.5.4 writes into the
   bytes object passed to `compress`; private fresh buffers are prepared before
   timing and handed out per call, so its mutations cannot corrupt the pristine
   comparison bytes or its own later repetitions. Only one `compress` call and
   one `decompress` call are timed with `time.perf_counter()`. Output-to-bytes
   conversion, size lookup and exactness checks happen after the timer stops.
   Copies *inside* a third-party library (including ZipNN's own XOR/delta path)
   are necessarily included and are noted in the JSON.

3. **Interleaved A/B.** Per case, all runnable codecs are warmed up once
   (untimed), then each repetition visits them in order
   `mlcodec → zstd → zipnn`; on odd repetitions the order is reversed. This
   reduces bias from CPU frequency drift or cache warming. Warm-up count is
   configurable with `--warmup`.

4. **Median and best.** Default `--reps 3`. Reported `seconds` and
   `*_mb_per_s` each contain `median` and `best`; `best` is the minimum
   measured seconds (equivalently the maximum throughput). Throughput is
   derived as `raw_bytes / 1e6 / seconds` — **1 MB = 1,000,000 bytes** — using
   the same median/best seconds, so it is not an independent statistic.

5. **Fixed seeds and shapes.** No randomness from the clock. Shapes, element
   counts, seeds and the generation formulas above are fixed; `--scale`,
   `--seed` and `--cases` are recorded in `configuration` so a report can be
   compared or replayed.

6. **Environment capture.** Each report records UTC timestamp, Python version
   and executable, platform/system/machine, CPU model and logical core count,
   relevant environment variables (e.g. `FDL4_LIB_DIR`, `OMP_NUM_THREADS`),
   the full argv, and package versions from `importlib.metadata` (including
   versions of optional/torch packages found locally without importing them).

7. **Small, temporary artifacts.** No tensor or checkpoint file is written.
   The JSON report is written through a `tempfile.mkstemp` file in the output
   directory and `os.replace`d into place, so an interrupted run cannot leave a
   half-written report.

8. **Size ratio** is `compressed bytes / raw source bytes` for the target
   tensor (lower is smaller). For reference-aware cases, the base tensor is
   assumed to already exist on both sides and is *not* counted in the raw
   bytes — the same convention used for delta checkpoints.

### JSON shape

```
schema, timestamp, environment{python,platform,cpu,packages,...},
configuration{repetitions,warmup,threads,mlcodec_level,zstd_level,scale,
              base_seed,cases,interleave,timing,mb_definition,...},
cases[]
  name, description, kind, shape, dtype, elements, seed, seed_delta,
  raw_bytes, uses_reference, input_digest, notes,
  codecs{}
    <name>: status, size_ratio, bytes{raw,compressed},
            encode_mb_per_s{median,best}, decode_mb_per_s{median,best},
            seconds{encode{median,best},decode{median,best},total{median,best}},
            exact, repetitions, version, notes
```

Rows that were skipped, unavailable or errored still contain every key;
numeric fields are `null` and `notes` explains why. Bumping the report layout
should bump `SCHEMA` in `run_benchmark.py`.

---

## Reproducing the published numbers

The table in `../README.md` ("Measured standing", 2026-11-24) was measured on
public runner CPUs with these invocations of this protocol. Re-running them on
a different CPU, OS, Python, numpy build or optional-package version will
reproduce the **protocol**, not necessarily the exact numbers. The fixed
synthetic formulas here are the public equivalent of the earlier corpora, so
small ratio differences are expected even on the same machine.

```bash
cd <checkout-root>

python benchmarks/run_benchmark.py --cases fp32_single   --reps 5 --threads 4 --level 0 --seed 20261124 --output benchmarks/results/published-fp32.json
python benchmarks/run_benchmark.py --cases fp32_delta    --reps 5 --threads 4 --level 0 --seed 20261124 --output benchmarks/results/published-fp32-delta.json
python benchmarks/run_benchmark.py --cases fp16_single   --reps 5 --threads 4 --level 0 --seed 20261124 --output benchmarks/results/published-fp16.json
python benchmarks/run_benchmark.py --cases bf16_finetune --reps 5 --threads 4 --level 0 --seed 20261124 --output benchmarks/results/published-bf16-delta.json
```

One-command equivalent for all cases (includes the extra `fp16_in_fp32`
diagnostic):

```bash
python benchmarks/run_benchmark.py --reps 5 --threads 4 --level 0 --seed 20261124 --output benchmarks/results/published-all.json
```

Mapping to the published rows:

| published row | case / column |
|---|---|
| fp32 size | `fp32_single` → `size_ratio` |
| 16-bit size | `fp16_single` → `size_ratio` |
| bf16 fine-tune vs base | `bf16_finetune` → `size_ratio` |
| fp32 change, 4 threads | `fp32_delta` → `encode_mb_per_s` / `decode_mb_per_s` |
| 16-bit single decode, 4 threads | `fp16_single` → `decode_mb_per_s` |

For the ZipNN columns of that table, `zipnn` must already be installed locally;
otherwise the row is `skipped` and no ZipNN number is produced. The published
row "Real application, Pythia-410m 1.6 GB" in `../README.md` used actual
checkpoint files and is **not** reproducible with this synthetic harness.

> **Warning:** synthetic tensors are not a substitute for real checkpoints.
> They are useful for reproducible A/B comparisons and regression checks, but
> real weights contain layerwise structure, outliers, optimizer state,
> duplicated tensors, metadata and file-format overhead that these cases do
> not model. Treat ratios from this harness as directional only until they are
> confirmed on real checkpoints with the same codec options.

---

## Adding a codec adapter

Adapters live in `run_benchmark.py` next to `make_mlcodec`, `make_zstd` and
`make_zipnn`. Each builder takes `(case, cfg)` and returns a `Codec`:

```python
def make_mycodec(case, cfg):
    if not has_module("mycodec"):
        return Codec("mycodec", "skipped", notes=[
            "Optional codec mycodec is not installed; no download attempted."
        ])
    import mycodec
    notes = ["MyCodec byte mode; no reference tensor used."]
    data = case.target_bytes          # already built; do NOT time this
    return Codec(
        "mycodec", "ok",
        encode=lambda: mycodec.compress(data),
        decode=lambda blob: mycodec.decompress(blob),
        notes=notes,
        version=package_version("mycodec"),
    )
```

Rules for a well-behaved adapter:

- Use `case.target_bytes` / `case.ref_bytes` for byte APIs, or
  `case.target` / `case.ref` for numpy-array APIs such as mlcodec's.
- Do all conversion, allocation and checking before returning from `encode`
  or `decode`; the harness times only those two callables. Returned decode
  values may be `bytes`, `bytearray`, `memoryview` or an object with
  `.tobytes()`.
- If the codec is reference-aware, pass `case.ref_bytes` (or `case.ref`) and
  say so in `notes`. Otherwise note that the reference is not used.
- Missing package → `status="skipped"` with an install note. An importable
  package whose API is unknown → `status="unavailable"` with install notes;
  never let a missing optional dependency abort the run.
- Add the builder to `build_codecs()` in the canonical order, update the table
  above, and bump `SCHEMA` if the JSON layout changes.
- Keep it offline: no downloads, no subprocess installs, no network calls.

---

## Limits

- Only single-tensor APIs are benchmarked here, not `save_state`,
  `compress_file` or full checkpoint wrappers (those add headers, footers and
  metadata effects).
- One thread count and one profile per invocation; run separate commands to
  compare settings, as in the reproduction commands above.
- Byte codecs other than ZipNN do not use the reference tensor in delta cases,
  so their `fp32_delta` / `bf16_finetune` rows are single-tensor baselines.
- Timings include Python call overhead for small `--scale` values; use
  `--scale 1.0` (the default) or larger for comparable throughput figures.
