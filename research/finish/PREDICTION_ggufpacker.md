# Head to head with ggufpacker: prediction, written 2026-12-03 before the run

ggufpacker (MIT, `pip install ggufpacker`, version 0.5.0 of 2026-11-23; llama.cpp discussion 25354) is the published
prior art for "store a recipe, not the quantised file". It keeps the F16 file as a zstd blob, the importance matrix
as a blob, and for every quant a recipe plus a zstd correction against what the reader's `llama-quantize` produces.
Its own figure for `bartowski/Llama-3.2-1B-Instruct-GGUF`: 17,157,953,114 -> 1,964,806,736 bytes (11.45 %), all
files sha256-identical, 17 quants rebuilt in 283 s on an M-series laptop. For Qwen2.5-1.5B it reports the quants
(22.18 GB) against the F16 at its raw size plus 59.8 MB of corrections.

Our last number on the Llama repository is 29.3 % (2026-12-01, old code, no matrix, three repacked types not
handled). On bartowski's Qwen2.5-1.5B repository the current code measured 10.36 % with nothing named outside and
0.03 % with the upstream weights and the matrix named.

## What is run

Job `research/finish/gp_job.py`, free 4-core GitHub runner, one repository per job:

1. every GGUF file and the matrix downloaded and checked against the sha256 the Hub publishes;
2. ggufpacker 0.5.0 with the official Linux x64 `llama-quantize` of the release the uploader's card names (b3821,
   b3772; built from source at the same tag only if that binary does not run on the runner's CPU). That is the
   friendliest binary we can give it: same source, same compiler family as the uploader's;
3. `mlcodec.gguf_repo.pack` with the matrix, the float file inside the container;
4. the same with the upstream `safetensors` named outside. For the Llama repository the upstream file is fetched
   from `unsloth/Llama-3.2-1B-Instruct`: Meta's repository is gated, and the Hub lists the same sha256
   (`1ff795ff...`) for `model.safetensors` in both, so it is the same file;
5. every rebuilt file of both tools compared by sha256; pack and rebuild wall time for both.

The denominator is ggufpacker's: the GGUF files plus the matrix. Both tools hold the matrix inside.

## Prediction

Checked before writing this (three 2 MB ranges of each F16 file, read in memory): **the F16 files of both
repositories hold bfloat16 values** (99.85-100.00 % of the values are exact bfloat16 numbers; the three lowest bits
are zero in 99.7-99.9 %). zlib -9 takes those samples to 77 %. Our 16-bit coder keeps the low byte raw, so it pays
about 84.4 % for such a file: 2.5 bits for the exponent and 11 raw bits.

| | ggufpacker | ours, float inside | ours, upstream outside |
|---|---|---|---|
| Llama-3.2-1B, 17.16 GB | 11.1-11.5 % (the F16 blob alone is about 11.0 points) | **12.2-12.4 %: we lose by 0.7-1.3 points** | 0.03-0.10 % |
| Qwen2.5-1.5B, 25.28 GB | 9.6-10.0 % (F16 at about 77 % = 9.4 points, corrections and headers 0.3-0.5) | 10.3-10.4 % (measured before: 10.36): **we lose by 0.3-0.8 points** | 0.03-0.05 % (measured before: 0.03) |

- With the float file inside, the quant files are 0.03-0.05 points for us and 0.3-0.5 points for ggufpacker; the
  loss is entirely the float file (ours 84.4 % of itself against zstd's about 77 %).
- With the upstream weights named outside we store 100-300 times less than ggufpacker, which has no such mode. It
  is a different contract (the reader must fetch the upstream file) and is reported as such, not as a win on the
  same terms.
- Byte identity: 100 % of files for both tools.
- Speed: ggufpacker pack 15-45 min and rebuild 5-20 min on the Llama repository (each quant is one `llama-quantize`
  run, about 17 s a file on the author's laptop; a 4-core runner is slower). Ours: pack 15-40 MB/s, rebuild
  30-80 MB/s, i.e. 7-19 min and 4-10 min. Expected: the same order, neither tool more than 3x the other.
- The job also measures the repair: each F16 tensor read as the bfloat16 values it equals and coded with the
  shipped bfloat16 coder (the transform runs in numpy inside the job: **computed for the format, not built**).
  Predicted 65.5-67 % of the F16 file, i.e. ours would become about 9.9 % (Llama) and 8.1 % (Qwen), below
  ggufpacker on both.

## What changes with the outcome

- If we lose with the float inside as predicted: the summary's row "ggufpacker, a different repository, about
  11 %" becomes a measured same-repository loss, and the low-plane repair of the 16-bit coder (already listed in
  `FINDINGS.md` section 3 as "raw-plane skew check", computed, not built) gets a measured size.
- If we do not lose: the 84.4 % figure for the float file is stale and the prediction's premise is wrong; find out
  which coder path took the F16 tensors.
- If ggufpacker's files do not rebuild byte-identically with the official binary: record which, and whether the
  source build changes it. Its claim is scoped to one build, so that would not contradict it.

## Outcome (runs 47091517317 = shipped coder, 47093867116 = with block form 14; free 4-core runners; `results/gp_*`)

| repository | ggufpacker 0.5.0 | ours, float inside, before form 14 | ours, float inside, with form 14 | ours, upstream named outside |
|---|---|---|---|---|
| bartowski/Llama-3.2-1B-Instruct-GGUF, 17.16 GB, b3821 | 11.26 % | 12.21 % | **9.72 %** | **0.03 %** |
| bartowski/Qwen2.5-1.5B-Instruct-GGUF, 25.28 GB, b3772 | 9.51 % | 10.36 % | **8.25 %** | **0.03 %** |

Pack / rebuild wall time on the runner: ggufpacker 809-881 / 605-715 s (Llama), 1510-1691 / 1219-1436 s (Qwen);
ours 770-933 / 431-483 s (Llama), 1408-1773 / 715-892 s (Qwen): pack about equal, rebuild 1.4-1.7x faster.
Every file of every tool sha256-identical (19 + 25 for ggufpacker, 18 + 24 for each of ours, in both runs).
ggufpacker with the official binary of the uploader's release wrote EXACT plans (no correction) for every quant.

Against the prediction:
- Before form 14: ours 12.21 / 10.36 % (predicted 12.2-12.4 / 10.3-10.4): held; we lost by 0.95 / 0.85 points,
  and the whole loss was the float file (84.4-84.6 % of itself against zstd's 76.3 %). ggufpacker 11.26 / 9.51 %
  (predicted 11.1-11.5 / 9.6-10.0): held / slightly lower.
- The repair, predicted from a computed format: about 9.9 / 8.1 % - measured with the built form 9.72 / 8.25 %: we
  are 1.5 / 1.3 points below ggufpacker with the float file inside; the float file is 67.2-67.3 % of itself.
- Upstream named outside: 0.03 % on both (predicted 0.03-0.10): held. A different contract (the reader fetches the
  upstream file), stated as such.
- Speed: same order, as predicted; our rebuild is faster because it re-runs ported searches in C instead of the
  whole quantiser process per file.
