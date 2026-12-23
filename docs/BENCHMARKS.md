# Benchmarks

Measured on GitHub-hosted servers unless noted; every round trip was checked bit for bit. Sizes are a share of the original:
lower is better.

## Checkpoint against the previous checkpoint

The pairs of Table 2 of **ULPack** (arXiv 2610.14184), the strongest published lossless checkpoint coder found. ULPack
has no public code, so it was re-implemented from the paper and run on the same runner; the re-implementation lands
0.0016-0.0027 under the paper's own sizes. FM-Delta and ZipNN were run too.

| pairs | mlcodec compact | ULPack (paper) | ULPack (re-implemented, same machine) | FM-Delta | ZipNN |
|---|---|---|---|---|---|
| BLOOM-176B, 10k steps apart (8) | **0.5504** | 0.5705 | 0.5683 | 0.6129 | 0.6197 |
| BLOOM-176B, 5k steps apart (8) | **0.5126** | 0.5267 | 0.5245 | 0.5679 | 0.5880 |
| BLOOM-176B, 1k steps apart (3) | **0.3221** | 0.3255 | 0.3236 | 0.3677 | 0.4483 |
| Amber (LLM360) | **0.4095** | 0.4167 | 0.4147 | 0.4660 | 0.5152 |
| MultiBERTs, 80k → 100k | **0.7820** | 0.7920 | 0.7904 | 0.8116 | 0.8099 |
| Pythia-70m, 100k → 101k | 0.5994 | 0.6012 | **0.5985** | 0.6412 | 0.6756 |

One thread, same runner: mlcodec compact decodes 2.6-3.1x faster than the ULPack re-implementation (126-258 MB/s) and
5-11x faster than FM-Delta (42-66 MB/s).

## Full training checkpoints, optimizer state included

Pythia-70m with AdamW, each checkpoint against the one before: **29.5 %** (1 step apart), 35.6 % (10), 41.5 % (100).
On a click-through model with large embedding tables (Criteo logs), the optimizer rules cut an Adam / AdamW checkpoint
difference by 60-74 % at 1-10 steps and 31-40 % at 100. On dense large-scale pre-training (a 6.9B model) every value
moves every step and the rules find nothing: the optimizer state compresses like a plain difference.

## Fine-tunes against their base

Public fine-tunes as served in bfloat16, stored against their base; share of the fine-tune's own size.

| fine-tune (base) | mlcodec fast | mlcodec compact | ZipNN, also against the base |
|---|---|---|---|
| trantam31 smollm2-360m lr 1e-5 (SmolLM2-360M) | 9.4 % | **6.3 %** | – |
| NuExtract-1.5-tiny (Qwen2.5-0.5B) | 11.6 % | **7.9 %** | – |
| smol-sft-test (SmolLM2-360M) | 19.3 % | **18.3 %** | 31.6 % |
| Qwen2.5-1.5B-Instruct | 28.4 % | **27.4 %** | 40.6 % |
| Qwen2.5-7B-Instruct (Colab) | 31.2 % | **30.1 %** | – |
| SmolLM2-360M-Instruct | 46.1 % | **43.7 %** | 54.4 % |
| Qwen2.5-0.5B-Instruct | 47.1 % | **44.6 %** | 54.9 % |
| models re-trained almost entirely (Qwen2.5-Coder / Math, Sailor2) | 66.5-66.7 % | 66.1-66.4 % | 68.6-69.5 % |

Over **20 public fine-tunes** of Qwen2.5-0.5B, Qwen2.5-1.5B and SmolLM2-360M, taken as listed by downloads, fast profile: median **39 %**, from 0 to 67 %.
The list holds an exact copy of a base (0 %) and models trained again almost entirely (66-67 %)
([raw logs](../benchmarks/results/server-0.2.12), runs r39-r47).

A model listed as a fine-tune but re-trained from scratch has nothing to share with its base; mlcodec then codes it on
its own, with no loss.

## Against ZipNN, every case on one machine

128 cases on one machine: in 88 mlcodec is smaller and ZipNN faster; in 7 ZipNN is smaller — all on one bfloat16 file
on its own, by 0.008-0.012 points (77 KB of 988 MB, less than mlcodec's own code tables). On differences between files
mlcodec is 1-9.5 points smaller. **Decode speed against ZipNN is not settled**: ZipNN's own speed moved 1.6x between
two runs on the same machine type, and in one run it decoded 1.3-2.2x faster than mlcodec's fast profile.

## GGUF repositories

A published quantisation is a deterministic function of the float tensor, the importance matrix and the quantiser
binary. mlcodec re-runs that function and stores what differs. Every file below was rebuilt SHA-256-identical.

| what | result |
|---|---|
| 11 public Hub repositories, 109 GB, the original float weights named as the reference | 14.6 % of raw; Hugging Face Xet (its own tool) 81.3 % |
| seven importance-matrix repositories of three uploaders, 6.5-25.3 GB, original weights and matrix named | 0.03-0.15 % of raw; 12 whole-repository runs, 882 file rebuilds, all byte-identical ([the last run of each](../benchmarks/results/gguf-7-matrix-repositories.txt)) |
| ggufpacker's own showcase repository (bartowski/Llama-3.2-1B-Instruct-GGUF) and a second one (Qwen2.5-1.5B) | float file kept inside: ggufpacker 11.26 / 9.51 %, mlcodec **9.72 / 8.25 %** (12.21 / 10.36 % before 0.2.11 stored the float file more compactly). Original weights named outside: mlcodec 0.03 %. Rebuild 1.4-1.7x faster than ggufpacker ([raw logs](../benchmarks/results/gguf-ggufpacker)) |

The 11 repositories one by one:

| repository | GB | files | mlcodec | Xet |
|---|---|---|---|---|
| CompendiumLabs/bge-large-en-v1.5-gguf | 2.57 | 4 | 0.02 % | 81.43 % |
| handy-computer/Qwen3-ASR-1.7B-gguf | 14.89 | 6 | 0.03 % | 90.43 % |
| openbmb/MiniCPM5-2B-GGUF | 9.28 | 3 | 0.03 % | 99.91 % |
| Serveurperso/OmniVoice-GGUF | 6.40 | 8 | 0.28 % | 88.88 % |
| unsloth/Qwen3.5-0.8B-GGUF | 14.08 | 25 | 1.28 % | 47.94 % |
| Qwen/Qwen2.5-1.5B-Instruct-GGUF | 13.32 | 9 | 1.57 % | 80.70 % |
| peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF | 9.54 | 4 | 1.89 % | 82.74 % |
| turintech/gemma-4-E2B-it-Artemis-GGUF | 10.46 | 8 | 3.78 % | 67.76 % |
| prism-ml/Ternary-Bonsai-2-9B-gguf | 12.77 | 7 | 33.91 % | 79.16 % |
| ccore/Qwen3.5-4B-3D-Coder | 7.87 | 3 | 55.72 % | 98.66 % |
| HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced | 7.81 | 3 | 78.83 % | 98.69 % |
| **together** | **108.99** | **80** | **14.55 %** | **81.27 %** |

Eight of them end at 0.02-3.8 %. Three do not: one is a ternary model, stored in packings of its own fork, and for two the original weights of exactly this
fine-tune were not named, only those of the base model. The original weights are not counted in the sizes, and no importance matrix was
used. The total is a sum over three runs of 2026-12-03 (nine repositories in the first, Qwen2.5-1.5B and Ternary-Bonsai in later
runs with newer code); it was not measured again with 0.2.13. Raw lines:
[gguf-11-repositories.txt](../benchmarks/results/gguf-11-repositories.txt).

What it had to copy to get there: which products the uploader's compiler fused (a 64-bit mask per tensor, found by
search; masks belong to a build, not a compiler), that llama.cpp keeps some levels in unsigned bytes, that the
quantiser read an F16 file, the quantiser's unrounded scale, and the stable tie order of one sort. The idea of storing
a recipe instead of each quantised file was published first by **ggufpacker** (2026-07); arXiv 2610.19498 showed
that quant files can be derived again bit for bit; what
differs here is that no uploader binary or recorded build is needed, and the float source can stay outside the
archive.

## Hidden whole numbers

Many float tables are really whole numbers times an exact step. `mlcodec.rules` finds the step from the values alone
and rebuilds every float bit for bit.

| data | mlcodec | best other, same data |
|---|---|---|
| Silesia `sao`, the star catalogue OpenZL uses as its showcase | 2,085,613 bytes | OpenZL trained on this very file: 2,210,422; mlcodec decodes 3-15 % faster on 4 of 4 x86 servers, level on ARM |
| ERA5 weather reanalysis, 720 fields | 5.6-5.8 bits a value | the best pcodec setting per field: 8.7-9.5 |
| SDSS survey images, 11 frames | 4.64 bits a pixel | the archive 8.92; pcodec 10.45 |

Where floats hide no whole numbers it is level with pcodec and OpenZL, and pcodec decodes 3-4x faster. The same effect
in pcodec was reported to its maintainer ([pcodec#435](https://github.com/pcodec/pcodec/issues/435)); a fix is in
preparation. Write-up: [docs/HIDDEN_WHOLE_NUMBERS.md](HIDDEN_WHOLE_NUMBERS.md).

## Exact checkpoints after every step (experimental, `mlcodec.replay`)

The optimizer step is replayed in C — matching the arithmetic of PyTorch's fused AdamW kernel — and only the
correction against the GPU's real result is stored, with the step's gradient: about 1.1 bytes per parameter per step,
against 6.4-7.1 for a plain difference. Replay bits are identical on Linux x86-64, Linux ARM64, macOS and Windows.

## Many fine-tunes of one base on one GPU (experimental, `mlcodec.versions`)

The base stays on the card; each other version is a compact difference a Triton kernel turns back into the exact
weights. Switching a SmolLM2-360M version takes 7.9-9.7 ms against 58.7 ms to upload a full copy (L4); a light
fine-tune costs 12.6 % of a full copy, an instruction-tuned one 58.4 %. Serving throughput rises only 1.07-1.25x: the
gain is memory, not speed.

## Reliability

- The same bytes on Linux x86-64, Linux ARM64, macOS ARM64 and Windows, for any thread count.
- Every block carries a checksum of its decoded values: damaged data, or loading against the wrong base, raises an
  error instead of returning numbers.
- Address, undefined-behaviour and thread sanitizers on damaged inputs every release; a frozen-format test checks that
  today's code reads version-1 files byte for byte.
