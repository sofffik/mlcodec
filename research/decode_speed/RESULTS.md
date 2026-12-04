# Decode speed of the fast profile vs ZipNN 0.5.4 (2026-12-03/04)

Goal (Sofi, 2026-12-03): faster decoding of the fast profile on float32 and on deltas, measured on servers against
ZipNN, without a format change. Every change here is decode-only: the bytes written are identical (frozen-format test
passes on four platforms) and every decode below was compared byte for byte with its input.

## What is in the branch `decode-speed`

- `src_c/fdl4_tpl.h`: an AVX2 build of the fast DELTA reader (block form 2, 32-bit values), chosen at run time when the
  CPU has AVX2 + BMI2 (`FDL4_SCALAR=1` turns it off; build switch `FDL4_NO_FX` removes it). Same values as the scalar loop.
- `src_c/fdl4.c`: build switch `FDL4_NO_VERIFY` (measurement builds only: no per-block checksum check).
- `research/decode_speed/`: `phase.c` (one-thread timing tool, prints block forms), `phase_job.py` (runner job: dev's
  decoder and the new one built on the same machine, alternated; ZipNN on the same arrays), predictions with outcomes,
  raw results.

Tried and dropped (measured, see the PREDICTION files): feeding the block checksum while decoding (0.975-0.99x on
AMD), AVX2 for the SINGLE form 3 (0.74-0.89x on AMD), two passes of four streams for form 3 (0.67x on the laptop).

## Final run 47144428088 (five runners, one thread, MB/s of the values, best of 7, each build run twice)

| CPU | gpt2 f32 single (form 3): dev / new / ZipNN | MultiBERTs f32 pair (form 2): dev / new / ZipNN | new / dev, form 2 |
|---|---|---|---|
| AMD EPYC 7763 (Zen 3) | 1964 / 1958 / 2376 | 951 / 1093 / 866 | 1.15 |
| AMD EPYC 9V74 (Zen 4) | 2348 / 2334 / 3015 | 1089 / 1423 / 1266 | 1.31 |
| AMD EPYC 9V45 (Zen 5) | 2793 / 2779 / 3409 | 1279 / 1400 / 1375 | 1.09 |
| Intel Xeon 6975P-C | 2306 / 2321 / 2689 | 1173 / 1261 / 1043 | 1.08 |

| CPU | Pythia-70m f32 pair (form 0x82, untouched): new / ZipNN | SmolLM2 bf16 pair (form 8, untouched): new / ZipNN |
|---|---|---|
| AMD EPYC 7763 | 728 / 516 | 799 / 897 |
| AMD EPYC 9V74 | 855 / 761 | 916 / 1179 |
| AMD EPYC 9V45 | 1051 / 905 | 1094 / 1391 |
| Intel Xeon 6975P-C | 862 / 729 | 948 / 890 |

Sizes (fraction of raw, ours / ZipNN): gpt2 0.7614 / 0.7595, MultiBERTs 0.8003 / 0.8099, Pythia 0.3041 / 0.3509,
SmolLM2 0.4607 / 0.5325. ZipNN is timed one call a tensor (its faster way); on one whole buffer it is 1.4-2x slower.

Standing after this work, decode speed on one thread:
- float32 delta in form 2 (MultiBERTs): ours faster than ZipNN on all four CPUs (1.02-1.26x); before, ZipNN was faster
  on two of them.
- float32 delta in form 0x82 (Pythia): ours faster on all four (1.12-1.41x), unchanged.
- float32 single (gpt2): ZipNN faster on all four (1.16-1.29x); unchanged, and the size is 0.002 of raw larger here too.
  Its byte planes copy three raw bytes a value; our form 3 mixes code and raw bits in one stream, so a faster reader
  here needs a format change.
- bf16 fine-tune pair (form 8): ZipNN faster on the three AMD (1.12-1.29x), ours faster on Intel (1.07x); unchanged.

The per-block checksum check costs 0.5-13 % of decode time in this run (the "no checksum check" build; most rows 5-9 %,
the most on gpt2 on Intel); it stays on.

Tests: four platforms (run 47144437786): frozen-format test and every test file pass; the same digest on all four
(6d5ff9fc0688b7e1); Linux x86 also with ASan + UBSan, 0 reports. macOS / Windows / Linux ARM lack torch for
test_distributed_resharded.py (as in earlier runs). Laptop: 23/23 with the AVX2 loop, 12/12 damaged files caught.

## bf16 fine-tune pairs (form 8), branch `decode-bf16` (2026-12-04)

Profile (run 47309398833): the raw low bits took 0.54-0.59 of a form-8 decode. Change, decode only
(`src_c/fdl4_tpl.h`, `pl_rawz_avx2`): eight values at a time; bit positions by a prefix sum of k (k depends on the
reference only); raw words by two 16-byte loads and a byte shuffle; k from two 16-byte shuffle tables (gather only when
an exponent is outside the table: under 0.003 % of groups). Bytes unchanged. Switch `FX_RAWZ` (1 gathers, 2, 3 default)
and `FDL4_NO_FX` / `FDL4_SCALAR=1` turn it off.

A first version with gathers (run 47310676584) gave 1.22x on Intel 8573C and nothing on AMD Zen 3 (gathers cost as much
as the scalar loop there): `PREDICTION_rawz.md`. The gather-free version, 14 runners (runs 47313394364, 47314749127),
one thread, ZipNN 0.5.4 one call a tensor on the same machine:

| CPU | new / dev | ours / ZipNN SmolLM2-360M | ours / ZipNN Qwen2.5-0.5B |
|---|---|---|---|
| AMD EPYC 7763 (Zen 3) x4 | 1.31-1.34 | 1.12-1.15 | 1.37-1.40 |
| AMD EPYC 9V74 (Zen 4) x6 | 1.37-1.44 | 1.04-1.08 | 1.22-1.26 |
| AMD EPYC 9V45 (Zen 5) x1 | 1.22-1.24 | 0.94 | 1.19 |
| Intel Xeon 6973P-C / 6975P-C x2 | 1.24-1.28 | 1.28-1.32 | 1.40-1.47 |
| Intel Xeon 8573C x1 | 1.06 | 1.26 | 1.36 |

Faster than dev on all 14, faster than ZipNN in 27 of 28 results (not SmolLM2 on Zen 5). On the 8573C the gather version
is 13 % faster than the default; kept one path (details and post-mortem: `PREDICTION_rawz2.md`).

Tests: four platforms (run 47316253489): same digest 6d5ff9fc0688b7e1 on all four, frozen-format test and every test
file pass (macOS / Windows / Linux ARM lack torch for test_distributed_resharded.py, as before); Linux x86 ASan + UBSan,
0 reports, robustness 133/133. Laptop: 23/23, 12/12 damaged form-8 files caught.
