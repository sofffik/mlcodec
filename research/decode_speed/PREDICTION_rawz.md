# Prediction: AVX2 raw-bit reader for form 8 (written before the run, 2026-12-04)

Change (decode only, `src_c/fdl4_tpl.h`, `pl_rawz_avx2`): eight values at a time; their bit positions are the running
position plus a prefix sum of their k (k comes from the reference only); raw words by a 32-bit gather at the same byte
offsets the scalar loop reads; z = (code << k) + raw bits. Same values. Off with `FDL4_NO_FX` or `FDL4_SCALAR=1`.
Laptop: same bytes back; 811-981 vs 499-775 MB/s on a synthetic pair (noisy).

Run: phase job on three runners, SmolLM2 and Qwen2.5-0.5B pairs; dev (b2e509d) vs new built on the same machine,
alternated; pass timers of the new build.

Predicted: raw-bit pass 2-3x faster, i.e. its share drops from 0.54-0.59 to 0.25-0.40; whole decode new / dev =
1.15-1.40 on every CPU; on AMD EPYC 9V45 ours reaches 0.95-1.2x ZipNN on SmolLM2 (from 0.75) and passes it on Qwen.
Sizes identical; other forms unchanged (+-3 %).
What changes with the result: below 1.05x anywhere, the reader is not the default there; if it holds, the next pass to
look at is the prefix codes (0.13-0.16).

## Outcome

Run 47310676584 (raw: `results/rawz1/`). Four runners came up: three AMD EPYC 7763 (Zen 3) and one Intel Xeon Platinum
8573C; no EPYC 9V45 this time. Every decode equal to its input; sizes identical.

| CPU | pair | dev MB/s | new MB/s | new / dev | raw-bit share (new) | ZipNN a tensor |
|---|---|---|---|---|---|---|
| Xeon 8573C | SmolLM2 | 871 | 1065 | 1.22 | 0.41 | 715 |
| Xeon 8573C | Qwen | 847 | 1031 | 1.22 | 0.38 | 670 |
| EPYC 7763 (x3) | SmolLM2 | 799-801 | 805-812 | 1.005-1.015 | 0.60 | 941-948 |
| EPYC 7763 (x3) | Qwen | 780-781 | 771-787 | 0.99-1.01 | 0.58 | 752-758 |

- "1.15-1.40 on every CPU": FAILED. Held on the Intel (1.22, raw-bit share 0.55 -> 0.39); on Zen 3 nothing moved
  (share stays 0.58-0.60).
- Post-mortem (cause): the reader does two 8-lane gathers per eight values (k table, raw words). On Zen 3 an 8-lane
  vpgatherdd costs about as much as eight scalar loads, so two of them cost what the scalar loop costs for eight
  values; on the Intel the gathers are cheaper than its scalar loop. The prediction assumed gather cost from the
  Intel form-2 result and did not check Zen 3's gather cost. Check of the check: the AVX2 path ran on Zen 3 (the
  float32 delta loop gained there in the same build), so it is not a dispatch failure.
- Next: take the gathers out (raw words by two 16-byte loads and a byte shuffle; k by two 16-byte table shuffles),
  three variants in one run: `PREDICTION_rawz2.md`.
