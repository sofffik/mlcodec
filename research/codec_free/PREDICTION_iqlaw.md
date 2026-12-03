# The law of a codebook block against a prediction (2026-12-03, laptop, real fixtures)

After the rank codes the law was the largest part of a codebook tensor's cost: the fp16 scale d and a 4-bit
multiplier a sub-block, stored as they are (zstd gains nothing: 46.6 of 48 bits a block for IQ3_XXS).
Share of the type's own size, fixtures of `C:\tmp\iqdata` (unsloth/Qwen3.5-0.8B-GGUF, 4 tensors x 8192 blocks):
law 6.0 of 12.3 % (IQ3_XXS), 8.8 of 18.5 % (IQ2_XXS), 11.0 of 13.8 % (IQ2_S), 4.7 of 10.7 % (IQ3_S).

## Probe (numpy, `iqlaw.py`, `iqlaw2.py`), before any code
ggml starts the scale search of a sub-block at max|x| / levels and moves at most 12 % from it, so:
  step of a sub-block ~ c * max|x| of its weights;  multiplier = round((c * max|x| / (d f) - a0) / m);
  d ~ c * (largest sub-block max) / ((a0 + 15 m) f)   (the largest sub-block gets multiplier 15 in 99-100 % of blocks).
Measured:
- c fitted per tensor (median of step / max|x|): IQ3_XXS 0.01635-0.01638, IQ2_XXS 0.02061-0.02083,
  IQ2_S 0.02253-0.02264, IQ3_S 0.06783-0.06788: one number a type within 0.3 % (one model only).
- multipliers given the stored d: exact 38-49 %, within one 81-90 %; residual entropy 1.9-2.3 bits against
  3.3-3.5 bits raw.
- d: fp16 difference 7.9-9.2 bits against 16.
- Tried and worse: c * rms (residual 2.8-3.2 bits), c * mean|x| (3.1-3.4), the multiplier of least lattice
  rounding error without importance weights (2.2-2.5 bits, exact only 21-36 %), the ratio to the largest sub-block
  without d (2.2-2.7).
Expectation written in the session before building: IQ3_XXS 12.3 -> ~10 %, IQ2_XXS 18.5 -> ~15 %, IQ2_S 13.8 -> ~9 %,
IQ3_S 10.7 -> ~8.5 %.

## OUTCOME (built in numpy inside gguf_repo: `_cb_lawpred`, `_cb_fit`, law coding 3; whole container, `iqbox.py`)
The fixtures as GGUF files, quant file packed against the float file as an outside reference, rebuilt byte-identical:
  IQ3_XXS  9.93 % (codes 6.34 + law 3.59)     IQ2_XXS 14.82 % (codes 9.73 + law 5.08)
  IQ2_S    9.41 % (codes 2.94 + law 6.46)     IQ3_S    8.64 % (codes 5.97 + law 2.67)
All four within 0.3 point of the expectation. The constant is fitted by the packer on the first chunk of each tensor
and kept in the segment ("lk"), so another quantiser version costs bits, never exactness.
Limits: one model, attention / feed-forward tensors, importance-matrix quants, a float reference. The speed of
these 2-3 MB files (pack 6-9 MB/s, rebuild 10-19 MB/s) is dominated by fixed costs and says nothing; whole files
are measured on the server (PREDICTION_iqrepo.md).
Not done: the multiplier residual is still ~2 bits - ggml's choice among its 13 starting scales depends on
importance weights the reference does not carry.
