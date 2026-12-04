# Prediction: gather-free raw-bit reader for form 8 (written before the run, 2026-12-04)

Change (decode only, `src_c/fdl4_tpl.h`, `pl_rawz_avx2`, switch `FX_RAWZ`):
- 1: as in run 47310676584 (gathers for k and for the raw words);
- 2: raw words without a gather: the eight words lie in two windows of at most 12 bytes (values 0-3 from pos / 8,
  values 4-7 from the fifth value's position / 8): two 16-byte loads, one byte shuffle; k still by gather;
- 3 (default): also k without a gather: the k of the 32 exponents up to the chunk's largest one in two 16-byte
  shuffle tables; a group of eight with an exponent below that window takes the gather (counted in the profile build).
Same values: laptop, synthetic pair, all three equal to the input; window misses 0 of 499960 groups.
Laptop speed (noisy, Intel client): 1 fastest (1550), 2 1463, 3 1364 MB/s.

Run: phase job, bf16 pairs SmolLM2-360M and Qwen2.5-0.5B (Instruct vs base), runners as they come (Zen 3 and Intel
so far); dev, 1, 2, 3 built on the same machine, alternated twice; pass timers of 3.

Predicted:
- Zen 3 (EPYC 7763): 3 / dev = 1.15-1.40, 2 / dev = 1.05-1.20, 1 / dev = 1.00-1.02 (as before); raw-bit share of 3
  0.30-0.45; ours / ZipNN a tensor on Qwen from 1.03 to 1.2-1.4, on SmolLM2 from 0.85 to 1.0-1.2.
- Intel 8573C: 1 / dev = 1.22 as before; 3 / 1 = 0.90-1.10 (the laptop says 3 is slower than 1 there).
- Window misses below 1 % of groups on both pairs (a zero in a chunk no longer moves the window).
What changes with the result: the default is the variant that is fastest on Zen 3 if it costs the Intel at most 5 %
against 1; if 3 loses on Intel by more, dispatch by vendor is not worth its complexity and I keep the one that is
best on the slowest CPU against ZipNN.

## Outcome

Runs 47313394364 and 47314749127 (raw: `results/rawz2/`, `results/rawz3/`), 14 runners: AMD EPYC 7763 (Zen 3) x4,
EPYC 9V74 (Zen 4) x6, EPYC 9V45 (Zen 5) x1, Intel Xeon 6973P-C / 6975P-C (Granite Rapids) x2, Xeon Platinum 8573C
(Emerald Rapids) x1. Every decode equal to its input; sizes identical; k by gather in 2 of 44.3 M groups (SmolLM2) and
1614 of 59.4 M (Qwen).

Best of two alternated runs, MB/s, one thread; ZipNN = one call a tensor on the same machine.

| CPU | pair | dev | 1 / dev | 2 / dev | 3 / dev | 3 MB/s | ZipNN | 3 / ZipNN |
|---|---|---|---|---|---|---|---|---|
| EPYC 7763 (Zen 3) | SmolLM2 | 799-801 | 1.01 | 1.24 | 1.33-1.34 | 1062-1072 | 922-947 | 1.12-1.15 |
| EPYC 7763 (Zen 3) | Qwen | 779-780 | 1.01 | 1.22-1.23 | 1.31-1.32 | 1020-1027 | 726-746 | 1.37-1.40 |
| EPYC 9V74 (Zen 4) | SmolLM2 | 717-918 | 1.17-1.18 | 1.37-1.38 | 1.40-1.44 | 1031-1286 | 991-1234 | 1.04-1.08 |
| EPYC 9V74 (Zen 4) | Qwen | 701-897 | 1.16-1.17 | 1.34-1.36 | 1.37-1.41 | 987-1238 | 810-1014 | 1.22-1.26 |
| EPYC 9V45 (Zen 5) | SmolLM2 | 1271 | 1.05 | 1.24 | 1.22 | 1549 | 1644 | 0.94 |
| EPYC 9V45 (Zen 5) | Qwen | 1209 | 1.04 | 1.21 | 1.24 | 1501 | 1264 | 1.19 |
| Xeon 6973P-C / 6975P-C | SmolLM2 | 929-956 | 1.06 | 0.99-1.05 | 1.26-1.28 | 1169-1219 | 913-925 | 1.28-1.32 |
| Xeon 6973P-C / 6975P-C | Qwen | 914-956 | 1.00-1.11 | 1.01-1.04 | 1.24 | 1135-1189 | 807-810 | 1.40-1.47 |
| Xeon 8573C | SmolLM2 | 1018 | 1.22 | 1.16 | 1.06 | 1081 | 859 | 1.26 |
| Xeon 8573C | Qwen | 993 | 1.21 | 1.15 | 1.06 | 1052 | 772 | 1.36 |

- Zen 3: 3 / dev 1.15-1.40: held (1.31-1.34). 2 / dev 1.05-1.20: missed high (1.22-1.24). 1 / dev 1.00-1.02: held.
  Raw-bit share of 3 0.30-0.45: at / just over the top (0.44-0.47).
- ours / ZipNN on Zen 3: Qwen 1.2-1.4 held (1.37-1.40); SmolLM2 1.0-1.2 held (1.12-1.15).
- Intel 8573C: 1 / dev 1.22 held (1.21-1.22); 3 / 1 0.90-1.10: FAILED (0.87). On the Granite Rapids Xeons 3 is the
  best of the three (3 / 1 = 1.12-1.24), so "Intel" was the wrong grouping: the loss is one CPU family.
- Window misses below 1 %: held (under 0.003 %).
- Post-mortem (8573C): the prediction used the laptop (3 slower than 1 there) as the Intel answer and assumed one
  number for all Intel. Likely cause, not measured: on that core gathers are cheap and the extra shuffles of 3 compete
  for the one shuffle port; Granite Rapids behaves like AMD here. Not worth a per-model switch.
- Decision by the rule written before the run: 3 costs the 8573C 13 % against 1 (more than 5 %), so the default is the
  variant best on the weakest CPU against ZipNN. The weakest is Zen 5 SmolLM2: 3 gives 0.94, 1 gives 0.81. Default 3. It
  is faster than dev on all 14 runners (1.06-1.44) and faster than ZipNN in 27 of 28 runner-pair results (all but Zen 5 SmolLM2).
