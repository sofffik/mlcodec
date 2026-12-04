# Prediction: AVX2 loops for the fast forms 2 and 3 (written before the run, 2026-12-03)

Change (decode only): read_fast's unchecked stretch for 32-bit values runs the eight streams side by side in AVX2
registers - 64-bit gathers for the stream words, 32-bit gathers for the code tables, one 32-byte store per group of
eight values. Chosen at run time (AVX2 + BMI2, FDL4_SCALAR unset); FDL4_NO_FX at build time turns it off. Laptop:
same bytes back, but no faster than the scalar loop (1826-1877 vs 1851-2042 MB/s single, 1455-1510 vs 1572-1580
delta) - gathers are slow on many Intel client cores since the Downfall (GDS) microcode, so the laptop says little.

Run 47142632846: phase job on three runners; dev, fused check with scalar loops, fused check with AVX2 loops, AVX2 without
the check, alternated.

Predicted:
- Intel Xeon 6975P-C (Granite Rapids, not affected by GDS): AVX2 / scalar = 1.2-1.8 on the float32 single file and
  1.1-1.5 on float32 pairs whose blocks are form 2;
- AMD EPYC 9V74 (Zen 4, gathers microcoded, ~1 element per cycle): AVX2 / scalar = 0.8-1.2 (no clear gain);
- blocks of forms 11 / 12 / 7 / 8 unchanged (+-3 %);
- every decode equal to its input, sizes identical.
What changes with the result: if AVX2 loses on any server CPU by more than 5 %, it is not the default there; if it
gains nowhere, it is removed and the next attempt is the scalar loop itself (fewer live registers: two passes of four
streams, or a branch-free 2-value table).

## Outcome

Run 47142632846, three runners: two AMD EPYC 9V74 (Zen 4), one AMD EPYC 9V45 (Zen 5); no Intel came up. Raw:
`results/phase3/r0-r2`. Every decode equal to its input, sizes identical. The builds in this run still carried the fused
checksum feed (see PREDICTION_fused.md), in both the scalar and the AVX2 build, so AVX2 / scalar is a clean ratio.

| data (forms) | dev | scalar | AVX2 | AVX2 / scalar, 9V74 | AVX2 / scalar, 9V45 | ZipNN a tensor |
|---|---|---|---|---|---|---|
| gpt2 single (3) | 2344-2350 / 3000-3084 | 2289-2294 / 2957-2977 | 2032-2039 / 2172-2193 | 0.89 | 0.74 | 3015-3039 / 3941 |
| MultiBERTs pair (2) | 1088-1090 / 1410-1420 | 1078-1079 / 1391-1431 | 1405-1406 / 1569-1579 | 1.30 | 1.11 | 1272-1278 / 1553 |
| Pythia pair (0x82, untouched) | 854-855 / 1148-1151 | 848-849 / 1111-1130 | 848-849 / 1115-1122 | 1.00 | 1.00 | 761-762 / 944 |
| SmolLM2 bf16 pair (8, untouched) | 915-920 / 1246-1257 | 907-910 / 1262-1268 | 907-910 / 1238-1255 | 1.00 | 0.99 | 1226-1248 / 1574 |

(MB/s; two numbers = 9V74 / 9V45.)

- AMD Zen 4 single 0.8-1.2: held (0.89) but it is a loss; Zen 5 0.74: outside, a larger loss.
- form 2 on AMD: predicted no clear gain - FAILED the good way: 1.30x on Zen 4, 1.11x on Zen 5.
- untouched forms +-3 %: held.
- Intel rows: not measured (no Intel runner in this run).

Post-mortem: I judged AVX2 by gather cost alone. Form 2's scalar loop does much more per value than form 3's (reference
load, class lookup, variable raw length, ordered-integer arithmetic), so the vector arithmetic pays for the gathers;
form 3's scalar loop is a load, a lookup and two shifts, and three gathers per eight values cost more than that.

Decision: AVX2 kept for form 2 only (it is not slower anywhere measured); form 3 stays scalar; the fused check is
removed. A two-pass scalar variant for form 3 (four streams a pass, positions in registers) ran 33 % slower on the
laptop and was dropped without a server run.
