# Prediction: the checksum fed while decoding (written before the run, 2026-12-03)

Change (decode only, same bytes, same checksum values): the per-block 64-bit checksum is computed in pieces of whole
128-byte groups while the fast decoders write the block (every 4096 values), instead of a second pass over the 4 MB
block afterwards. Applies to blocks whose first byte is 2 or 3 (32-bit prefix codes, delta / single) and 7 or 8
(16-bit planes, single / delta); other forms keep the second pass. Local checks: 23/23 test scripts with the 32-bit
part, frozen-format test passes; damage in 12 of 12 places caught (forms 2, 3, 7).

Run: phase job (three runners), dev's decoder (tag format-v1) and the new one built on the same machine, alternated,
twice each; block forms printed.

Predicted, from run 47140201216 (check's share 8-17 % on the float32 single file, 3-9 % on pairs):
- float32 single: new / dev = 1.05-1.18 (most of the check's share comes back);
- pairs: new / dev = 1.00-1.08, and 1.00 +- 0.03 on any pair whose blocks are forms 11 / 12 (not touched);
- the fused check costs < 3 % against the build with no check at all on the rows it touches;
- sizes identical between dev and new on every row.
What changes with the result: if single gains < 3 %, the change is not worth its code and is dropped.

## Outcome

Run 47141763990, three runners, all AMD EPYC 9V74 (raw: `results/phase2/r0-r2`). Repeats agree to +-0.3 %, so
differences of 1 % are real here. Sizes identical. Block forms: gpt2 3:109 9:19 10:3; Pythia pair 130:68 (form 0x82,
float32 holding IEEE halves - not touched); MultiBERTs pair 2:128; SmolLM2 bf16 pair 8:339 0:7.

| data | dev | fused check | fused / dev |
|---|---|---|---|
| gpt2 float32 single | 2350-2355 | 2292-2298 | 0.975 |
| Pythia float32 pair (untouched form) | 854-856 | 847-850 | 0.992 |
| MultiBERTs float32 pair | 1087-1092 | 1079-1080 | 0.991 |
| SmolLM2 bf16 pair | 915-919 | 908-911 | 0.991 |

- float32 single 1.05-1.18: FAILED, 0.975 (slower).
- pairs 1.00-1.08: FAILED on the touched forms (0.991), the untouched form also 0.992 (code layout).
- the "no checksum" column of this run is NOT a build without the checksum: the switch removed only the second pass,
  the fused feed still ran (S->hon was set outside the switch). Fixed in fdl4.c after this run; that column is void.

Post-mortem: the 8 % share of run 1 on AMD came from one machine whose dev decode was 1827 MB/s; the same CPU model in
this run decodes 2350 MB/s with dev, i.e. machines of one model differ by 25 % between runs, and on the fast ones a
second pass over a 4 MB block that sits in the 32 MB L3 costs nothing. Feeding the checksum in 16 KB pieces does the
same arithmetic and adds the loop splitting, so it can only win where memory traffic is the limit. The earlier
prediction mixed two machines (run 1's share) with a third (run 2's dev) - the share is a property of the machine
instance, not of the CPU model. Decision waits for run 3 (Intel may come up); on AMD this change is not worth its code.
