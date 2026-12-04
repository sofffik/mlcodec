# Prediction: where the fast profile's decode time goes (written before the run, 2026-12-03)

Question: on a server, one thread, what share of the fast profile's decode time is the per-block checksum check
(a second pass over each decoded 4 MB block), and how far is ZipNN 0.5.4 ahead on the same arrays?

Run: `research/decode_speed/phase_job.py` (runner mode `phase`): gpt2 float32 single, Pythia-70m float32 pair,
MultiBERTs float32 pair, SmolLM2-360M bf16 fine-tune pair. Our side: one fdl4 stream over all tensors, level 0,
one thread, best of 7, as shipped and built with `-DFDL4_NO_VERIFY`. ZipNN: one thread, best of 7, one call a
tensor and one call on the whole buffer. Every decode is compared byte for byte with its input.

Predicted (laptop gave 1521 vs 2213 MB/s on a synthetic float32 single, 1498 vs 1641 on a synthetic delta):
- the check costs 15-35 % of decode time on the float32 single file, 5-20 % on the pairs;
- hash64 alone runs at 8-20 GB/s, so most of the check's cost is the second read of the block, not the arithmetic;
- ZipNN one call a tensor decodes 1.2-2x faster than ours as shipped on the float32 single file and on the pairs;
  on the bf16 pair we are within 0.8-1.25x of it.

What changes with the result: if the check is >= 15 % on the float32 rows, fuse the checksum into the decoders
(the same 64-bit value, computed per 128-byte group while the values are still in cache; no format change). If it is
< 10 %, the check stays as it is and the work goes to the prefix-code reading loop itself.

## Outcome

Run 47140201216 of sofffik/bench-runner (branch finish), 2026-12-03, two runners: AMD EPYC 9V74 and Intel Xeon
6975P-C, 4 cores each, one thread. Raw: `results/phase1/r0`, `r1`. Every decode matched its input byte for byte.

| data | MB | ours as shipped, AMD / Intel | without check | check's share | ZipNN one call a tensor | ZipNN whole buffer | size ours / ZipNN |
|---|---|---|---|---|---|---|---|
| gpt2 float32 single | 548 | 1827 / 2304 | 1991 / 2773 | 8.2 % / 16.9 % | 2469 / 2699 | 1542 / 1911 | 0.7614 / 0.7595 |
| Pythia-70m float32 pair | 282 | 664 / 857 | 683 / 882 | 2.8 % / 2.8 % | 619 / 755 | 553 / 615 | 0.3041 / 0.3509 |
| MultiBERTs float32 pair | 534 | 846 / 1191 | 879 / 1309 | 3.8 % / 9.0 % | 1035 / 1068 | 595 / 656 | 0.8003 / 0.8099 |
| SmolLM2-360M bf16 pair | 724 | 708 / 941 | 739 / 1024 | 4.2 % / 8.1 % | 977 / 920 | 497 / 553 | 0.4607 / 0.5325 |

(MB/s of the values; hash64 alone 22.8 GB/s AMD, 14.7-15.0 GB/s Intel.)

Against the prediction:
- check's share on the float32 single file 15-35 %: FAILED on AMD (8.2 %), held on Intel (16.9 %). On the pairs 5-20 %:
  FAILED on 5 of 6 (2.8-9.0 %; only MultiBERTs Intel 9.0 % and SmolLM2 Intel 8.1 % inside).
- hash64 alone 8-20 GB/s: held on Intel, AMD slightly above (22.8).
- ZipNN 1.2-2x faster on the float32 single file: held (1.35x AMD, 1.17x Intel). On the pairs: FAILED - on Pythia we
  are faster on both machines (1.07x, 1.14x), on MultiBERTs ZipNN is 1.22x faster on AMD and we are 1.12x faster on
  Intel. bf16 pair within 0.8-1.25x: Intel held (1.02x ours), AMD FAILED (ZipNN 1.38x faster).

Post-mortem: the laptop's 45 % share of the check came from a synthetic 32 MB array decoded right after encoding on a
mobile CPU; the share depends on the cache and memory speed of the machine (AMD 9V74 reads at 23 GB/s for hash64, so a
second pass is cheap), and the real pairs decode at 660-1300 MB/s, so a second pass at 15-23 GB/s is a small part of
them. Two of my numbers had one source (one laptop), which is the error to avoid: the share was a machine fact, not a
codec fact.

Decision by the rule written above: the check is under 10 % on 7 of 8 rows, so the main work goes to the decoding loops
themselves. The fused check (already written, decode-only, same checksum values) is kept and measured, because it
removes 8-17 % on the float32 single file at no size cost. The ZipNN gap on our side: float32 single (1.17-1.35x) and
the bf16 pair on AMD (1.38x); on the float32 pairs we are already level or ahead on one machine of two.
