# Integer coder: decode speed and token ids (branch ints-speed, 2026-12-03)

Everything measured on free GitHub runners (bench-runner workflow codec.yml, branch ints-speed); speeds compared only
inside one job; every stream decoded and compared; every number has its raw file under `results/run*/`.
Predictions written before each run, with their outcomes: `PREDICTIONS.md`.

## Ledger: one line per change

| change | measured result | run |
|---|---|---|
| phase timers (-DFDLI_PROF only) | context blocks were 68-83 % of decode; sao: the integer coder is only 46 % of `rules.decode_records`, the front end 54 % | P1 |
| stepped decoder, same bytes (3 passes of 1024 values, next-context byte table) | 1.16-1.39 x on context streams, 0.85-0.98 x (slower) without context | P2 |
| stream version 3: four lanes over quarters of a context block | context symbol loop 3.4-7.8 -> 1.8-2.9 ns a value; size +0.002 to +0.13 % | P3 |
| version 3: four-lane checksum fed while values are in cache | 0.77-0.93 -> 0.39-0.48 ns per 4-byte value | P3 |
| raw-bit pass without the pre-pass | 1.55 -> 1.0-1.4 ns a value (did not reach the predicted 1.0-1.3 at the top) | P3 |
| predictor chosen over the whole stream (v3) + rank form tried from 0.15 bit | sao 2,138,166 -> 2,100,021 bytes (-1.8 %) | P4 |
| median predictor without branches | 3.6 -> 2.19 ns a value in its values pass | P4 |
| copy expansion 16 bytes at a time; one thread pool per process | not separable in P4 (see PREDICTIONS P4.4); token decode 835 -> 1,307 MB/s overall | P1/P4 |
| copy mode 2 (FDLY): one-token copies at four repeat distances | -0.4 % on the local GPT-2 array; literals ROSE 6 % | laptop |
| contexts for run / length / distance streams | under 0.1 bit each: nothing to gain, the streams are at their order-0 entropy | laptop |
| literal after a copy against the predicted token | equal 0 %, same upper byte 17.5 %: no usable signal | laptop |
| literals by move-to-front position | -0.3 % | laptop |
| adaptive bit-tree literal coder (LZMA style) | 10.55 -> 10.50 bits a literal: nothing | laptop |
| deeper match search (12 -> 256 candidates, default; 1024 / 4096 on request) | -0.5 to -2.0 % at 256, -0.8 to -2.6 % at 4096; encode 3-4 x slower | P4 |

## Where we stand (P4, one thread)

Decode, the integer coder's streams against pcodec 1.1.0 (level 8) on the SAME whole numbers, same job:
| case | ours / pcodec time | before this branch |
|---|---|---|
| sao (12-18 streams) | 2.29 x | 4.2 x (P1) |
| ERA5 2 m temperature / pressure | 2.29 / 2.35 x | 4.8 / 4.7 x |
| ERA5 precipitation (median predictor) | 3.27 x | 6.2 x |
| token streams (copy mode parts) | 2.4-2.5 x | 5.3-5.9 x |
| large tensors (ids, smooth field) | 1.81-2.27 x | 2.1-4.0 x |
| 0..255 indices / 0/1 mask / position ids | 5.0 / 3.7 / 4.2 x | 6.2 / 4.9 / 7.0 x |
Target "within 2x of pcodec at equal or smaller size": met on uint16 ids only (1.81 x); 2.2-2.35 x on the main
cases. Measured reason it stops there: our time a value is symbols 1.7-2.4 ns (about 18 instructions a symbol:
instruction throughput, not a dependency chain any more) + raw bits 1.0-1.4 ns + values 0.15-0.6 ns + checksum
0.4 ns; pcodec's whole decode is 1.6-2.1 ns a value. Getting under 2 x needs a vectorised (AVX2, 8-lane) rANS
symbol loop and a vectorised raw-bit pass - not built here.

sao end to end against OpenZL trained (same job, P4): ours 2,100,021 bytes at 307 MB/s; OpenZL trained 2,212,470
bytes at 510-565 MB/s. Our integer coder part alone is 7.13 ms (1,017 MB/s), faster than OpenZL's whole decode
(12.8-14.2 ms); the rest (16.5 ms, 69 %) is the rules front end (`mlcodec.rules`, branch rules-c, not mine).

Token ids (P4, Xeon 8573C), bits a token, ours default / copy=4096 / xz -9e:
GPT-2 code 2.688 / 2.669 / 2.618; GPT-2 docs 3.652 / 3.635 / 3.601; Qwen code 5.044 / 5.038 / 4.796;
Qwen docs 3.993 / 3.985 / 3.905. Target "not larger than xz -9e" NOT met: +0.9 to +5.0 % at best.
Measured reason: our four streams are at their order-0 entropy; xz's lead comes from byte-level adaptive modelling
inside its copies (a token as two literal bytes plus ragged copies, T1); none of five token-level fixes reached 0.5 %.

## After P4: rank form decoded in C (format unchanged)

The rules-c session measured that `ints._unrank` cost 1.06 ms of a 15.79 ms sao decode (EPYC 9V45, run 47123841160):
a `np.lexsort` of the dictionary and a `np.take` of the ranks on every decode. New `fdli_unrank` (C): the same order by a
stable radix sort on the count (the dictionary is stored ascending, so lexsort((vals, -cnt)) = stable sort by
descending count), then the look-up with a bound check. Checked against numpy on 300 cases (ties, counts up to 2^32-1,
widths 1/2/4/8, ranks out of range refused): 0 differences. Laptop, nv 60,000 / n 259,000: 0.75 ms against
lexsort 2.72 + take 1.80 ms (laptop timing; not yet measured on a runner).

## sao against OpenZL trained, one job, after the merge of rules-c and ints-speed (cc025aa)

Run by the rules-c session (bench-runner run 47125638176, job saoprof, EPYC 9V45, one thread); I decrypted and read its
raw files (rules_results_saoprof.txt, rules_results_openzl.txt) myself:
| codec | bytes | decode, 1 thread | encode |
|---|---|---|---|
| ours (mlcodec.rules + fdli v3) | 2,085,613 | 11.21 ms = 647 MB/s (C integer coder 5.79 + rank step 0.74 + rules front end 4.51 ms) | not measured in this job |
| OpenZL 0.3.0 trained on the file | 2,210,422 | 12.22-12.44 ms = 583-593 MB/s (its own report) | 76-81 MB/s |
| pcodec given our step (earlier run) | 2,098,410 | - | - |
Ours is 5.6 % smaller and 9-11 % faster to decode than OpenZL trained, and 0.6 % smaller than pcodec given our step.
The first bar (not slower than OpenZL trained at one thread, at equal or smaller size) is met. No "NOT EXACT" line in
either file; the saoprof file has no exactness line of its own.

Merged into dev at 9524072; format frozen at dev 9b11aa9, tag format-v1 (FDLI v3, FDLJ, FDLY, FDLR). After the merge:
tests/test_ints.py, tests/test_format_frozen.py and research/intcoder/fuzz_copy.py pass on 9b11aa9 (laptop).

## 2026-12-04: sao against OpenZL trained, measured in turn on 5 hosts (supersedes the single-machine rows above)
After the fast CRC-32 (fdli_crc32; the stored bytes are unchanged, test_format_frozen passes). One thread; ours = best
of 15 decodes in a fresh process, OpenZL = its decompress timing; 5 rounds alternating on each host (W3):
| host | ours | OpenZL trained | ours faster |
|---|---|---|---|
| AMD EPYC 9V74 | 13.16 ms = 551 MB/s | 14.34 ms = 506 MB/s | +9.0 % |
| AMD EPYC 7763 (3 hosts) | 16.09-16.51 ms = 439-451 MB/s | 16.88-18.58 ms = 390-430 MB/s | +3.0 / +10.0 / +15.5 % |
| ARM (Neoverse, part 0xd49) | 16.17 ms = 448 MB/s | 15.99 ms = 454 MB/s | -1.1 % (tie) |
Size: ours 2,085,613 bytes everywhere; OpenZL trained 2,213,155-2,229,575 (its training varies): ours 5.8-6.4 % smaller.
Encode: ours 11.7-16.7 MB/s; OpenZL trained compress 69-81 MB/s (training on the file 10-14 minutes extra).
Claim that holds: smaller than OpenZL trained on every host, faster to decode on every x86 host measured (4 of 4,
5 of 5 rounds each), level on ARM.
