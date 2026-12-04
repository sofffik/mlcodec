# Integer coder speed and token ids: predictions, written before each run

Branch `ints-speed`. Every run is on a free GitHub runner (workflow `codec.yml` of the bench-runner repository, branch
`ints-speed`), one job = one machine; speeds are compared only inside one job. Outcomes are appended under each
prediction after the run, with the raw file under `results/`.

How pcodec gets its speed (its public format notes, docs/format.md, read 2026-12-03): no context at all (one table
for the whole chunk), four interleaved tANS states (a table look-up, a shift and an add per symbol, no multiply; the
table has at most 2^14 entries), batches of 256 values where all the symbols of the batch come first and all the
offset bits after them (so the offsets are read in a second loop whose bit positions are a running sum, with no
dependence on the entropy decoder), differences undone by plain cumulative sums, and no checksum of the values.
Its entropy decoder therefore runs as four independent short chains.

## P1. Where our decode time goes (run P1, before any change)

What I expect from reading `decode_block`, before measuring:

1. Blocks coded with a context (modes 1 and 2) are the slow ones: the table of symbol i is chosen by the bit length
   of value i-1, so the four states stop being independent and every symbol waits for the one before it (table
   look-up in a 256 KB table, then a look-up of the bit-length class, then a store and a load of `nbl`).
   Prediction: 8-15 ns a value in the symbol loop for context blocks (25-45 cycles at about 3 GHz), against 2-4 ns
   for blocks without a context; in context streams the symbol loop is at least 70 % of `fdli_decode`.
2. Values from residuals plus the checksum: 1-3 ns a value for 4-byte output, more for 8-byte output (the checksum is
   one multiply chain per 8 bytes, about 2 ns per 8 bytes); under 25 % of the time on context streams, over 35 % on
   streams without context and without raw bits.
3. Tables and work memory: under 3 % for streams of 2^18 values or more; over 30 % for streams under 4096 values
   (the work area of 430 KB is cleared on every call and 256 KB of tables on every block).
4. The rules-c session wrote "the time is in the integer coder, not in the front end" for sao (205 MB/s against
   pcodec 1691). 205 MB/s is about 23 ns a value, more than point 1 alone explains. Prediction: `fdli_decode` is
   50-80 % of `rules.decode` time on sao at one thread, the rest is the Python front end (type conversions, the rule
   applied back, containers).
5. pcodec on the same whole numbers: 1-2.5 ns a value.
6. Token ids (copy mode): `fdli_decode` of the four streams is under 60 % of `ints.decode`; the rest is the rank
   table (a sort in NumPy), the expansion of the copies and the pools.

What each outcome decides:
- 1 holds: the first change is to shorten the chain with the bytes kept (a table that gives the next context
  directly), then measure what context blocks still cost; a new stream version only for what is left.
- 1 fails (the time is elsewhere): the first change goes where the profile says, not into the symbol loop.
- 4 at the low end: the front end has to be reported to the rules-c session, it is not mine to change.

### Outcome of P1 (run 47105352355, results/runP1; Xeon 6975P-C for sao, ERA5 and tokens, EPYC 9V45 for the tensors)

1. Ranking HELD, size of the effect FAILED on the low side: context blocks cost 5.0-7.8 ns a value in the symbol
   loop (Xeon; 4.2-4.9 on the EPYC), not 8-15; blocks without context 1.1-2.7 ns. Cause of the miss: I counted the
   chain at 3 GHz with a second-level-cache table; the hot contexts sit in the first-level cache and these CPUs run
   faster. The share held: 68 % (sao), 79 % (ERA5), 83 % (tokens) of `fdli_decode`.
2. HELD: values + checksum 1.1-1.7 ns per 4-byte value; the checksum alone 0.77 ns per 4-byte value, 1.37 ns per
   8-byte value. One exception: the median predictor's values cost 3.64 ns (precipitation), 30 % of that stream.
3. HELD: 0.1-2 % above 2^15 values; 78 % at 81 values (15 microseconds a call), 54 % at 1037, 25 % at 6009.
4. FAILED on the low side: 45.7 % of `rules.decode_records` on sao is inside `fdli_decode`, 54.3 % is the front end
   (17.1 ms; pcodec decodes the six columns in 3.15 ms). On ERA5 the coder is 74-80 %. Told to the rules-c session.
5. HELD for large streams (1.0-2.0 ns); 0.40 ns on 0..255 indices and 0/1 masks (below my range: with equal weights
   its table step is a shift and an add).
6. Borderline: 59.7 % and 62.1 % inside `fdli_decode`; the rest is the copy expansion (24-32 %), not the rank table.

Decision taken from it: shorten the context chain with the bytes kept (S1), then the checksum.

## P2. S1: the stepped decoder, same bytes (run P2)

Change: a block is decoded in steps of 1024 values, in three passes (symbols, raw bits, values); the context of the
next symbol comes from a byte table indexed like the symbol table, so a symbol waits for one load of the previous
one instead of three dependent memory operations; work memory is only what the decoder needs (328 KB, unused
context tables cleared once per call, not per block); the copy expansion moves 8 bytes at a time.
The format is untouched: the encoder is the same code.

Predictions (ratios against the old library built in the same job):
1. Context = previous value: symbols + raw bits 5.0-7.3 -> 2.0-3.0 ns a value (2-3 times faster).
2. Context = previous + upper: 7.5-7.8 -> 2.5-3.5 ns.
3. No context: within 15 % of before either way (two passes instead of one loop).
4. Values from residuals 0.34-0.9 -> 0.2-0.5 ns (the residuals stay in the first-level cache).
5. Small streams: 81 values 180 -> under 40 ns a value; 1037 values with a context 22 -> under 14.
6. All fdli streams of a case: sao 14.1 -> 7-9 ms, ERA5 2 m temperature 10.3 -> 5-6 ms, GPT-2 code tokens 8.5 ->
   3.5-4.5 ms; whole token decode 14.4 -> 7-9 ms (the copy expansion 4.6 -> under 2 ms).
7. Against pcodec on the same whole numbers: 2-3 times its time on context streams, 1.5-2.5 on the others. The 2x
   target is not expected to be met by this change alone: the checksum (0.77 ns) becomes 20-25 % of our time.
8. Bytes: the old and the new library write the same bytes for every stream and read each other's (0 differences).
What it decides: if 1-2 hold, the next change is a new stream version that only replaces the checksum by a
four-lane one (and whatever the new profile shows on top); if the context loops stay above 3.5 ns, the context
itself has to change in the new version (taken from the row above only), with its size cost measured first.

### Outcome of P2 (run 47108298495, results/runP2; sao + ERA5 on EPYC 9V45, tensors on EPYC 7763, tokens on Xeon 8573C)

Ratios are against the old library built and timed in the same job.
1. FAILED: context = previous value 1.16-1.39 x faster (symbols 3.9-5.3 ns on the Xeon 8573C token streams; 2.34 ns
   on sao, EPYC 9V45), not 2-3 x. Cause: the remaining chain per symbol is still one table load plus a shift, and
   the class table (16 contexts x 4096 bytes = 64 KB) does not stay in the first-level cache, so the load is a
   second-level hit (about 14 cycles) on most symbols. A chain across consecutive values cannot be made shorter
   than one load; the four rANS states wait for one another through it.
2. FAILED: context = previous + upper 3.42-3.50 ns on EPYC 9V45 (1.11-1.20 x faster), not 2.5-3.5 x.
3. HELD at the edge, on the wrong side: no context 0.85-0.98 x (up to 15 % SLOWER). Cause: the separate raw-bit
   pass costs 1.55 ns a value (a pre-pass that sums the bit counts, then the reads), more than the fused loop did.
4. HELD: values from residuals 0.19-0.36 ns (median predictor and two-row predictors 0.7-1.0).
5. Small streams: not measurable in this run (the profile's small streams were all above 14,000 values).
6. FAILED: sao streams 9.91 -> 8.52 ms (predicted 7-9 from 14.1 on another CPU: ratio 1.16, not 1.6-2);
   GPT-2 tokens 10.81 -> 8.21 ms (1.32 x); whole token decode 14.6 ms; copy expansion still 24-31 %.
7. FAILED: ours takes 2.0-2.8 x pcodec's time on large no-context tensors, 3.3-6.0 x on context streams.
8. HELD: 63 streams, the two encoders wrote the same bytes for all, each library read the other's streams exactly.

Decision: the same-bytes route is used up at about 1.2-1.4 x. The context chain and the checksum are in the
format, so the rest needs stream version 3 (P3).

## P3. Stream version 3 (run P3)

Change (new FDLI stream version 3, written from now on; version 2 streams still decode):
- blocks with a context: lane j of the four rANS states codes the values j*q .. j*q+len-1 (q = a quarter of the
  block) and the context comes from the same lane, so the four lanes decode as four independent chains. Size cost:
  the first value of each lane has no context, and in the first row of each lane the upper value is missing.
- checksum in four independent lanes, fed step by step while the values are in the first-level cache.
- raw-bit pass without the pre-pass that summed the bit counts (one bound check per step of 1024 values).
Local check before the run: 8 streams 1,133,630 bytes in version 2, 1,133,675 in version 3 (+0.004 %).

Predictions (same job, against the old library on its own version-2 stream):
1. Context = previous value: symbol loop 3.9-5.3 -> 1.6-2.4 ns a value (the four chains run side by side; the class
   table still misses the first-level cache, but four misses overlap).
2. Context = previous + upper: 3.4-3.5 (EPYC 9V45) -> 1.6-2.4 ns.
3. Checksum 0.93 -> 0.25-0.4 ns per 4-byte value, 1.87 -> 0.5-0.8 per 8-byte value.
4. Raw-bit pass 1.55 -> 1.0-1.3 ns a value.
5. Whole fdli streams against pcodec on the same whole numbers: 1.4-2.2 x its time on context streams (sao, ERA5,
   token streams), 1.6-2.2 x on the large no-context tensors. The 2x target is met on at least half of the cases.
6. sao end to end through `rules.decode_records`: fdli part 8.5 -> 4-5 ms on the EPYC 9V45 class; the whole decode
   still 2-4 x slower than OpenZL trained, because the front end (11 ms there) is not mine. OpenZL trained in the same
   job: 450-600 MB/s decode (its own report), so our end-to-end sao will NOT reach the first bar; the integer-coder
   part alone will be faster than OpenZL's whole decode.
7. Size: version 3 within +0.1 % of version 2 on every case (ERA5 with rows of 1440: +0.02-0.1 %).
8. 0 differences: the new library asked for version 2 writes the old bytes, and both read version 2 exactly.
9. sao size: on the streams where pcodec is smaller (4.4-6.5 % on three streams of 259,000 values), the cause is the
   coding of the residuals, not the predictor: pcodec on our own residuals without its delta is within 1 % of its
   best; our token binning loses 0.1-0.3 bit against the value-level entropy there.

## T1. Token ids: where xz -9e gains over our copy mode (run T1, job 4)

Ours today on GPT-2 code (from run P2's stream sizes): literals 1.206, literal runs 0.181, match lengths 0.311,
match distances 1.045 bits a token (2.743); xz -9e 2.62. Measured by lzma_cost on xz's own stream.
Predictions:
1. xz's distances cost about the same per token as ours (1.0-1.2): its four repeat distances save on few matches
   (10.7 % of our matches reuse the last distance).
2. The gap is in the literals: xz pays 0.9-1.1 bits a token for literal bytes against our 1.21, and most of its
   literal bytes are "after a match" (matched literals coded against the byte the match would have given), because a
   token that breaks a match usually shares its upper bytes with the predicted one.
3. xz's is_match flags + rep choice cost less than our literal-run stream (0.12-0.15 against 0.18).
4. Most xz copies are ragged (start or length not on a 4-byte boundary): it matches parts of tokens.
5. lc0 lp2 pb2 (the 4-byte setting) is within 1 % of the default lc3.
What it decides: the largest part (literals or distances) is the first thing to change in our copy mode; if 2
holds, literal coding after a match with the predicted token as context; if 1 fails (distances), repeat distances.

### Outcome of T1 (run 47112776661, results/runT1, EPYC 9V74)

Bits a token, ours / xz -9e (split by lzma_cost; its stream decoded exactly and its costs add up to the stream size):
| stream | ours | literals | runs | lengths | distances | xz | literal bytes | is_match | rep choice | lengths | distances |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 code | 2.743 | 1.206 | 0.181 | 0.311 | 1.045 | 2.617 | 0.466 | 0.019 | 0.074 | 0.535 | 1.523 |
| GPT-2 docs | 3.692 | 2.033 | 0.229 | 0.287 | 1.144 | 3.602 | 0.930 | 0.034 | 0.093 | 0.604 | 1.940 |
| Qwen code | 5.069 | 2.833 | 0.313 | 0.317 | 1.605 | 4.795 | 0.862 | 0.049 | 0.154 | 0.812 | 2.917 |
| Qwen docs | 4.024 | 2.509 | 0.232 | 0.248 | 1.034 | 3.903 | 0.975 | 0.061 | 0.107 | 0.632 | 2.127 |
1. FAILED: xz pays MORE for distances (1.5-2.9 against our 1.0-1.6).
2. FAILED in the way it was meant: xz pays far less for literals (0.47-0.98 against 1.21-2.83), but not because its
   literals are cheaper: a literal token costs xz about 14 bits (two literal bytes of 6-8 bits) against our 10.2. It
   has far fewer literal tokens: 204,000 literal bytes on GPT-2 code (at most 204,000 tokens, at least 102,000)
   against our 355,170 literal tokens. Copies cover 98 % of its bytes against 88 % of our tokens; it has 390,000 copy
   packets (65,000 at a repeat distance) against our 229,000 matches, 7.5 tokens long on average against our 11.5.
   Cause, from the counts: short copies (1-2 tokens) and four repeat distances, which our format does not allow
   (shortest match 3 tokens, one repeat distance).
3. HELD: is_match + rep choice 0.09-0.22, against our runs 0.18-0.31.
4. HELD: 99 % of xz's copies are ragged (they start on the zero upper bytes of a token).
5. HELD: lc0 lp2 pb2 within 0.2 % of the default.
Decision: change C1 = copies from one token at four repeat distances.

## C1. Copy mode with short repeat copies (new piece kind FDLY; FDLZ still read)

Change: matches at one of the four last distances may be 1 token long or more (new distances still 3 or more); the
distance stream holds 0-3 for the four repeat distances (the used one moves to the front, a new one is pushed in,
as in LZMA) and d + 3 for a new distance; lengths are stored minus 1. The optimal parse keeps the four repeat
distances along the best path to every position.
Predictions (same four streams, runner):
1. Literal tokens fall by 25-45 % (GPT-2 code 355,000 -> 200,000-265,000); matches rise by 40-80 %.
2. Size: -2 to -5 % on every stream; at least two of the four end at or under xz -9e (GPT-2 code 2.743 -> 2.60-2.69,
   Qwen code 5.07 -> 4.85-4.97 - the Qwen gap of 5.7 % is not closed by this alone).
3. Decode speed changes by under 15 %; encode speed falls by 10-30 % (four repeat candidates at every position).

### C1 checked on the laptop before any runner time (sizes are the same on every machine; tok_local.npy, the first
4,194,304 GPT-2 tokens of this project's own text; recorded on the whole array: lzma -6 2.207, xz -9e 2.148)

| parse | literals | matches | literals / runs / lengths / distances, bits a token | total |
|---|---|---|---|---|
| FDLZ (shortest copy 3, one repeat distance) | 294,517 | 169,455 | 1.051 / 0.143 / 0.224 / 0.790 | 2.208 |
| FDLY (C1) | 313,079 | 167,335 | 1.101 / 0.146 / 0.243 / 0.710 | 2.201 |
Whole array through the package: 2.209 -> 2.201 bits a token (-0.4 %), exact.
1. FAILED: literals did not fall, they rose by 6 %; the parse took 14,048 copies of 1-2 tokens and 13,000 copies at
   repeat distances 1-3. Cause: at our prices a one-token repeat copy (run entry + length + repeat code, about 8 bits)
   saves little against a literal (10.4 bits), and taking it moves the run and length streams' statistics.
2. FAILED: -0.4 %, not -2 to -5 %.
Post-mortem of the hypothesis behind it (that xz wins by covering more tokens with short copies): xz's literal token
costs about 14 bits (two literal bytes) against our 10.4, so short copies pay for xz where they do not pay for us.
The copy counts in T1 are a consequence of xz's byte-level prices, not a thing we are missing.

Three more candidate causes, each measured on the same laptop parse (FDLZ):
- context for the run, length and distance streams (previous run, previous length, repeat or not): 0.01-0.10 bit
  each, i.e. under 0.3 % of the total. The three streams are at their order-0 entropy (2.51 / 3.90 / 13.8 bits a match).
- the literal right after a copy against the token the copy would have given: equal 0 %, same upper byte 17.5 %.
  Not a usable signal at this size.
- literals by their move-to-front position: 10.55 -> 10.52 bits a literal (-0.3 % of the total).
What is left is the literal coding itself: a static table per piece costs 10.3-10.6 bits a literal, while the same
literals in windows of 4,096 have 8.9 bits of entropy (tok_cause.log) - xz's probabilities adapt as it goes, ours do
not. Closing that needs an adaptive coder for the literal stream (a model that learns while it decodes), which is a
different decoder with a different speed; not built here.

### Outcome of P3 (run 47112376889, results/runP3; sao, ERA5 and tokens on EPYC 9V74, tensors on EPYC 7763)

1. HELD: context = previous value 1.78-2.50 ns a value in the symbol loop (was 3.9-5.3 on the Xeon, 2.34 on 9V45).
2. HELD: previous + upper 2.56-2.89 ns (was 3.4-3.5).
3. HELD: checksum 0.39-0.44 ns per 4-byte value (was 0.77-0.93).
4. FAILED: raw-bit pass 1.1-1.4 ns a value, not 1.0-1.3 at the top of the range; it is now 21-34 % of the time.
5. Mostly HELD: fdli streams take 1.82-2.39 x pcodec's time on the same whole numbers on sao (2.24), ERA5
   temperature and pressure (2.27-2.28), token streams (2.37-2.39), large tensors (1.82-2.26); NOT on
   0..255 indices (5.07), 0/1 masks (3.72), position ids (4.13), precipitation (3.88: the median predictor's values
   take 46.6 % of that stream). The 2x target is met on uint16 ids only (1.82).
6. HELD as predicted, including the failed bar: sao end to end 313 MB/s at one thread (23.13 ms; 63 % of it outside
   fdli_decode). OpenZL trained in the same job: 2,214,299 bytes, 515-524 MB/s (13.8-14.1 ms, its own report). Our
   integer coder part alone: 8.40 ms. Ours is 3.4 % smaller than OpenZL trained.
7. HELD: +0.134 % on sao + ERA5 (the largest), +0.002 % on tensors, +0.000 % on tokens.
8. HELD: 63 streams, 0 differences.
9. FAILED for two of three streams: the cause is the PREDICTOR on streams 8 and 11 (ours takes the difference of
   neighbours: 7.49 / 7.48 bits; without it pcodec gets 7.16 / 7.02, and our own residual entropy is 7.62 / 7.57).
   Our predictor is chosen on the first 65,536 values only when a stream has one block (259,000 values here). Stream
   7 (5.12 against pcodec 4.90) is the token binning: 0.234 bit above the value entropy, as predicted.

## P4. Fixes after P3, measured together (run P4)

Changes: predictor chosen on windows spread over the whole stream (version 3 only); the rank form (values by
frequency rank) is tried when the plain coder is 0.15 bit or more above the sample entropy (was 1.0); median
predictor without branches; copy expansion 16 bytes at a time; one thread pool per process; copy mode 2 (C1) and the
deeper search for repeats (C2, default 256 candidates).
Predictions:
1. sao: 2,138,166 -> 2,095,000-2,115,000 bytes (streams 8 and 11 lose about 0.3 bit a value, stream 7 0.1-0.2):
   at or below pcodec given our step (2,098,410) - within 0.8 % of it at worst.
2. ERA5 total precipitation: values from residuals 3.6 -> 1.0-1.6 ns; that stream 1.5-2.3 x faster in its values pass.
3. Token streams on the runner, default (256 candidates): -1.5 to -2.5 % (GPT-2 code 2.743 -> 2.68-2.70); copy=1024
   another -0.3 to -0.5 %; at most one of the four at or under xz -9e. Encode 2-4 x slower at 1024.
4. Copy expansion 29-37 % -> 15-25 % of the token decode.
5. The new library asked for version 2 still writes the old bytes (the sampling change is version 3 only): 0 differences.

### Outcome of P4 (run 47116178870, results/runP4; sao + ERA5 on Xeon 6975P-C, tensors EPYC 7763, tokens Xeon 8573C)

1. HELD: sao 2,138,166 -> 2,100,021 bytes (-1.8 %), 0.08 % above pcodec given our step (2,098,410), inside the band.
   OpenZL trained in the same job: 2,212,470 bytes, decode 510-565 MB/s; ours 307 MB/s end to end (fdli part
   7.13 ms = 1,017 MB/s; the front end is 69 % of the decode).
2. FAILED on the low side: median predictor's values pass 3.6 -> 2.19 ns (predicted 1.0-1.6); the precipitation
   stream is 1.99 x faster than the old library in all, and takes 3.27 x pcodec's time (was 3.88).
3. Partly HELD: default 256 candidates gives -2.0 / -1.1 / -0.5 / -0.8 % (GPT-2 code, GPT-2 docs, Qwen code, Qwen
   docs; predicted -1.5 to -2.5: two of four in the band); copy=4096 another -0.3 to -0.7 %; NONE at or under
   xz -9e: +2.0 / +0.9 / +5.0 / +2.0 % at 4096, +2.7 / +1.4 / +5.2 / +2.3 % at the default. Encode FELL more than
   predicted: 3.4-4.2 MB/s at the default (was 12.8-14.0), 0.4-1.8 MB/s at 4096; xz -9e 1.9-2.2 MB/s.
4. Not measurable: the profile wrapper times fdli_lz_expand, and copy mode 2 calls fdli_lz_expand2, so the copy
   expansion is counted in the "front end" of P4 (45-54 % of the token decode outside fdli_decode). Whole token decode
   at one thread: 1,307 MB/s (GPT-2 code) and 1,032 MB/s (Qwen docs), was 835 and 657 in P1.
5. HELD: 71 streams, 0 differences; version 2 bytes identical to the old library.
Regressions seen in the same job: one-byte tensors in direct mode 0.88 x (2.48 -> 2.81 ns: the token-to-value pass
the stepped decoder added), uint16 ids 0.95 x.

## R1. sao against OpenZL trained on more machines (format-v1, dev 9b11aa9; jobs 5-8 on x86, job 5 on ARM)

One measurement so far (run 47125638176, EPYC 9V45): ours 2,085,613 bytes at 647 MB/s, OpenZL trained 2,210,422 at
583-593 MB/s. Each job now measures both on its own machine (ours without phase timers, best of 15 decodes).
Predictions:
1. Sizes are the same on every machine (2,085,613; OpenZL's training may vary by a few hundred bytes).
2. x86 (Intel Xeon and AMD EPYC classes): ours faster than OpenZL trained on every job, by 5-20 %.
3. ARM (if the runner exists for this repository): the order may flip - ours has no SIMD either way, OpenZL's
   decoders are tuned for x86 as well as ARM; I give it even odds.
What it decides: if 2 holds on all x86 jobs, the sao row can go on the front page as "smaller and faster to decode
than OpenZL trained, measured on N machines"; any x86 job where OpenZL is faster turns the claim into a range.

### Outcome of R1 (runs 47139941805 x86, 47139986842 ARM; results/runR1x86, runR1arm)

| machine | ours bytes | ours decode (best of 15) | OpenZL trained bytes | OpenZL decode (best of 3, its report) | ours vs OpenZL time |
|---|---|---|---|---|---|
| AMD EPYC 7763 | 2,085,613 | 17.43 ms, 416 MB/s | 2,229,687 | 17.19 ms, 422 MB/s | 1.4 % slower |
| AMD EPYC 7763 | 2,085,613 | 17.56 ms, 413 MB/s | 2,214,061 | 17.33 ms, 419 MB/s | 1.3 % slower |
| AMD EPYC 9V74 | 2,085,613 | 17.43 ms, 416 MB/s | 2,229,328 | 14.27 ms, 508 MB/s | 22 % slower |
| Intel Xeon 6975P-C | 2,085,613 | 16.05 ms, 452 MB/s | 2,215,789 | 13.86 ms, 523 MB/s | 16 % slower |
| ARM (Neoverse, part 0xd49) | 2,085,613 | 21.49 ms, 338 MB/s | 2,214,217 | 15.78 ms, 460 MB/s | 36 % slower |
| AMD EPYC 9V45 (rules-c, run 47125638176) | 2,085,613 | 11.21 ms, 647 MB/s | 2,210,422 | 12.22 ms, 593 MB/s | 9 % faster |
Ours encode 11.7-16.7 MB/s; OpenZL trained compress 69-81 MB/s (earlier runs). Every decode exact.
1. HELD: our size is the same on every machine; OpenZL's training varies (2,210,422-2,229,687). Ours 5.6-6.5 % smaller.
2. FAILED: OpenZL trained decodes faster on 3 of 4 x86 jobs (tie on two EPYC 7763, 16-22 % faster on 9V74 and Xeon).
3. OpenZL faster on ARM by 36 %.
Cause of the miss: I predicted from one machine (9V45), and the ratio between the two codecs moves by 1.5 x from
machine to machine (ours 11.2-17.6 ms on x86, OpenZL 12.2-17.3). What in our decode depends so much on the CPU is
measured next (R2: the split on each machine).

## R2. Where our sao decode time goes on each machine (jobs 9-12 x86 + one ARM, no OpenZL)
Prediction: the C integer coder part scales like OpenZL across machines (within 20 %); the Python part (rules front
end + ints containers, about 4.5 ms on 9V45) is what grows to 8-10 ms on the slower machines and on ARM.
What it decides: if the Python part is the cause, the fix is in the front end and the containers (C for the per-column
glue), not in the coder; if the coder part is, the fix is the vectorised decoder (format 2).

### Outcome of R2 (runs 47144571101 x86, 47144617220 ARM; results/runR2x86, runR2arm; library with phase timers)

| machine | our decode | inside fdli_decode | everything else (rules front end, ints containers, C rank step) | fdli streams vs pcodec on the same numbers |
|---|---|---|---|---|
| AMD EPYC 9V45 | 11.22 ms | 5.84 ms (52.6 %) | 5.38 ms | 2.54 x |
| AMD EPYC 7763 | 17.86 ms | 8.75 ms (49.7 %) | 8.98 ms | 2.23 x |
| AMD EPYC 9V74 | 18.85 ms | 9.74 ms (52.2 %) | 9.01 ms | 2.22 x |
| Intel Xeon 8573C | 20.56 ms | 9.11 ms (44.9 %) | 11.32 ms | 2.31 x |
| ARM (aarch64) | 18.94 ms | 8.70 ms (47.0 %) | 9.98 ms | 2.04 x |
FAILED: the two halves scale TOGETHER (45-53 % in the coder on every machine). The 9V45 runs both our C coder and our
Python part about 1.6-1.8 x faster than the other machines, while OpenZL gains only about 1.17 x there; that is why
9V45 alone put us ahead. Cause of my miss: I assumed the machine difference sat in the Python part; it sits in how
much faster the 9V45 runs plain scalar code of every kind, ours and Python's, compared with OpenZL's.
Consequence: to be faster than OpenZL trained on every machine we need about 1.25 x on Xeon and 9V74 and 1.4 x on ARM
on the WHOLE decode. Neither half alone gets there: removing the whole non-coder half would be needed for 1.4 x if the
coder stayed; a vectorised coder (format 2) would take roughly 25-30 % off the total at most (the coder is ~50 %).

## W1. Every millisecond of the sao decode (jobs 13-14 x86 + 13 ARM; sao_where_job.py)
Sofi (2026-12-04): "somewhere there is a mistake, it should be better". Laptop check on synthetic records first: of
3.0 ms, 1.2 ms in C functions and 1.8 ms in Python and numpy; zlib.crc32 of the whole rebuilt file 0.6 ms (a second
checksum on top of the integer coder's own per-stream checksums), 75 astype calls, 50 cumsum calls a decode.
Predictions for real sao on the runner (9V74-class, about 17.5 ms a decode):
1. C functions about 9.5-11 ms (fdli_decode about 9.7, the rest of fdlr C under 1.5); Python + numpy 6-8 ms.
2. zlib.crc32 alone 1-1.5 ms (7.25 MB at 5-7 GB/s), the single largest avoidable item.
3. ints.decode's per-call container work (struct, cumsum, empty, pools) and the astype copies together 1.5-3 ms.
What it decides: items that repeat checks already done, or copy data only to change its type, are mistakes to remove;
if they add up to over 3 ms, removing them alone puts us level with OpenZL on 9V74 / Xeon.

### Outcome of W1 (runs 47308846796 x86 EPYC 9V74 x2, 47308879916 ARM; results/runW1x86, runW1arm)

Per decode, best of 30 (no wrappers): 14.25 / 14.37 ms on EPYC 9V74, 14.30 ms on ARM.
| item | EPYC 9V74 | ARM |
|---|---|---|
| fdli_decode (19 streams, integer coder) | 7.41 | 7.44 |
| fdlr_unrank (rules, C) | 1.15 | 0.69 |
| fdli_unrank (integer coder, C) | 0.82 | 0.95 |
| fdlr_apply (rule back to floats, C) | 0.72 | 0.65 |
| fdlr_join (columns into records, C) | 0.58 | 1.11 |
| fdlr_ints_into + lookup_into + addblk | 0.52 | 0.53 |
| zlib.crc32 of the whole rebuilt file (Python) | 1.63 | 1.50 |
| the rest of Python and numpy | 1.8 | 1.8 |
1. HELD for C (11.2 / 11.4 ms), FAILED for Python: 3.4 / 3.3 ms, not 6-8.
2. HELD: crc32 1.5-1.6 ms, the largest single non-coder item.
3. FAILED on the high side: container work + astype together under 1 ms.
NEW and larger than any item: the same machines decoded in 14.3 ms here but 17.4 ms (9V74) and 21.5 ms (ARM) in R1,
where the timing was the best of 15 decodes right after the encode; here it is the best of 30 after one decode.

## W2. Does our decode speed up with repetition, and why (jobs 15-16 x86 + 15 ARM; sao_warm_job.py)
Prediction: decodes 1-15 are 15-40 % slower than decodes 16-60, with 2,000-4,000 minor page faults each in the early
ones (the output and column arrays, 7-15 MB, mapped fresh from the system every time) and near 0 later; with glibc told
to keep freed memory the early decodes are as fast as the late ones.
What it decides: if so, (a) every earlier one-shot speed of ours was taken partly cold, OpenZL's one-shot numbers
included, so the comparison must be redone with the same method for both; (b) our decode should reuse its buffers or
allocate once, so that a single decode is as fast as a warm one - that is a real defect to fix.

### Outcome of W2 (runs 47309455358 x86, 47309500695 ARM; results/runW2x86, runW2arm)
FAILED: there is no warm-up. Decodes 3-60 have 0-2 page faults and the same time (EPYC 9V74 14.2-14.6 ms, EPYC 7763
17.4-18.5, ARM 14.5-16.1); only decode no. 2 has 488 faults (+0.5-1 ms); glibc's keep-freed-memory setting changes nothing.
So R1 (17.4 ms on a 9V74, 21.5 on ARM) and W1/W2 (14.3 on a 9V74 and on ARM) differ because they ran on DIFFERENT
hosts of the same CPU name: the same code on the same CPU model varies by 20-50 % between runner hosts. A comparison
is only valid inside one job, and one job per CPU model is too few; OpenZL must be measured in turn with ours.

## W3. Fast CRC-32 (fdli_crc32), then ours and OpenZL measured in turn (jobs 0 + 17-20 x86, 0 + 13 + 17 ARM)
Change (no change to stored bytes; tests/test_format_frozen.py passes): every CRC-32 of the package (the rebuilt file,
the columns, the copy and rank pieces) through fdli_crc32 = carry-less multiply folding on x86-64, the CRC32X
instruction on AArch64, slicing by 8 elsewhere; the .tobytes() copies before the CRC removed. Laptop: equal to zlib on
20,000 + 5,002 cases; 7.25 MB in 0.40 ms against zlib's 3.61 ms.
Predictions:
1. crc32 1.5-1.6 ms -> 0.15-0.35 ms on the runner (x86 and ARM); the ARM instruction path passes the test there.
2. sao decode 14.3 -> 12.8-13.2 ms on a 9V74 / ARM host (-1.1 to -1.5 ms).
3. Paired, 5 rounds a machine: OpenZL trained still faster on most x86 hosts and on ARM, by 5-20 % instead of 16-36 %.
What it decides: if 3 holds, the remaining gap is the coder itself (about half the decode, 2.2-2.5 x pcodec on the
same numbers) - format 2 with a vectorised symbol loop; the front-end C items (unrank, apply, join: 2-3 ms) next.

### Outcome of W3 (runs 47310974484 x86, 47311013207 ARM; results/runW3x86, runW3arm)
Tests pass on x86 and ARM, crc32 equal to zlib on both (the ARM path uses the CRC32X instruction).
1. HELD on ARM: the whole-file CRC 1.50 -> 0.39 ms (W3 job 13; ARM sao decode 14.30 -> 13.33 ms there, -0.97 ms).
2. HELD in direction: ARM -0.97 ms; the x86 hosts are other hosts, so no same-host before/after for them.
3. FAILED in our favour. Paired, 5 rounds a machine, our decode and OpenZL's decompress in turn on the same host:
| host | ours, median of 5 | OpenZL trained, median of 15 | ours faster | rounds where ours was faster |
|---|---|---|---|---|
| AMD EPYC 9V74 | 13.16 ms | 14.34 ms (2,226,655 B) | +9.0 % | 5 / 5 |
| AMD EPYC 7763 | 16.39 ms | 16.88 ms (2,228,353 B) | +3.0 % | 5 / 5 |
| AMD EPYC 7763 | 16.51 ms | 18.17 ms (2,229,575 B) | +10.0 % | 5 / 5 |
| AMD EPYC 7763 | 16.09 ms | 18.58 ms (2,213,155 B) | +15.5 % | 5 / 5 |
| ARM (part 0xd49) | 16.17 ms | 15.99 ms (2,214,656 B) | -1.1 % | 0 / 5 |
Ours 2,085,613 bytes on every host (5.8-6.4 % smaller). Every decode exact.
Post-mortem of R1 (where OpenZL looked 16-36 % faster): two causes, both measured. (a) Host variance: the same CPU
name differs by 20-50 % between hosts, and R1 measured the two codecs minutes apart once each. (b) The whole-file CRC
ran in zlib's portable code (1.5-1.6 ms of 14 ms). Sofi was right that there was a mistake: (b) was one.
