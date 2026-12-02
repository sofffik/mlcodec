# Integer coder, step 1: cost on paper before any C (written 2026-12-02, before the run)

Design under test (numbers below are COMPUTED ideal code lengths, not a coder):
- value -> unsigned (zigzag after a predictor, or as it is)
- token: values below 16 are their own token; above, token = bit length + the two bits after the leading one,
  the rest of the bits are written raw (at most 256 tokens for 64-bit values)
- when the largest value in a block is below 256: the value is the token (exact order-0 code)
- static frequency table per block of 262144 values, 12-bit frequencies
- optional context for the token: the bit length of the previous value (1-D), or of the left and the upper value (2-D)
- predictors: none, previous value, 2-D median (LOCO-I, causal: no longitude wrap)

Bars:
- five synthetic checkpoint tensors, lzma: 22.4 / 44.4 / 80.9 / 26.1 / 3.7 % of raw; ours today 32.4 / 64.0 / 82.9 / 50.5 / 15.8 %
- ERA5 surface fields, study figure (median predictor + pcodec on the residuals): 8.85 / 8.01 / 6.24 / 4.98 bits a value;
  package today 11.43 / 10.57 / 9.88 / 6.42 on the fields it was run on

Predictions:
1. Synthetic tensors (independent draws, so order-0 entropy is the floor): 21-22 % / 42-43 % / 79-80 % / 25.0 % / 3.13 %,
   i.e. 1-2 points under lzma on each; contexts give nothing there (the draws are independent).
2. ERA5, no context: within 0.1 bit of pcodec on the same residuals.
3. ERA5, context = left + upper bit length: 0.2-0.5 bit under pcodec (3-6 %).
4. The study's predictor wrapped the longitude (column 0 predicted from the last column of the same row), which a decoder
   cannot do. Causal version: at most 0.01 bit worse.

Decision: if 1 and 2 hold, the C coder is built with exactly this design. If the tokens lose more than 0.3 bit to pcodec
anywhere, the token rule needs fitted bins before any C is written.

## Outcome (2026-12-02, after the run; see cost_model.log, postmortem1.log, test_fdli.log, era5_package.log)
1. HELD, better than predicted: 19.6 / 39.3 / 74.9 / 25.0 / 3.13 % computed, 19.62 / 39.24 / 74.91 / 25.01 / 3.13 % measured with the C coder (lzma 22.4 / 44.4 / 81.3 / 26.2 / 3.7 %).
2. FAILED: without a context the tokens cost 9.39 / 8.51 / 7.42 / 5.10 bits against pcodec's 8.82 / 7.99 / 6.24 / 5.07.
   Cause, measured: not the token rule (tokens 9.386 vs the order-0 entropy of the values 9.373; pcodec told not to
   difference 9.398) - pcodec differences the median residuals once more by itself. The study's "median + pcodec" was
   really "median + difference + pcodec".
3. HELD in size, with a different design than planned: a bank of exact predictors plus the contexts gives 8.55 / 7.62 /
   5.89 / 4.24 computed, 8.54 / 7.60 / 5.89 / 4.24 measured, i.e. 3-5 % under pcodec on three fields and 16 % on precipitation.
4. HELD: the causal predictor costs 0.001-0.013 bit more than the study's wrapped one (which a decoder could not have run).
