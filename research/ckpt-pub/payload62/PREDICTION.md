# Round 62 prediction (written 2026-11-30 before running)
The fitted order-1 figure of round 61b (19.2% of uint32) will NOT survive paying for the model. I expect:
sequential adaptive order-0 ~33% (same as fitted), sequential adaptive order-1 with a full 151k context much WORSE than
order-0 (the table never fills on 5 M tokens), and with the context hashed to 2^12-2^14 buckets ~26-30%, i.e. about
where zstd -19 already is (28.5%). Held-out order-1 ~30-34%. So my expectation is that the row CLOSES after all, and the
only real win on token data needs a model in the loop (ts_zip-style), which is a different product.
