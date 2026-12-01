# Round 61 predictions (written 2026-11-30 before running)
(1) KV cache, lossless, fp16: keys and values are activations, so flatter than weights. I expect ours 62-72% of raw
    (keys a little better than values), zstd -19 at 85-95%, exponent-byte entropy ~4.5-6 bits of 8. bf16 slightly worse
    than fp16 (fewer mantissa bits to throw away, wider exponent). Verdict rule: below 65% there is a prefix-cache story
    (1.5x on a disk cache where exactness matters); above 75% there is none.
(2) Token ids: order-0 entropy ~11-12 bits of a 152k vocabulary, order-1 ~9-10, so as uint32 that is 30-37% and as
    uint16 (not possible for this vocabulary) would be 60-75%. zstd -19 on uint32 ids should reach ~35-45% because the
    two high bytes are nearly constant. Our float path will do badly (ids read as floats are not what it models), maybe
    60-80%. So: zstd is already close to the order-1 floor, and a token coder is only worth it with a model in the loop
    (ts_zip territory, 3-5x better but needs the LM) -> I expect this row to CLOSE.
