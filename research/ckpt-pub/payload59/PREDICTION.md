# Round 59 predictions (written 2026-11-30 before running): why GGUF gives nothing, and what would give something
A. Inside ONE file the quantizer has already removed the redundancy: it picks scales so the codes use the full range.
   So I expect the 4-bit codes at 3.95-4.00 bits of 4 (<=1% gain), Q8_0 int8 at 7.2-7.45 bits of 8 (~7-10%), and the
   per-block fp16 scales to compress well (~40-60%) but they are only 2-11% of the bytes. Context (order-1, position in
   block, sign of the scale) should add < 1 point. Floor for a whole file: Q8_0 ~92-93%, Q4_K ~95%, Q5_K ~97-98% - i.e.
   the order-0 estimate of round 58b is already close to the floor, and no clever model inside one file changes that.
B. The real redundancy is ACROSS the quants of one model: a quantizer repo holds Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16 of the
   SAME weights. Given the Q8_0 reconstruction and the smaller file's own scales, each 4-bit code should be predictable
   to within +-1, so I expect residual entropy ~1.0-1.6 bits per code instead of 4, putting a Q4_K_M file at ~35-50% of
   its size when stored next to the Q8_0 of the same model. Xet dedupes identical chunks only, so it gets 0 of this.
C. If the repo also holds F16/bf16, the quants are a deterministic function of it, so in principle ~0 bytes; but the
   quantizer version and the imatrix would have to match exactly, which I do NOT expect to be reproducible in practice.
