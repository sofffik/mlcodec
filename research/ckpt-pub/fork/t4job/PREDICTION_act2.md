# Where can lossless activation coding improve? Predictions BEFORE the run (2026-12-01)

Data from run 1 (Qwen2.5-3B s=8192, Phi-2 s=2048): ours ~1.50x on every type = LCT-style exponent Huffman; bit-plane
beat us only on qkv_in (1.66x vs 1.50x). Our coder sees each value with block-local statistics only; it uses no
structure ACROSS channels, tokens or layers. Three places where structure exists on paper:

1. Channel: a norm output is x/rms(x) * gamma_c, so its scale is set per channel by gamma_c; the residual stream has a
   few huge outlier channels. Exponent depends on the channel.
   Prediction: H(exponent | channel) is 0.8-1.2 bits below H(exponent) on qkv_in (this IS the bit-plane gap),
   0.3-0.6 on ln_in / act_in / down_in. Coding channel-major (transposed) recovers most of it: qkv_in 1.50 -> 1.65x.
2. Token: the same channel at the next token. Prediction: small, H(e | e of previous token) <= 0.3 bits below H(e)
   except outlier channels (constant across tokens).
3. Layer: activation checkpointing stores the residual stream at EVERY layer, and x_{l+1} = x_l + update, with the
   update small against x_l in the middle layers. Prediction: the exact integer difference of the ordered bf16 bit
   patterns of adjacent layers has 2-4 bits less entropy than x itself: residual stream 1.50x -> 1.8-2.2x over all 36
   layers stored together. This is the biggest one if it holds.

Decision: layer-difference >= 1.8x on the full residual stack -> build a "stack" mode (who pays: activation
offload / checkpoint storage in training, pipeline sends of consecutive micro-batches do not apply). Channel-major
>= +10 % on a type -> add a transpose option (one line for the user). Below that: activations closed for lossless.
