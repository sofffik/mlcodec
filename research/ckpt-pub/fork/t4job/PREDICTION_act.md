# Activations prediction (written 2026-11-30 before running)

Models: Qwen2.5-7B (SwiGLU: SiLU on the gate) and Phi-2 (2.7B, GELU "new"), real WikiText text, s = 8192, bf16.

A point that settles part of the question before any measurement: the activation OUTPUT is a deterministic function of
its INPUT, y = f(x), computed elementwise. Whenever the input is kept, the output costs 0 bits: recompute it (a few us,
memory-bound). So no coder on GELU/SiLU outputs can beat "keep the input, recompute the output", and that trick is old
(InPlace-ABN 2018, fused bias-GeLU recompute, memory-efficient SwiGLU in xformers). The only open question is how well the
INPUTS compress. I will measure that f(x) recomputed on the GPU is bit-identical to the stored output (it should be).

Numbers I expect (ratio = raw / coded, ours compact):
- activation INPUT (GELU fc1 output / SiLU gate): near-Gaussian, exponent-byte entropy ~4.5-5 bits, ours ~1.30-1.40x.
- activation OUTPUT alone (if stored without its input): GELU output has a pile near zero for negative inputs (exponent
  entropy ~5 bits, but not < 1 bit: the negative tail of GELU is small but not zero, so the exponent still varies);
  ~1.35-1.5x. SiLU output similar. The peer's "< 1 bit, 1.8-2.2x" I think is too optimistic: only exact zeros (ReLU)
  give that.
- down_proj input (SwiGLU product): ~1.35-1.45x. LayerNorm inputs (residual stream, heavy-tailed, outlier channels):
  ~1.30-1.40x. QKV input (normalised): ~1.30-1.35x.
- LCT-style (exponent byte Huffman-coded, sign+mantissa raw) within ~1-2% of ours on every tensor - it is the same idea
  as our 16-bit fast profile. Bit-plane (PlaneZip-style, planes compressed independently): close to ours, maybe a few %
  better on outputs where high mantissa planes are skewed.
- Weighted over the activation bytes: ~1.35-1.45x, i.e. at the LOW end of LCT/PlaneZip's range, no edge.
- Throughput: our CPU ~0.5-1.5 GB/s per thread, ~250x short of the ~256 GB/s break-even; even our GPU decode prototype
  (57-70 GB/s on a laptop 4050) is ~4x short on an H100. So against full recompute's 17x and the break-even: 0% of step
  time on default stacks. Verdict I expect: the GELU gap is NOT real for us - outputs are free by recompute, inputs
  compress like any bf16 tensor.
