# Applying three of Sofi's "verified but unused" stages inside the codec and the training stack (written 2026-12-02, before the runs)

Sofi (2026-12-02): "there IS a place to apply them; find the reason and fix it."
The reason they sat unused: I only re-ran each stage on its own data and never asked where the codec has the problem
that stage solves. Three such places exist.

## 1. BlockLZ (LITERAL / COPY parse) -> real token-id streams (mode tok)
The integer coder built today has no memory of earlier values; it was measured only on independent draws. Real token
ids repeat phrases; lzma finds them. Test: real text (Python standard library sources; system documentation) through
two real tokenizers (GPT-2, Qwen2.5), 3 M tokens each; our coder as it is, lzma, xz -9e, zstd -19, pcodec, and a COPY
front end (greedy parse; literals / lengths / distances / flags each through our coder, sizes summed).
Predictions, bits per token:
- our coder as it is: 10-11.5 on code, 10.5-12 on documentation; lzma 6.5-8.5: we LOSE to lzma by 25-40 %.
- with the COPY front end: within 10 % of lzma either way on code (code repeats a lot), 0-15 % behind xz -9e.
Decision: front end at least 20 % under the plain coder -> the COPY mode goes into the C coder, with her
block-independent optimal parse instead of my greedy one. Otherwise closed.

## 2. Layout discovery + MDL selector over a layout library -> quant types the parser does not know (mode layout)
Ternary-Bonsai: the Q2_0 file costs 82.3 % and the PTQ1_0 file 98.0 % because their types (ids 42 and 143) are opaque.
If the three files hold the same ternary weights in different packings, one predicts the others completely.
Predictions:
- Q2_0 vs PQ2_0 (ids 42 / 142): the same symbols under some layout of the library, >= 99 % equal: 55 %.
- PTQ1_0 (id 143, 1.6 bits a weight) vs either: >= 99 % equal under a base-3 layout: 45 %.
- the block length is found from the data (column-entropy spread) for at least two of the three types: 70 %.
If both hold, those two files become links: the repository goes from 66.2 % to about 35 % (computed: 4.5 GB of 12.8 saved).
Decision: >= 99 % on a pair -> a "same symbols, other packing" segment kind in the container, chosen by coded length.
Below 90 % everywhere -> the files are different quantisations and stay as they are.

## 3. DSC subgraph merging -> batches of versions of one file (measured locally, dsc_versions.py; no prediction was
written before this one - it was a count, run at once)
Real git history of the mlcodec repository, six most-edited files, 4-13 versions each, window 64 tokens a layer
(tokens approximated by 4 bytes): prefix sharing (what a prefix cache gives) 1.4x; her sharing of every identical
window 3.9x at layer 1, 3.2x at layer 4, 2.5x at layer 12. Her reported 1.9-2.9x on synthetic batches holds on a real
workload. It needs a model with sliding-window attention; none of our training runs has one, which is why it was unused.

## Outcomes (2026-12-02; tok_result.txt, layout_result.txt)
### 1. COPY parse on real token ids (3 M tokens each), bits per token
| tokenizer, text | ours as it is | ours + COPY (greedy prototype) | lzma -6 | xz -9e | zstd -19 | pcodec |
|---|---|---|---|---|---|---|
| GPT-2, code | 9.41 | 3.28 | 2.74 | 2.62 | 2.99 | 7.61 |
| GPT-2, documentation | 10.78 | 4.24 | 3.66 | 3.60 | 4.08 | 9.91 |
| Qwen2.5, code | 11.82 | 5.92 | 4.85 | 4.81 | 5.46 | 11.14 |
| Qwen2.5, documentation | 11.35 | 4.57 | 3.96 | 3.90 | 4.43 | 11.15 |
- My prediction of the plain coder against lzma FAILED badly: I said we lose by 25-40 %; we lose by 2.4-3.4x. Real token
  text repeats far more than I assumed (77-90 % of the tokens sit inside a match of mean length 5.5-8.9 tokens).
  pcodec, which also has no memory, is in the same place (7.6-11.2).
- The COPY front end cuts the plain coder by 50-65 % - far past the 20 % bar, so the mode gets built.
- "Within 10 % of lzma on code" FAILED: the greedy prototype is 15-22 % behind lzma and 4-10 % behind zstd -19.
  What the prototype lacks and her BlockLZ has: an optimal parse instead of a greedy one; also no repeat-of-last-distance.
### 2. Layout discovery on Ternary-Bonsai
- HELD: the block length is found from the data for all three types: T42 = 18 bytes / 64 weights (2 + 16, two bits a
  weight), T142 = 34 bytes / 128 weights (2 + 32), T143 = 28 bytes / 128 weights (1.75 bits a weight).
- Q2_0 against PQ2_0: one tensor of three (output.weight, 1.0 G weights) holds EXACTLY the same 2-bit symbols in both
  files (1.0000 equal, 0 bits given the other); token_embd 0.36 and blk.2.ffn_gate 0.81 do not match under the library.
  Not settled: three tensors only; the library has no row/column order hypothesis.
- PTQ1_0 against either: 0.32 = chance. My base-3 layout was the plain one; ggml's own ternary type scales the base-3
  number to the full byte and packs 5 + 4 digits; that layout was not in the library. Not settled.
Next: the library extended (ggml's scaled base-3 with 24 x 5 + 2 x 4 digits, transposed order) and every one of the 202
tensors compared, so that the share of the two files that becomes a link is a number.
