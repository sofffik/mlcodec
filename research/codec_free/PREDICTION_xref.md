# A quant repository without a float file: a reference from ANOTHER repository (written 2026-12-02, before the run)

Case: HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced holds one Q4_K_M file (7.38 GB) and no float file. Alone it
packs to 96.82 % (runs 6 and 7); Xet stores 98.69 %. Its model card names the base: google/gemma-4-12B-it, and the name
says it comes from the QAT checkpoint. The base model's files are public in other repositories.
Question: what does the file cost when a file of the base is already in the store? Marginal cost =
container([reference, file]) - container([reference]), with today's container code, nothing changed.

Five references, one job each:
0. plain base, float (unsloth gemma-4-12b-it-BF16.gguf, 23.8 GB)
1. QAT base, Google's own Q4_0 quant (7.0 GB)
2. another uncensored fine-tune of the QAT base, float (huihui abliterated bf16, 23.8 GB)
3. QAT base, a K-type quant (unsloth UD-Q4_K_XL, 6.7 GB)
4. plain base, the same quant type (unsloth Q4_K_M, 7.1 GB)

Predictions (target file, % of its own size; today 96.8 %)
- 0 (plain float): 60-90 %. QAT training moved every weight by an amount comparable to the 4-bit step, so the plain
  base predicts the codes poorly.
- 2 (sibling fine-tune, float, same QAT base): 15-45 %. Both are small edits of the same QAT weights; where neither
  touched a matrix the codes come out exactly.
- 1 and 3 (QAT base as a quant): the container picks the "finest" file as the seat by type, so the direction may turn
  round (the base predicted from the target). The marginal cost still measures the pair: 30-70 %.
- 4 (plain base, same type): 80-97 %, the same reason as 0.
Chance that at least one reference brings the file under 50 %: 65 %.
Risks: tensor names may differ between converters (then nothing pairs and the cost stays ~97 %); a 24 GB float file on a
16 GB machine may run out of memory.

Decision: under 50 % with a public reference -> build "reference from another repository" into the repo mode (the
reference named by hash, not stored again) and re-measure the 7 % of Hub bytes that have no float file. Above 80 % with
every reference -> this repository really has no usable reference outside its own unpublished float file, and stays at 95 %.

## Outcome (2026-12-02, free runners, run 46925978568; xref_results/). Every file of every pair rebuilt exactly.
Target: HauhauCS ...-Q4_K_M.gguf, 7.38 GB; alone 96.82 %, Xet 98.69 %.
| reference already in the store | its size | target given the reference | my prediction |
|---|---|---|---|
| another uncensored fine-tune of the QAT base, float (huihui abliterated bf16) | 23.8 GB | **7.13 %** (0.53 GB) | 15-45 % |
| QAT base, K-type quant (unsloth UD-Q4_K_XL) | 6.7 GB | **18.45 %** (1.36 GB) | 30-70 % |
| QAT base, Google's own Q4_0 quant | 7.0 GB | **21.47 %** (1.59 GB) | 30-70 % |
| plain base, float (unsloth BF16) | 23.8 GB | 72.26 % (5.33 GB) | 60-90 % |
| plain base, same quant type (unsloth Q4_K_M) | 7.1 GB | 74.06 % (5.47 GB) | 80-97 % |
- "At least one reference under 50 %" (I gave 65 %): HELD, three of five, the best at 7 %.
- Three of my five ranges FAILED on the good side: the QAT-family references are far better than I expected. With the
  sibling fine-tune 98.27 % of the codes come out exactly - the two files are nearly the same weights.
- The plain base (the one the model card names) gives only 72 %: the card's `base_model` is NOT the right reference;
  the right one has to be searched among the related repositories.
- In the two quant-reference pairs the container turned the direction round (the target became the seat and the base
  quant was predicted from it); the marginal cost is still what a store holding both would pay.
- Speed is poor with a float reference: pack 18-22 MB/s, unpack 31-51 MB/s (law exact only 13-72 %); with a quant
  reference pack 50-73, unpack 95-161 MB/s.
By the decision rule the feature gets built: a reference from another repository, named by hash and not stored again,
plus a cheap way to pick the nearest relative. Then the "no float file" share of the Hub (about 7 % of GGUF bytes) is re-measured.
