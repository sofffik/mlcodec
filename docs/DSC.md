# DSC Core · Dynamic Structural Compression

[Attention example](#1-attention-after-one-edit) · [Source history](#2-repeated-windows-in-source-code) · [Training results](#5-training-against-adamw) · [Next experiments](#6-what-to-test-next)

**Which parts of a neural network's work can we reuse when something changes?**
After a one-token edit, a local attention layer can keep outputs outside the edited token's reach.
After an optimiser step, the harder question is whether a representation built from earlier
gradients still captures enough of the loss surface to guide the next update.

DSC Core is Sofia Budman's research into neural network optimisation. [MLCodec](../README.md)
stores tensors losslessly. DSC Core studies computation during inference and training.
The combined system is unfinished and has no public MLCodec API.

| Question | What the evidence supports |
|---|---|
| Can we skip some attention outputs? | **Reproducible example.** A four-layer model recomputes 34 of 256 rows after one edit with a four-token window. Full causal attention needs 192 rows for the same edit. |
| Does reuse extend to real edits? | **Public data, small model.** On 45 pairs of source revisions, local attention recomputed 65.7% fewer output rows than prefix reuse. Elapsed time and memory remain unmeasured. |
| Can we compress gradients and curvature together? | **Internal experiments.** Some small models share useful directions. Peak memory and training quality at a fixed memory budget remain open. |
| Does DSC improve training? | **Preliminary.** DSC Light took longer per step than AdamW. It reached lower validation loss in five of six pairs at equal measured time. |

## 1. Attention after one edit

Run the [example](../examples/dsc_attention.py) and its [tests](../tests/test_dsc_attention.py)
from the repository root with Python and NumPy. No model download or native build is required.

```bash
python examples/dsc_attention.py
python -m unittest discover -s tests -p test_dsc_attention.py
```

The example replaces token 16 (counting from zero) in a 64-byte sequence. Each byte is a token.
It uses four single-head causal attention layers, fixed random embeddings and projections,
dimension 16, float64, no positional embeddings and no dropout. It computes
the original version alongside the edit. The table counts attention output rows for the edit only.

| Strategy | Rows per layer | Total |
|---|---|---:|
| Recompute the entire sequence | 64, 64, 64, 64 | 256 |
| Reuse only the unchanged prefix | 48, 48, 48, 48 | 192 |
| Reuse unaffected rows, window of 4 | 4, 7, 10, 13 | **34** |
| Reuse unaffected rows, full causal attention | 48, 48, 48, 48 | **192** |

With a window of four, the edited token affects itself and the next three positions in layer one.
Each additional layer extends that reach by three. Full causal attention can carry the edit
to every later token immediately. In that case the method gives no advantage over prefix reuse.

At layer `L` with window `W`, each output depends on at most `1 + L × (W − 1)` consecutive bytes.
The example looks up that entire byte string in the old version. With fixed weights and no
position-dependent inputs, a match can be reused even after an insertion or deletion shifts it.
It checks each layer against full recomputation with the **same attention mask** at absolute
tolerance `1e-12`. The tests use a separate dense implementation and cover shifted and repeated
contexts, overlapping edits, boundaries and unchanged inputs. Changing the window changes the model.

## 2. Repeated windows in source code

### Attention outputs on adjacent revisions

We ran the example on 51 complete revisions of six source files. For each file we compared
each revision with its immediate predecessor. Of 45 pairs, 44 changed length. The model used
a local window of 64 **byte tokens**. All 180 layer comparisons agreed with full recomputation
within `1e-12` in the CPU run (Python 3.12, NumPy 2.3.5, seed 42).

| Strategy for the new revision | Attention output rows across four layers |
|---|---:|
| Full recomputation | 7,826,216 |
| Reuse only the unchanged prefix | 5,705,172 |
| Reuse matching local contexts | 1,958,196 |

The prefix baseline counts rows from the first difference onward at each layer. Local reuse evaluated
**65.7% fewer rows** relative to that baseline. The code still projects the entire edited input
for layers with any missing rows. The counts exclude computing the original version, building
the dictionary, looking up contexts and copying outputs. They cannot predict speed or peak memory.
These random weights test numerical agreement only. The experiment says nothing about training quality.

### Historical estimate from byte windows

The [historical script](https://github.com/sofffik/mlcodec/blob/346609e14ac74c65f6ff780ab3d4e36922646d69/research/codec_free/dsc_versions.py)
asks how often the same local context occurs across revisions. Recounting the 51 revisions of
six files reproduced the [logged ratios](https://github.com/sofffik/mlcodec/blob/346609e14ac74c65f6ff780ab3d4e36922646d69/research/codec_free/dsc_versions.log).
The denominator counts distinct contexts within each file, summed over files.
The numerator is **2,013,533 byte positions** throughout.

| Context | Bytes per window | Distinct contexts | Positions per context |
|---|---:|---:|---:|
| Entire prefix | Up to current position | 1,449,172 | 1.39 |
| Layer 1 | 256 | 517,070 | 3.89 |
| Layer 2 | 508 | 566,953 | 3.55 |
| Layer 4 | 1,012 | 636,851 | 3.16 |
| Layer 8 | 2,020 | 735,598 | 2.74 |
| Layer 12 | 3,028 | 807,652 | 2.49 |

The script uses up to 60,000 bytes of each revision and counts distinct rolling hashes at every
byte. It approximates a token by four bytes and assumes a 64-token sliding window. At layer `L`
the context spans up to `4 × (1 + 63 × L)` bytes. It runs neither a tokenizer nor a model.
Matching bytes alone cannot establish that positions, masks and hidden states permit reuse.

### Reproduce both checks

From this repository's root, use a separate checkout with full history. The pinned revision
fixes the files and their histories. The first Python command checks attention outputs.
The second reproduces the historical script's rounded ratios.

```bash
git clone --branch dev https://github.com/sofffik/mlcodec.git mlcodec-history
git -C mlcodec-history switch --detach 346609e14ac74c65f6ff780ab3d4e36922646d69
python examples/dsc_attention.py --history mlcodec-history
python mlcodec-history/research/codec_free/dsc_versions.py mlcodec-history
```

## 3. Gradient and curvature compression

Sections 3–5 summarise the [research record of 2 December 2026](https://github.com/sofffik/mlcodec/blob/1a9a24fb4d2c84bc5ecb558935ba1a65c039e803/docs/DSC.md).
It distinguishes the author's runs from internal project checks. The underlying training code,
per-run logs and proofs are held separately. The public examples above do not reproduce these runs.

A gradient points in the direction of increasing loss. Curvature describes how that gradient
changes. DSC asks whether a small set of directions, called a map here, can represent several
quantities at once. Retained energy measures how much of a quantity the map captures.
Training loss and memory use need separate measurements.

| Experiment | Reported observation | Limit |
|---|---|---|
| Four synthetic 64 × 64 operators | Partly shared maps used 792 scalars versus 1,560 separately, a 49.23% reduction with error around 2e-14. | Each direction was shared by two operators by construction. A fully shared map at the same budget had 24.21% error. Scalar counts omit metadata and workspace. |
| Weights, activations, gradients and curvature | At a fixed dimension budget a shared map retained up to 1.95× as much energy on synthetic data and 1.10× on two trained language models. | The 277k and 5.2M models lost 4.4 and 1.6 points respectively against component-specific maps. |
| Curvature from gradients | A gradient map retained 97.7–99.8% of curvature energy in internal tests. | This does not establish a gradient compression ratio in bytes. |
| Map reuse | The author tried refreshing every 10 or 30 steps. Internal tests with maps aged 200–400 steps retained 97.9–99.5% of measured energy. | Long intervals still need a training comparison. |
| Curvature from anchor neurons and pairs | The author reported 25–29% error. Internal runs reported 3.8–10.9% at 277k parameters and 1.9–5.1% at 5.2M. | Two models cannot establish a scaling trend. |

## 4. When does reuse pay?

**Attention and projections.** If `X W` is already available, the identity
`(X + U Vᵀ) W = X W + U (Vᵀ W)` lets a low-rank edit reuse that product. The record reports
a baseline-to-reuse multiplication count ratio of up to 5.02× in selected operations and numerical errors near 1e-15.
Wall-clock speed remains unverified. A separate 5.07× timing claim on deliberately structured
inputs did not generalise to arbitrary data. Internal checks reproduced structure recovery only.

**DSC Execution v1.** For an operator `U C Uᵀ`, the implementation can either apply the factors
each time or compute and keep `U C`. The project recomputed the following summaries from the
author's results file. It did not rerun the timings. The 144 cases used synthetic updates,
64–512 rows and one CPU thread. Ratios above one favour the tested strategy.

| Comparison | Reported result |
|---|---|
| Always apply the factors / time of the selected strategy | **1.03× median, 1.63× best**. The selector chose the fastest strategy in 129/144 cases. An arithmetic rule did so in 98/144. |
| Always apply the factors / time with cached product | Median 0.75× for one use, 1.19× for eight and 1.27× for 32. |
| Rebuild product / time updating it in place | **0.85× median**. In-place updates won in only 10/72 cases. |

The strategies agreed to about 1e-15 in the reported runs. A larger run up to 2,048 rows timed out.
These measurements cover a matrix operation. They give no estimate of total training time or GPU speed.

## 5. Training against AdamW

**DSC Light 10** adds a correction to AdamW and collects map statistics every tenth step.
The author reports two comparisons on small CPU models. The distinction matters because
each corrected step costs more.

| Budget and metric | AdamW | DSC Light 10 | Relative change |
|---|---:|---:|---:|
| Time for 120 steps | 0.416 s | 0.497 s | **+19.5%** |
| Validation loss on structured data at equal time | 4.9992 | 4.9791 | −0.40% |
| Validation loss on code at equal time | 3.6076 | 3.5734 | −0.95% |

The equal-time budget was the measured duration of 120 AdamW steps. DSC Light reached lower
loss in **5 of 6 pairs**. The initialisations were reused from the main experiment. This small
comparison needs fresh seeds and per-run logs. Peak memory was unmeasured.

**Other training experiments used different controls.** These results cannot be added to the
DSC Light result.

- **Pair correction against AdamW.** On 326,592 parameters, 240 steps, 40 seeds and four learning
  rates, the internal comparison reported 0.92% lower loss against AdamW at its best rate and
  27 wins in 40 seeds. The rule used `c / (1 + sqrt(1 - c²))`. The original strength of 0.5
  gave a smaller 0.28% reduction. Assuming independent pairs without ties, 27/40 gives an exact
  sign-test p-value of 0.019 one-sided or 0.038 two-sided, before any allowance for rate selection.
  The snapshot contains no result for the proposed 21M-parameter run.
- **Gate-up coupling against plain Adam.** At 5.2M parameters and 800 steps, Fisher coupling
  improved loss in 7/8 runs at stable learning rates and empirical coupling in 8/8.
  Only three to four seeds were used.
- **Two-dimensional search.** True curvature improved on AdamW's step-length choice in only
  17/144 cases in the author's comparison.

## 6. What to test next

1. **Attention on a trained model.** Tokenise version pairs with the model's tokenizer.
   Include positional information, masks and model revision in the reuse decision. Check
   outputs against a full pass before timing anything. Compare prefix caching and local
   reuse, including projections, lookup and copies. Report median and tail latency, peak
   memory and the edit sizes where the overhead erases the gain.
2. **Training at equal time.** Tune AdamW and DSC Light with equal search budgets. Freeze the
   settings, then pair fresh seeds with identical initial weights and data order. Count map
   refreshes and device synchronisation in elapsed time. Publish validation loss at fixed
   times, time to a preset loss, peak memory and paired differences with uncertainty.
3. **Gradient and curvature storage.** Compare separate, shared and stale maps under the same
   byte budget. Count coefficients, indices, caches and scratch space. Track reconstruction
   error and final validation loss alongside actual peak bytes.

End-to-end acceleration, savings on large models and scientific novelty remain open questions.
The [original notes](https://github.com/sofffik/mlcodec/blob/1a9a24fb4d2c84bc5ecb558935ba1a65c039e803/docs/DSC.md)
also catalogue theorem checks, related optimisers, the Python execution prototype and the Rust
pair graph. The full DSC Curvature Optimizer remains a research goal.

Copyright (c) 2026 Sofia Budman. Licence details are in [LICENSE.md](../LICENSE.md).
