# DSC Core · Dynamic Structural Compression

[Простыми словами](DSC.ru.md) · [Trained model](#trained-next-byte-predictor) · [CPU timings](#when-does-reuse-save-time) · [Run the example](#1-attention-after-one-edit) · [Training results](#5-training-against-adamw) · [Next experiments](#6-what-to-test-next)

**You change one function near the top of a long file. How much work must an AI editor repeat?**
A prefix cache saves the work before the edit. A model with local attention looks only a limited
distance back. Once the changed lines are out of reach, much of the rest of the file looks
exactly as it did before. The model can reuse the results it saved for those passages.

This could help a coding assistant recheck a file after each edit, a review tool compare
successive patches, or a document editor revisit a long draft. The best case is a small
edit followed by a long unchanged passage. If you append a line, the prefix cache already
covers the old text. For unrelated files, searching for matches adds work.

DSC Core is Sofia Budman's research into neural network optimisation. [MLCodec](../README.md)
stores tensors losslessly. DSC Core studies computation during inference and training.
The combined system is unfinished and has no public MLCodec API.

| Question | What the evidence supports |
|---|---|
| Can we skip some attention outputs? | **Reproducible example.** A four-layer model recomputes 34 of 256 rows after one edit with a four-token window. Full causal attention needs 192 rows for the same edit. |
| Does reuse extend to real edits? | **Public data, small model.** On 45 pairs of source revisions, local attention recomputed 64.7% fewer output rows than prefix reuse. [Measured times](#when-does-reuse-save-time) include the cost of finding matches. |
| Does it work after training? | **Trained byte predictor.** On the same pairs, [local reuse](#trained-next-byte-predictor) took 1.38 s versus 4.65 s for prefix reuse. Predictions matched full scoring. |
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
The example keeps the common prefix. It then probes up to 256 positions in the remaining
text and extends exact byte matches in both directions. It finds those runs once. Each layer
discards the first `L × (W − 1)` positions of a matched run because they could still see the edit.
With fixed weights and no position-dependent inputs, later positions are safe to reuse even if
the edit moved them. A missed match means extra computation. An append or truncation takes
the prefix path directly.

The example checks each layer against full recomputation with the **same attention mask** at absolute
tolerance `1e-12`. The tests use a separate dense implementation and cover shifted and repeated
contexts, overlapping edits, boundaries and unchanged inputs. Changing the window changes the model.

## 2. Repeated windows in source code

### Trained next-byte predictor

Can we update a score for each position after someone edits a file? We [trained a small
attention model](../benchmarks/bench_dsc_trained.py) to predict the next byte from 16 preceding
bytes. It returns the most likely byte and the negative log probability of the actual byte.
For example, a tool could highlight surprising text. Whether such highlights identify bugs
or help reviewers is an open question.

This is a separate model from the four-layer example. It has 35,072 parameters, one attention
head, learned relative position biases and a 256-way output. We trained all parameters with
Adam for 1,200 updates (seed 42, batches of 256, learning rate 0.01). Each batch samples one
of eight source files and then positions in that file. The six evaluation file paths are
excluded from training. Shared code across paths and revisions was not deduplicated.

We froze the weights and scored 45 adjacent revision pairs. The first 16 bytes provide context.
Reusing the loss requires an exact match of **all 17 bytes**, including the target. All 1,955,834
predictions for the new versions matched full scoring. Each loss matched within `1e-12`.
Top-1 accuracy was 40.79% against 33.80% for predicting the most frequent successor of the
preceding byte in the training corpus. Mean loss was 2.434 nats per byte.

| Time on CPU across all pairs | New versions only | Old and new versions |
|---|---:|---:|
| Full scoring | 6.41 s | 12.58 s |
| Prefix reuse | 4.65 s | 10.82 s |
| Reuse matching passages | **1.38 s** | **7.55 s** |

The [raw results](../benchmarks/dsc_trained.csv) use three timed repeats per method with rotating
order. We summed per-pair medians and added one initial pass per pair in the last column.
The timer includes matching, copying, model computation and producing both outputs. File I/O,
training (6.20 s once), reference checks and reporting are excluded. We used the same single-thread
CPU setup as the [attention microbenchmark](#when-does-reuse-save-time).

Local reuse beat prefix caching in **43/45 pairs**, saving 70.4% on edits or 30.3% including
the first pass. This result concerns rescoring files with a fixed model. It does not measure
training acceleration or autoregressive generation.

Run from this checkout with NumPy. Use files of at least 17 bytes, or prepare the
[history checkout](#reproduce-the-measurements) to repeat the full evaluation.

```bash
python benchmarks/bench_dsc_trained.py --files before.py after.py
python benchmarks/bench_dsc_trained.py --history mlcodec-history > trained.csv
```

### Four-layer attention with random weights

We ran the [four-layer example](../examples/dsc_attention.py) on 51 complete revisions of six source files. For each file we compared
each revision with its immediate predecessor. Of 45 pairs, 44 changed length. The model used
a local window of 64 **byte tokens**. All 180 layer comparisons agreed with full recomputation
within `1e-12` in the CPU run (Python 3.12, NumPy 2.3.5, seed 42).

| Strategy for the new revision | Attention output rows across four layers |
|---|---:|
| Full recomputation | 7,826,216 |
| Reuse only the unchanged prefix | 5,705,172 |
| Index every context at each layer | 1,958,196 |
| Find unchanged runs once | 2,011,785 |

The prefix baseline counts rows from the first difference onward at each layer. Local reuse evaluated
**64.7% fewer rows** relative to that baseline. Searching for runs misses some short matches,
so it computes more rows than the exhaustive dictionary. It avoids rebuilding an index at each
layer. The projections span the first through the last missing row, plus the preceding inputs
needed for the first window.

### When does reuse save time?

A small edit near the start leaves many results worth recovering after the edit. When text is
appended, keeping the prefix already saves almost all the work. Here are [eight repeats](../benchmarks/dsc_scenarios.csv)
per case on 4,096 random bytes (seed 2026). Times are median milliseconds for the new input
with the previous version available. Each insertion adds one byte.

| Change | Full pass | Prefix only | Dictionary per layer | Find runs once |
|---|---:|---:|---:|---:|
| Insert at byte 128 | 49.63 | 49.25 | 10.38 | **2.36** |
| Insert at byte 2,048 | 51.85 | 29.47 | 10.28 | **2.52** |
| Append | 56.66 | 0.54 | 9.68 | 0.40 |
| Replace the entire input | 48.95 | 49.55 | 57.01 | 49.60 |

On append, the prefix and run methods take the same computation path. Treat the small
difference as timing variation. A completely new file offers no useful work to reuse.

### Timings on the 45 revision pairs

The [raw measurements](../benchmarks/dsc_history.csv) contain four repeats per method and pair.
The table sums the median edit time for each pair. The last column adds one pass over each
original version (23.06 s total). All times are in seconds.

| Method | Edits with prior results available | Originals and edits |
|---|---:|---:|
| Full recomputation | 24.47 | 47.52 |
| Prefix reuse | 17.82 | 40.88 |
| Dictionary per layer | 11.31 | 34.36 |
| Find runs once | **6.66** | **29.72** |

Finding runs once reduced total edit time by **41.1%** versus indexing every window and
**62.6%** versus prefix reuse. It beat those methods on 45/45 and 43/45 pairs respectively.
With original processing included, the saving over prefix reuse was 27.3%.
The cached outputs of the four layers occupied 7.4–37.8 MiB per original. This excludes the input,
temporary workspaces and Python objects. Peak memory remains unmeasured.

Line endings illustrate the limit. Eight pairs switched between LF and CRLF, inserting
or removing a byte on nearly every line. That breaks many contexts. The example preserves
the input bytes even when the extra work leaves little opportunity for reuse.

Both losses to prefix reuse came from this group. On `mlcodec/gguf_repo.py` at `0bb713`
and `src_c/ggufq.c` at `fec349`, the run method eliminated only 2.45% and 1.19% of the
remaining rows. A separate check alternating the two methods 12 times per pair gave
median times of 512 vs 523 ms and 466 vs 446 ms respectively (runs vs prefix).
One ranking reversed. These follow-up measurements are excluded from the totals.

The [benchmark](../benchmarks/bench_dsc_attention.py) used Python 3.12.16, NumPy 2.3.5,
OpenBLAS 0.3.30 with one thread, Linux x86-64 and an AMD EPYC 9V74 CPU. Each method uses the
same four layers, 64-byte local window and attention kernel. The timer includes reading the
input bytes into the model, searching for matches, projecting inputs, computing missing rows
and copying results. It excludes Git, disk I/O, model initialisation and numerical checks.
The benchmark checks every layer against a
full pass after every repeat, with absolute tolerance `1e-12`.

One warm-up per method on the first pair precedes the measured edits. Method order rotates
across repeats. Each edit starts with the same previous version. The cost of processing that
version is measured once per pair. These are independent pairs, so a revision may count as
the new version in one pair and the old version in another.

This measures a small NumPy attention model on one CPU. A trained language model may use
different tokens, positions, attention patterns and kernels. Its latency and training
quality need their own tests.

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

### Reproduce the measurements

To try a real edit, start with two small nonempty files. Supply the older file first.
The script reads local bytes without executing the contents. It prints the median time
for each method and checks the model outputs. A lower `local` time than `prefix` means
searching beyond the first difference paid for itself on this pair.

```bash
python -m pip install numpy
python benchmarks/bench_dsc_attention.py --files before.py after.py
```

For the four synthetic cases, run these commands from the repository root in a POSIX shell.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python benchmarks/bench_dsc_attention.py --scenarios > scenarios.csv
```

For real edits, use the same environment and a separate checkout with full history.
The pinned revision fixes the files and their histories. The final command reproduces the
older byte-window estimate.

```bash
git clone --branch dev https://github.com/sofffik/mlcodec.git mlcodec-history
git -C mlcodec-history switch --detach 346609e14ac74c65f6ff780ab3d4e36922646d69
python examples/dsc_attention.py --history mlcodec-history
python benchmarks/bench_dsc_attention.py --history mlcodec-history > history.csv
python mlcodec-history/research/codec_free/dsc_versions.py mlcodec-history
```

## 3. Gradient and curvature compression

Sections 3–5 summarise the [research record of 2 December 2026](https://github.com/sofffik/mlcodec/blob/1a9a24fb4d2c84bc5ecb558935ba1a65c039e803/docs/DSC.md).
It distinguishes the author's runs from internal project checks. The underlying optimiser code,
per-run logs and proofs are held separately. The public examples above do not reproduce these optimiser comparisons.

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

1. **Attention on a production model.** Tokenise version pairs with the model's tokenizer.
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
