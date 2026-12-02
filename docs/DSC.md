# DSC Core: the research beyond the codec

> Status: **research**. Separate mechanisms are implemented and tested; the full system is not assembled yet.
> Author: Sofia Budman. Numbers in the column "Author's experiments" come from her own runs. Numbers in the column
> "Re-check" were measured again by this project on its own runs; where a re-check gives a different number, both are
> shown. Last updated 2026-12-02.

## 1. In plain words

The work started as a mathematical codec (mlcodec). It grew into a wider idea: **an additional mathematical system
inside a neural network that collects useful information and helps the network avoid unnecessary work.** The system
is called **DSC Core** (Dynamic Structural Compression).

The finding behind it: the different parts of a neural network (its **weights**, **activations**, **gradients** and
**curvature**) partly hold the same mathematical information. Today each part is handled by its own algorithm. DSC
Core studies whether that information can be found once and then used for several tasks at the same time:

- compressing data,
- speeding up computation,
- optimising training,
- saving memory.

It is the same principle as mlcodec's: **find the rule that produced the numbers, and reuse it instead of
recomputing or storing everything.** mlcodec uses the rule to store files; DSC Core uses it while the network
computes and trains.

## 2. Results so far

These are results of separate experiments, **not** a combined speed-up of one network.

| Result | Author's experiments | Re-check (this project) |
|---|---|---|
| Shared computation in a Transformer with local attention (versions of one input share work) | up to **3.84x** less computation on small models | on real versions of real files (the git history of this repository, attention window 64 tokens): 3.9x at layer 1, 3.2x at layer 4, 2.5x at layer 12. Counts repeated computation, not wall-clock time; needs a model with sliding-window attention |
| Fewer operations in attention and projections | up to **5.02x** (33-86 % fewer multiplications) | numbers match her files. This is a count of multiplications; wall-clock time is not measured yet |
| Shared storage of mathematical structures | up to **49.23 %** saving on constructed data | evidence file not yet in this repository. Her shared-basis experiment for four operators (synthetic): sharing helps 3.4-3.9 points, the hybrid parts add at most 0.5; re-run from scratch, 68 of 69 log lines identical |
| One shared map of the four components | up to **1.95x** more energy kept at the same dimension budget (synthetic) | on trained language models (277 k and 5.2 M parameters, real text): **1.10x**; the loss against each component's own map is 4.4 / 1.6 points |
| Reusing old information: coefficients updated without rebuilding the map | shown by bounds (theorems 60-61) | a map 200-400 training steps old keeps 97.9-99.5 % of the energy; the bounds hold everywhere (28-1080x on the safe side) |
| Curvature from a few anchor neurons plus pairs | error 25-29 % | error 3.8-10.9 % (277 k model) and 1.9-5.1 % (5.2 M): better on real models, and better with size |
| Automatic choice of the algorithm | implemented and tested (35 of 40 correct choices) | on trained models the choice from control probes was the best one in 8 of 15 cases; a wrong choice cost at most 0.003 |
| Mathematical results | theorems up to **No. 78** | theorems 20-61 checked by hand: the algebra is correct; on trained models the constructions of theorems 44-61 hold. Theorems 62-78 not yet checked |

## 3. The latest stage: reuse instead of recomputing

A neural network keeps solving similar mathematical problems with slightly changed input numbers. Instead of solving
each one from scratch, DSC keeps part of the previous solution and updates only what changed. The mathematics now
says **when this pays off and when a full recomputation is cheaper**.

In the latest tests (author's experiments, DSC Execution v1) the largest speed-up was **1.63x**, but the median only
**1.03x**: there is no universal gain yet. The next target is a more expensive operation, where reuse can pay more:
updating the **preconditioner**, the part of an optimizer that chooses the direction of each training step.

What the experiment measures (re-check: recomputed from her `results.json`, not re-run). An operator is held in a
compact form U C U^T. It can be applied in the compact form every time, or its product U C can be computed once,
kept, and reused. A selector decides which, from measured costs; a "ski-rental" rule decides when to switch if the
number of future uses is unknown (never more than 2x the best possible; checked on 60,000 cases, worst 1.98).

| Re-check | Result |
|---|---|
| Exactness | every strategy gives the same result to 1e-15 |
| The 1.63x / 1.03x | match: time of always using the compact form divided by the time of the selector's choice, 144 cases, single-thread CPU |
| The selector | chose the fastest strategy in 129 of 144 cases; its worst choice cost 1.33x. A plain arithmetic rule was right in 98 of 144 |
| Keeping U C | pays only when reused: slower for a single use (median 0.75x), faster for 8 uses (1.19x) and 32 uses (1.27x) |
| Updating the kept U C in place instead of recomputing it | **slower** than recomputing at these sizes (median 0.85x; faster in 10 of 72 cases). The 1.63x comes from the selector, not from in-place updates |

The sizes were small (matrices of 64 to 512 rows; her larger run up to 2,048 exceeded the time limit), single-thread,
and the updates were synthetic, not a real training trace. Loss, training time, peak memory and GPU speed were not
measured. The author claims no novelty for this stage: it is classical matrix-chain reassociation, materialised
views and ski rental.

## 4. Training against AdamW (measured by this project)

The DSC Curvature Optimizer itself is not built yet. What has been measured are two simpler optimizers from the
same line of work:

| Optimizer | Model | Result |
|---|---|---|
| Exact pair rule: Adam's direction corrected within pairs of strongly coupled neurons, coefficient c / (1 + sqrt(1 - c^2)) | 326,592 parameters, 240 steps, 40 seeds, 4 learning rates | loss **-0.92 % ± 0.20** against AdamW at its best learning rate; better in 27 of 40 seeds (sign test p = 0.019); better than AdamW at the same learning rate at all four rates. The author's original setting (strength 0.5): -0.28 %, not significant |
| Gate-up coupling from the Fisher information (her theorem 42) | 5.2 M parameters, 800 steps, 3-4 seeds | better than plain Adam in 7 of 8 runs at the stable learning rates (-1.0 to -1.1 %); the empirical coupling in 8 of 8 (-1.2 to -1.7 %). Too few seeds for a firm conclusion |
| Exact pair rule | 21 M parameters | running |

Only the loss is compared so far. **Training speed and memory against AdamW have not been measured yet**; they are
part of the next runs.

## 5. What it could give

If DSC Core becomes a complete system, a neural network could:

- spend less computation on training;
- use less RAM and GPU memory;
- reuse mathematical information between its components;
- choose the cheapest way to compute by itself;
- possibly train faster and better.

These are goals, not results.

## 6. How close it is

| Level | Status |
|---|---|
| Mathematical foundation | in place (theorems up to No. 78; 20-61 checked) |
| Experimental algorithms | in place |
| Tests on small neural networks | done |
| One working DSC Core system | in development |
| Better than AdamW | small but statistically significant gain on a 0.33 M-parameter model; 5-21 M under test; not shown at scale |
| Tests on large LLMs | not done |
| Confirmed scientific novelty | not yet. Nearest known work: structured second-order optimizers (K-FAC, Shampoo, SONew, mini-block Fisher) |

**DSC Core is between mathematical research and a working technology.** The most important next step: train a
neural network with DSC directly and compare it with AdamW on speed, memory and quality.

## 7. Code

| Code | State |
|---|---|
| DSC Execution v1 (Python, 1.11 MB: sources, five matrix snapshots, experiment results) | the latest implemented version: automatic choice of the computation strategy, caching, incremental update of operators. Archive verified (all checksums correct) and kept in the research repository; results recomputed (section 3), not yet re-run |
| `dsc-core` 0.1 (Rust, pair graph for the optimizer) | compiles; all tests pass; equal to the Python reference; rebuilding the graph is 14-15x faster than in Python, which is about 2 % of a training step |
| DSC Curvature Optimizer | the next version, aimed at training. Mathematically grounded, not yet fully implemented |

The mathematics (theorems, lemmas, counterexamples) and the raw results are kept in a separate research repository.

Copyright (c) 2026 Sofia Budman. Licence: see [LICENSE.md](../LICENSE.md).
