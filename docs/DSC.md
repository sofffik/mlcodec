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

## 2. The five main findings

The most valuable part of the research is not a particular codec, and not even a new optimizer, but a principle:
**a mathematical memory for a neural network.**

**1. A neural network does not have to learn every regularity by itself.** If a mathematical algorithm can find the
structure in the data, the network only needs to be given what is still unknown. On data built with a known structure
this made a small Transformer up to **5.07x** faster (structural ML stage; author's experiments). On arbitrary data
the advantage was not confirmed. *Re-check:* her numbers for recovering the hidden structure (a permutation and XOR masks)
match her files, and her scripts were re-run; the 5.07x speed-up itself has not been re-measured.

**2. The parts of a network share information.** Activations and gradients tell a lot about the curvature of the
loss. It is like several researchers studying the same object: each can use part of what the others found instead
of starting alone. On a source built for the purpose (four 64 x 64 operators, each direction used by two of them),
partly shared maps needed 792 numbers where separate maps needed 1,560: a **49.23 %** saving, exact to 2e-14, while
a fully shared map of the same size had a 24.21 % error. *Re-check:* the arithmetic matches (792 / 1,560); on trained
language models the map built from gradients keeps 97.7-99.8 % of the curvature energy, a stronger form of the same
finding.

**3. Some computation can be removed with no loss of accuracy at all.** When a network repeats mathematically
identical operations, they can be merged, and the outputs and gradients stay exactly the same, using identities such
as (X + U V^T) W = X W + U (V^T W). Proved, and checked in experiments: single attention operations up to **5.02x**
faster on a CPU (author's experiments). *Re-check:* her numbers and the exactness were reproduced (errors ~1e-15);
this project's notes record the 5.02x as a count of multiplications (33-86 % fewer), so wall-clock time should be
confirmed. Shared computation between versions of real files: 2.5-3.9x. With full global attention a change spreads
over the whole sequence and much less can be merged.

**4. The mathematical information does not go stale at once.** It is not necessary to recompute everything after
every training step: in her experiments, refreshing the map every 10 or even 30 steps was enough, so expensive
information can be reused many times. *Re-check:* on trained models a map 200-400 steps old still keeps 97.9-99.5 %
of the energy, so the map can live much longer than 30 steps.

**5. DSC already helps to choose a better training direction.** AdamW is one of the main algorithms used to train
modern neural networks; **DSC Light** adds information about the model's mathematical structure to it. In the
author's latest experiments (section 5) it gave a lower validation loss than AdamW **within the same measured
training time**, in 5 of 6 paired comparisons.

## 3. Results so far

These are results of separate experiments, **not** a combined speed-up of one network.

| Result | Author's experiments | Re-check (this project) |
|---|---|---|
| Shared computation in a Transformer with local attention (versions of one input share work) | up to **3.84x** less computation on small models | on real versions of real files (the git history of this repository, attention window 64 tokens): 3.9x at layer 1, 3.2x at layer 4, 2.5x at layer 12. Counts repeated computation, not wall-clock time; needs a model with sliding-window attention |
| Fewer operations in attention and projections | up to **5.02x** (33-86 % fewer multiplications) | numbers and exactness match her files; this project's notes record it as a count of multiplications, so wall-clock time is still to be confirmed. (The same factor, 1,644 vs 8,256 measured elements, also appears for theorem 50 - a different result) |
| Shared storage of mathematical structures | up to **49.23 %** saving on constructed data | arithmetic checked: partly shared maps 792 numbers vs 1,560 for separate maps (four 64 x 64 operators, each direction used by two). Her shared-basis experiment for four operators (synthetic): sharing helps 3.4-3.9 points, the hybrid parts add at most 0.5; re-run from scratch, 68 of 69 log lines identical |
| One shared map of the four components | up to **1.95x** more energy kept at the same dimension budget (synthetic) | on trained language models (277 k and 5.2 M parameters, real text): **1.10x**; the loss against each component's own map is 4.4 / 1.6 points |
| Reusing old information: coefficients updated without rebuilding the map | shown by bounds (theorems 60-61) | a map 200-400 training steps old keeps 97.9-99.5 % of the energy; the bounds hold everywhere (28-1080x on the safe side) |
| Curvature from a few anchor neurons plus pairs | error 25-29 % | error 3.8-10.9 % (277 k model) and 1.9-5.1 % (5.2 M): better on real models, and better with size |
| Automatic choice of the algorithm | implemented and tested (35 of 40 correct choices) | on trained models the choice from control probes was the best one in 8 of 15 cases; a wrong choice cost at most 0.003 |
| Mathematical results | theorems up to **No. 78** | theorems 20-61 checked by hand: the algebra is correct; on trained models the constructions of theorems 44-61 hold. Theorems 62-78 not yet checked |

## 4. The latest stage: reuse instead of recomputing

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

## 5. Training against AdamW

The DSC Curvature Optimizer itself is not built yet. Measured so far, by the author (DSC Light) and by this project
(the two rows below it):

| Optimizer | Model | Result |
|---|---|---|
| **DSC Light 10** (author): AdamW plus the DSC correction computed directly, map statistics collected every 10th step | small models, structured data and program code, 120 steps, CPU | time for 120 steps 0.497 s vs AdamW 0.416 s (the earlier DSC 0.627 s). **Within the same measured time** as AdamW's 120 steps, validation loss 4.9791 vs 4.9992 (structured, -0.40 %) and 3.5734 vs 3.6076 (code, -0.95 %), lower in 5 of 6 paired comparisons. Preliminary: tested on the same initialisations as the main experiment; needs independent confirmation |
| Exact pair rule: Adam's direction corrected within pairs of strongly coupled neurons, coefficient c / (1 + sqrt(1 - c^2)) | 326,592 parameters, 240 steps, 40 seeds, 4 learning rates | loss **-0.92 % ± 0.20** against AdamW at its best learning rate; better in 27 of 40 seeds (sign test p = 0.019); better than AdamW at the same learning rate at all four rates. The author's original setting (strength 0.5): -0.28 %, not significant |
| Gate-up coupling from the Fisher information (her theorem 42) | 5.2 M parameters, 800 steps, 3-4 seeds | better than plain Adam in 7 of 8 runs at the stable learning rates (-1.0 to -1.1 %); the empirical coupling in 8 of 8 (-1.2 to -1.7 %). Too few seeds for a firm conclusion |
| Exact pair rule | 21 M parameters | running |

DSC Light is the first comparison at **equal training time**, not only equal steps. Memory against AdamW has not
been measured yet, and none of these runs is on a large model. In the same stage the author found that a
two-dimensional search with the true curvature lost to the simple DSC correction: it added a benefit over AdamW's
step-length choice in only 17 of 144 cases.

## 6. What it could give

If DSC Core becomes a complete system, a neural network could:

- spend less computation on training;
- use less RAM and GPU memory;
- reuse mathematical information between its components;
- choose the cheapest way to compute by itself;
- possibly train faster and better.

These are goals, not results.

## 7. How close it is

| Level | Status |
|---|---|
| Mathematical foundation | in place (theorems up to No. 78; 20-61 checked) |
| Experimental algorithms | in place |
| Tests on small neural networks | done |
| One working DSC Core system | in development |
| Better than AdamW | small gains: -0.92 % loss on a 0.33 M-parameter model (40 seeds, significant); DSC Light lower loss at equal time in 5 of 6 pairs (preliminary); 5-21 M under test; not shown at scale |
| Tests on large LLMs | not done |
| Confirmed scientific novelty | not yet. Nearest known work: structured second-order optimizers (K-FAC, Shampoo, SOAP, SONew, mini-block Fisher) and low-dimensional subspace search during training ("Why Line Search when you can Plane Search?", 2024; a hybrid of Adam and two-dimensional model-based subspace search, November 2026) |

**DSC Core is between mathematical research and a working technology.** The most important next step: train a
neural network with DSC directly and compare it with AdamW on speed, memory and quality.

## 8. Code

| Code | State |
|---|---|
| DSC Execution v1 (Python, 1.11 MB: sources, five matrix snapshots, experiment results) | the latest implemented version: automatic choice of the computation strategy, caching, incremental update of operators. Archive verified (all checksums correct) and kept in the research repository; results recomputed (section 4), not yet re-run |
| `dsc-core` 0.1 (Rust, pair graph for the optimizer) | compiles; all tests pass; equal to the Python reference; rebuilding the graph is 14-15x faster than in Python, which is about 2 % of a training step |
| DSC Curvature Optimizer | the next version, aimed at training. Mathematically grounded, not yet fully implemented |

The mathematics (theorems, lemmas, counterexamples) and the raw results are kept in a separate research repository.

Copyright (c) 2026 Sofia Budman. Licence: see [LICENSE.md](../LICENSE.md).
