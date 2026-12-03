# ULPack on the same machine, through our reimplementation: prediction, written 2026-12-03 before the run

ULPack (arXiv 2610.14184) has no public code. `research/finish/ulpack/` holds a reimplementation from the paper's
text, written by a helper agent to my brief and read by me (`NOTES.md` lists what the paper fixes and what had to be
chosen: rANS precision, lane count, table layout, header bytes). It is called "our reimplementation of ULPack"
everywhere. Its speed may only be quoted if its sizes match the paper's Table 2 row by row.

Run: `fmd_job.py` with `WITH_ULP=1` (mode `ulp`), the same five jobs as the FM-Delta run: job 0 = Pythia-70m (cast
to float16, as the paper does), MultiBERTs (seed 0; the paper does not say), Amber shard 2, the three BLOOM 1k pairs;
jobs 1-4 = the sixteen BLOOM 5k / 10k pairs. In every pair our codec and the reimplementation code the same tensors
on the same machine, one thread, every output decoded and compared.

Local smoke check on a 4 MB stub pair (not a result): it round-trips, ratio within 0.001 of our compact profile on
that stub, 90-113 MB/s on the busy laptop.

## Prediction

- Size: within 0.005 of the paper's own figure on at least five of the six rows (0.3255 / 0.5267 / 0.5705 / 0.4167
  / 0.6012 / 0.7920); MultiBERTs may differ more if the paper used another seed (our ZipNN figure matched the paper's
  on that row, so the data is probably the same). Raw-tail share of its output near the paper's Table 3 (BLOOM 1k
  24.4 %, MultiBERTs 82.2 %).
- If the sizes match: one-thread speed 80-200 MB/s encode and decode on the runner (the paper: 43.2 / 38.9 on a
  Xeon 8358). Our compact profile 1.5-4x its decode speed, the fast profile 2-15x, with files 0.2-2.0 points
  smaller (compact) as against the published figures.
- If a row is off by more than 0.01: the reimplementation misses something the paper does on that data type (most
  likely in float32, where the shift per exponent context matters most); then its speed is not quoted for that row.

## Outcome (run 47111711520, five 4-core runners; `results/ulpack_reimpl_job0..4.txt`)

| row (pairs) | our reimplementation of ULPack | paper's ULPack | difference | raw tail of its output (paper, Table 3) | ours compact (same job) | reimplementation MB/s enc / dec | ours compact MB/s enc / dec |
|---|---|---|---|---|---|---|---|
| BLOOM 10k (8) | 0.5683 | 0.5705 | -0.0022 | | **0.5504** | 36-149 / 128-200 | 192-395 / 333-588 |
| BLOOM 5k (8) | 0.5245 | 0.5267 | -0.0022 | | **0.5126** | (same jobs) | |
| BLOOM 1k (3) | 0.3236 | 0.3255 | -0.0019 | 23.6-24.5 % (24.4 %) | **0.3221** | 91-93 / 129-130 | not timed |
| Amber (1) | 0.4147 | 0.4167 | -0.0020 | 36.1 % | **0.4095** | 96 / 130 | 239 / 376 |
| MultiBERTs (1) | 0.7904 | 0.7920 | -0.0016 | 82.4 % (82.2 %) | **0.7820** | 182 / 258 | 348 / 690 |
| Pythia-70m (1) | **0.5985** | 0.6012 | -0.0027 | 53.0 % | 0.5994 | 98 / 126 | 208 / 342 |

Against the prediction:
- Size within 0.005 of the paper's figure on at least five rows: held on all six; the reimplementation is 0.0016-0.0027
  SMALLER on every row, a constant offset (most likely what the paper counts beyond the coded tensors: names,
  headers, its own container; not checked). The raw-tail shares match Table 3 (BLOOM 1k 24.0 % against 24.4 %,
  MultiBERTs 82.4 % against 82.2 %). So its speed may be quoted.
- Speed 80-200 MB/s: held (36-182 encode, 126-258 decode; the 36-49 MB/s encodes are the two 80k-90k jobs, one runner).
  The paper's own 43.2 / 38.9 on a Xeon 8358 is slower than its reimplementation here.
- Against it on the same runner: our compact profile is smaller on five of six rows (by 0.15-1.79 points), and
  LARGER on Pythia-70m by 0.09 points (0.5994 against 0.5985). Against the paper's published figures we were
  smaller on all six; against a faithful reimplementation that claim holds on five. Our compact profile encodes
  1.9-4.6x and decodes 2.7-2.9x faster on the timed rows; the fast profile decodes 3.1-6.6x faster but is larger
  than the reimplementation on every row.
- Not done: the Pythia row, the one place it is smaller than ours: not studied (it is float16 cast from float32;
  our mode 13 and its two refinement bits model the same thing; the 0.09 points are its per-tensor tables
  against our per-block ones, or the trailing-zero shift; unmeasured).
