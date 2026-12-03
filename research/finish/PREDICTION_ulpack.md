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
