# recsys: optimizer rules on sparse-gradient training, and an affine predictor for dense state

One job script, `rec_job.py`, for a free GitHub Linux runner (4 cores, 16 GB RAM, CPU-only torch, no accounts).
It has not been run on a runner yet. It was only smoke-tested on the laptop on tiny synthetic data.

```
python rec_job.py            # the real job (downloads data, installs missing packages with pip)
python rec_job.py --smoke    # laptop: synthetic clicks, no network, no pip, under 2 minutes
```

`mlcodec` must already be installed, or `MLCODEC_PKG` must name a folder that holds the package. The real job
installs the rest when missing: torch (CPU wheel), pyarrow, transformers, and zipnn (`--no-deps`, so pip cannot
replace the numpy that is already loaded). Every result is one line of at most 380 characters starting with `REC`
or `AFF`. The exit status is 1 when any part failed.

## Part 1, lines `REC`: measured through the shipped package

Question: do the "optimizer rules read off the data" (weight decay `w*(1-lr*wd)`, Adam `v*beta2^K` and the first
moment where the gradient was exactly zero) pay where most embedding rows get no gradient in a step?

- Model: one embedding table per categorical feature (16 dims, initialised uniform(+-1/sqrt(rows)) as in the DLRM
  reference code), 13 integer features as `log1p(max(x, 0))`, MLP 512 x 256 x 1, binary cross-entropy on clicks.
- Tables: a feature gets `min(distinct values, cap)` rows; `cap` is the largest value that keeps the total at
  `REC_MAXROWS` (4,000,000) rows or fewer. A value's row is `(index of first appearance * 2654435761 + 97 * feature)
  mod table size`: a scramble for small features, a hash with collisions for capped ones. The real table sizes are
  printed (`REC data table_rows=`).
- Four runs from the same initial weights (`init=` digest in the `REC train` lines) and the same batch order:
  `Adam`, `AdamW(weight_decay=0.01)`, `SparseAdam` on `sparse=True` embeddings + `Adam` on the MLP, `Adagrad`
  (lr 0.01; the others lr 0.001). Batch 4096, warm-up s = 200 steps, then full checkpoints
  (`{"model": state dict, "optimizer": state dict, "step": n}`, all float32) at s, s+1, s+10, s+100.
- Each later checkpoint, compact profile (`level=1`), against the one at step s:
  - `delta_norules`: `mlcodec.torch_save(path, ckpt, prev=ckpt_s, level=1, predict=False)`
  - `delta_rules`: the same with `predict=True` (the package default)
  - `alone`: no `prev`
  - `zipnn_delta`: ZipNN's delta of the same raw tensors, when zipnn installs (called as in `../fmd_job.py`, `zn`)
- Reported: bytes as % of raw float32 bytes for `emb_w`, `emb_m`, `emb_v` (Adagrad: its `sum`), `dense_w`,
  `dense_st` (MLP m + v, or sum), and `total` = file size / raw tensor bytes; save and load wall time; `exact=yes`
  when every tensor returned by `torch_load` has the bits of the original; `pred=` how many tensors of each group
  carry a rule in the file footer and which kinds.
- Explaining lines: `REC rows` = fraction of embedding rows whose id is in no batch of the gap, and in no batch since
  step 0; `REC same` = fraction of embedding weight / m / v values bit-identical to step s.
- `REC sum` = one line per optimizer and gap with the four totals and the cost of the rules in size and time.

The rules switch is the `predict` argument of `torch_save` (`mlcodec/torch_ckpt.py`; `predict=False` skips
`_decay_plan`, `_step_gap` and `_find_rule`). Nothing in the package was changed.

## Part 2, lines `AFF`: an emulation, not a file format

Question: does `new ~ a * old + b` with one `(a, b)` per tensor code dense optimizer state smaller than the plain
delta?

- Fit: least squares in float64 on a strided sample of at most 65,536 values.
- Prediction, as a decoder could compute it: `np.float32(a) * old + np.float32(b)`, two float32 operations.
- Size: `len(mlcodec.compress(new, ref=pred, level=1)) + 8` against `len(mlcodec.compress(new, ref=old, level=1))`.
- Check: the 8 bytes are unpacked again, the prediction recomputed, `mlcodec.decompress(..., ref=pred)` compared
  bit for bit (`decode_exact=yes`).
- Sources: the MLP tensors (w, m, v) of the Adam and AdamW runs of Part 1; and `EleutherAI/pythia-70m` at
  `step100000`, continued for 130 AdamW steps (lr 1e-4, betas 0.9 / 0.95, weight decay 0.01, batch 8 x 128 tokens
  of wikitext-2), captured at s = 30, s+1, s+10, s+100. Tensors under 256 values are left out.
- Per source, gap and kind: bits per value plain / affine on every tensor / best of the two per tensor, the number
  of tensors where affine is smaller, the median `a`. `AFF top` lines name the two tensors with the largest saving.
  For the language model every line is repeated without `embed_in` (`src=..._no_embed_in`), see the limits below.

What is emulated: the predictor exists only in this script. The numbers are sizes of streams the shipped coder
produces against a reference the script built. No file was written in such a format, and no save or load time of
such a format was measured.

## Data

| what | source | licence |
|---|---|---|
| clicks | Criteo 1TB Click Logs, Hugging Face Hub dataset `criteo/CriteoClickLogs`, commit `e11d69ae913b`, `data/day=2015-02-15`, parts 00079, 00104, 00115 (766,864 rows and about 48 MB each; size and SHA-256 are checked) | CC BY-NC-SA 4.0 (non-commercial) |
| model | `EleutherAI/pythia-70m`, revision `step100000`, `model.safetensors`, 281,715,176 bytes | Apache-2.0 |
| text | `Salesforce/wikitext`, `wikitext-2-raw-v1` train parquet, commit `b08601e04326`, 6.4 MB | CC BY-SA 3.0 / GFDL |

All by plain anonymous HTTPS. If a click file cannot be fetched or fails its check, the job prints `REC FAILED data`,
does not fall back to synthetic data, still tries Part 2 on the language model, and exits with status 1.
Nothing of these files was downloaded to the laptop. Only headers, the parquet footer and the 567-byte
`config.json` were read from it.

## Time budget and seeds

`BUDGET_MIN` (default 60): no new part starts after it, and the last line names what was skipped. Order: seed 0 of
Part 1 (adam, adamw, sparse_adam, adagrad), Part 2 on the MLP tensors, Part 2 on pythia, then seeds 1 and 2 of Part 1
only when one more seed fits in the budget. The last line says how many seeds were run. A seed changes the initial
weights and the batch order.

## Smoke test

`--smoke` runs the same code on 40,000 synthetic rows (8 Zipf features, tables up to 20,000 rows, batch 256, s = 30,
the same gaps 1 / 10 / 100). It also runs the real parquet readers on tiny files written on the spot. With
transformers installed it runs the language-model part on a tiny random GPT-NeoX whose weights file and tokenizer are
made on the spot, so loading and tokenising go through the same functions as the real job.

## What could not be done here

- No real run. Smoke sizes and times are from megabyte-sized synthetic checkpoints and say nothing about the result.
- The real download of the Criteo parts, pythia and wikitext was not exercised, only the downloader on a 567-byte
  file and its failure paths.
- ZipNN was not installed on the laptop. Its call was tested against a stand-in with the same signature only.
- The step time at 4,000,000 rows was not measured. From a 500,000-row probe on the laptop the estimate for the
  runner is 20 to 25 minutes for one seed of Part 1, so probably one seed, at most two.

## Limits to keep in mind when reading the result

- Tables are sized from the values present in 2.3 million rows, and training sees 1.2 million of them, so many rows
  are never touched. `rows_never_seen_since_step0` states how many. A production table has its own mix.
- Timing is one repetition per file by default (`REC_REPS`), on a shared runner.
- pythia: the optimizer state is fresh (30 warm-up steps), not the state of the original training run, which is
  not published. The betas 0.9 / 0.95 are the Pythia values as I remember them, not re-checked.
- pythia: with 1,024 tokens per batch most rows of `embed_in` get no gradient in a step. That is sparse-gradient
  state, not dense state, hence the second set of lines without it.
- The affine fit minimises squared error, not coded size. `best_per_tensor` shows what a per-tensor choice between
  affine and plain would give. A fit aimed at coded size was not tried.
