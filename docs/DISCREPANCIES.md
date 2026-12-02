# Discrepancies found while documenting

Everything found on 2026-12-02 where code and documents disagree, a document is out of date, a comment does not
match the code, two documents give different numbers for the same thing, or a claim has no evidence file in the
repository. Nothing was changed; this is a list for the owner to act on.

Each item gives both sides with `file:line`. "Checked here" means I ran a few lines of Python against the working
copy to confirm the behaviour (no benchmark, no test suite). Severity is my reading: **A** = can mislead a user or
a reviewer about correctness or a headline number; **B** = stale or inconsistent text; **C** = housekeeping.

## Part 0. The repository changed while this was written

Reading started with HEAD at `876f9ae`. At 16:53 commit `abd076b` ("Integer coder of our own: src_c/fdli.c +
mlcodec.ints, wired into checkpoints and the whole-number rules") landed; at 17:00 `src_c/fdli.c` was edited again
(23 403 bytes), at 17:03 the four libraries in `mlcodec/_lib/` were rebuilt, and at 17:04 commit `3f7391a`
("Integer coder: encode 2.4-6.5x faster, decode 1.1-1.6x faster, same format family (stream version 2)")
recorded that edit. A fourth commit, `89f4ff4` (17:11), added only `research/codec_free/` and is not covered.

All `file:line` references in `docs/` point at the working copy after those events: references into
`CHANGELOG.md`, `build_lib.py`, `mlcodec/torch_ckpt.py` and `mlcodec/rules.py` were re-pointed (commit `abd076b`
shifted them by 1 to 11 lines); every other cited file is unchanged. `STATUS.md` was rewritten by that commit in
line endings only (`git diff -w --ignore-cr-at-eol 876f9ae abd076b -- STATUS.md` is empty), so its line numbers
stand.

What commit `abd076b` resolves below: item 3.4 (the integer coder is now built, bound and tested) and part of
2.2. What it and `3f7391a` create:

### 0.1 (A) The changelog points to numbers that are not in STATUS.md

`CHANGELOG.md:10`: "measured numbers in `STATUS.md`". `STATUS.md` has no content change in that commit. It is still
dated 2026-12-01 (`STATUS.md:1`), still lists "A native integer coder" as open work item 1 (`STATUS.md:116-119`),
still gives the float-path numbers for integer tensors (`STATUS.md:59`) and "14 test files" (`STATUS.md:35`; there
are 19 now). `FINDINGS.md:73` likewise still lists the integer mode as MISSING. The measured numbers are in
`research/intcoder/test_fdli.log` and `era5_package.log`.

### 0.2 (B) Two sets of ERA5 figures for the integer coder

- Commit message of `abd076b`: "8.59 / 7.61 / 5.89 / 4.28 bits a value" through `mlcodec.rules`. These are
  `research/intcoder/era5_package.log` (8.592 / 7.614 / 5.891 / 4.283).
- `mlcodec/ints.py:15-16`: "8.54 / 7.60 / 5.89 / 4.24". The first, second and fourth are the direct `fdli` figures
  of `research/intcoder/test_fdli.log` (8.537 / 7.598 / 4.245); the third there is 5.920, and 5.89 is the
  package-path figure. The docstring mixes the two series.

### 0.3 (C) The lzma bar moved

`STATUS.md:59`, `FINDINGS.md:55` and `research/intcoder/PREDICTION_int1.md`: lzma 22.4 / 44.4 / 80.9 / 26.1 /
3.7 %. `mlcodec/ints.py:15` and the commit message: 22.4 / 44.4 / 81.3 / 26.2 / 3.7 %.
`research/intcoder/test_fdli.log` shows both: "recorded 80.9" / "26.1" next to 81.26 / 26.16 measured on the
laptop (regenerated data).

### 0.4 (A) Two stream versions within eleven minutes

The committed `src_c/fdli.c` (`git show abd076b:src_c/fdli.c`, 20 625 bytes) writes format version 1 with rANS
states in $[2^{16}, 2^{32})$. Commit `3f7391a` writes version 2 with states in $[2^{15}, 2^{31})$ and refuses any
other version (`src_c/fdli.c:47`, `480`). A checkpoint with `kind: "fdli"` entries or a rule stream with code
201 written by the first library cannot be read by the second, and the reverse. The commit message calls this the
"same format family"; the decoder treats the two as incompatible.
`CHANGELOG.md:8` ("files written before still load") is true only of files written before the integer coder.

### 0.5 (B) Docstrings the commit left behind

- `mlcodec/torch_ckpt.py:139-148` (`_as_code_view`): "an integer path of our own is the proper answer ...
  One-byte types stay raw". Integer tensors of every width now go to `fdli` first (`torch_ckpt.py:181-184`).
- `mlcodec/rules.py:242-246` (`_code`): "a native integer path is still the proper answer ... Bit packing is the
  cheap floor until then". The next lines of the same function call the integer coder (`rules.py:265-268`).
- `mlcodec/rules.py:290-292` (`_predict`): the 2-D median predictor "is not here ... belongs in the C library ...
  and is not claimed by this module". Through stream code 201 with a row length, `fdli`'s row predictors,
  including the median, now apply to the whole numbers.
- `src_c/fdl4.c` and `STATUS.md:11-12` do not mention `fdli.c`; `README.md` does not mention `mlcodec.ints`.

## Part 1. Numbers that disagree, or that the evidence does not support

### 1.1 (A) "fp32 single file 76.9 % vs ZipNN 79.2 %" is a delta result, not a single-file result

- `STATUS.md:47`: "fp32 single file | 76.9 % | ZipNN 79.2 % | ... | round 12". Same row in `FINDINGS.md:130` and
  `README.md:250` ("fp32 size").
- Raw file `research/ckpt-pub/results/r12_result-ubuntu-latest.txt:8-12`: under "7B model (OLMo-2), true 32-bit,
  512 MB", the line "**from previous** ZipNN 79.19 %" is followed by `fdl4_clang fast 76.90 %`; the next line is
  "single file ZipNN 83.16 %".
- `FINDINGS.md:132` has the same data correctly labelled ("True fp32 pretraining, OLMo-2 7B, 1000 steps: 76.7 % ...
  ZipNN 79.2 / single 83.2"), and `paper/mlcodec.tex:213` gives the single-file figures as 83.0 vs 83.2 %.

- The same raw file, lines 12-15: single file ZipNN 83.16 %, ours fast 83.15 %, compact 83.01 %.
- `README.md:251` "16-bit size | 60.3 % | 67.9 %" is the same kind of slip: `r12_result-ubuntu-latest.txt:26-29`
  has "from previous ZipNN 67.92 %" and ours compact 60.32 % for Pythia-70m (16-bit values in 32-bit).

So the single-file advantage on float32 in round 12 is 0.01-0.15 points, not 2.3 points; the 2.3 points are the
advantage on a delta against the previous checkpoint.

### 1.2 (A) Exact replay: three different sizes for one claim

| where | bytes per parameter per step | plain delta |
|---|---|---|
| `STATUS.md:52`, `FINDINGS.md:28,48,138` | 1.31 | 7.1 |
| `CHANGELOG.md:44-45` | 1.017 (gradient 1.017 + corrections 0.0001) | 7.10 |
| `research/ckpt-pub/fork/replay/full_replay_results.txt:11-13` (AdamW, matching recipe) | 1.11-1.13 | 6.37-6.38 |
| `research/ckpt-pub/fork/replay/full_optims_results.txt:7-9` (torch AdamW, `exp_avg`/`exp_avg_sq`) | 1.12-1.14 | 7.27-7.28 |
| `research/ckpt-pub/fork/replay/full_optims_results.txt:31-33` (rows with `col_var`/`row_var`, i.e. a factored optimizer) | 1.30-1.32 | 1.50-1.51 |

In the folder STATUS.md cites (`fork/replay`), 1.31 appears only on the factored-optimizer rows, where the delta
is 1.50, not 7.1. I found no results file containing 1.017. The "5.4x vs delta" in `STATUS.md:52` is 7.1 / 1.31.

### 1.3 (A) Replay damaged-file test

`FINDINGS.md:48`: "750/750 damaged files rejected". `CHANGELOG.md:52`: "600 damaged files (599 rejected, 1
harmless, 0 wrong)". Different counts and different outcomes.

### 1.4 (B) Fine-tune against its base: three figures against the same ZipNN baseline

- `STATUS.md:51`: 44.9-45.8 % vs ZipNN 54.4-54.9 %, source "round 12". The numbers are in
  `research/ckpt-pub/results/r9_result-ubuntu-latest.txt:21-23` (and `r8_...arm.txt`), not in round 12.
- `FINDINGS.md:134`: "median ~24 %, best 6.7 %" vs the same "ZipNN 54.4-54.9 %", source "rounds 36, 45".
- `paper/mlcodec.tex:18`: "6-47 % ... against 31-55 % for ZipNN on the same pairs" (20 fine-tunes).

These are different data sets; the ZipNN column in FINDINGS.md is carried over from the two-model result.

### 1.5 (B) Speed against ULPack

`STATUS.md:50`: "~6-10x ULPack's published speed". `paper/mlcodec.tex:42`: "9-16x faster per thread". Both note
that the machines differ.

### 1.6 (B) Versions on one card

- `mlcodec/versions.py:10-11`: "10 real community fine-tunes take 12.5-78.6 % of a full copy (median ~32 %)";
  upload 58.7 ms.
- `FINDINGS.md:50`: "light fine-tunes 12.6-26 %, Instruct 37-58 %"; `FINDINGS.md:142`: "12.6-58.4 %".
- `STATUS.md:53-54`: upload "59 ms"; "3.6-6.4x smaller; Instruct-type 1.7x; Qwen-7B 40.9 %".

Raw: `research/ckpt-pub/colab/kernel_results.txt:5-9` (7.9 / 8.7 / 9.6 ms; 58.6-58.7 ms).

### 1.7 (B) GGUF per-file range

`STATUS.md:68`: "quants 0.98-8.2 % of their size". `FINDINGS.md:29`: "0.00-8.2 %". Raw
`research/gguf/run2_results.txt:5-13` (Qwen repo: 0.98-8.20 %) and `:56` (bartowski: 0.00 % for a fully linked
file). Both are right for their repository; the texts do not say which.

### 1.8 (C) Server-monitoring gain

`FINDINGS.md:24` and `paper/mlcodec.tex:107`: "-28 %". `FINDINGS.md:157`: "5.67 bits/value vs pcodec 7.84
(-27.6 %)". From the rounded figures, $1 - 5.67/7.84 = 27.7\,\%$. The evidence is outside this repository
(`FINDINGS.md:24`: "outside").

### 1.9 (B) Claims with no results file in the repository

| claim | where | what exists |
|---|---|---|
| `mlcodec.rules` on real ERA5: 25.66 to 11.43, 18.14 to 10.57, 16.73 to 9.88, 14.41 to 6.42 bits a value | `FINDINGS.md:76`; `STATUS.md:22` "measured on real ERA5" | the script `benchmarks/rules_real.py`; no output file found (searched `research/`, `benchmarks/`, `tests/`) |
| tied tensors: 2.78 MB vs 5.56 MB | `STATUS.md:58`, `FINDINGS.md:54` | commit 747e264 only |
| integer tensors: 32.4 / 64.0 / 82.9 / 50.5 / 15.8 % | `STATUS.md:59`, `FINDINGS.md:55`, `mlcodec/torch_ckpt.py:144-147` | commit 2d07ab1 and the docstring only |
| `sao`, ERA5 (study), SDSS, monitoring, and all of "Other data types" | `FINDINGS.md:22-25,149-177`, `mlcodec/rules.py:8-14` | declared "outside the package"; not in this repository |
| replay 1.017 B/param | `CHANGELOG.md:44` | none (see 1.2) |
| checksum speed "about 18 GB/s on one laptop core" | `CHANGELOG.md:350-351` | none found |

### 1.10 (C) Integer-coder design notes disagree with their own log

`C:\tmp\ckpt-pub\intcoder\PREDICTION_int1.md` states the bars as lzma 22.4 / 44.4 / 80.9 / 26.1 / 3.7 % and ERA5
study 8.85 / 8.01 / 6.24 / 4.98 bits. `cost_model.log` (the run it preceded) has lzma 22.57 / 44.79 / 81.33 /
26.72 / 3.70 and pcodec-wrap 8.815 / 7.985 / 6.231 / 5.073. The first set is the one in `STATUS.md:59`; the second
is a regenerated data set. Since commit `abd076b` the same files are in `research/intcoder/`.

## Part 2. Code against documents

### 2.1 (A) Version numbers do not line up

- `mlcodec/__init__.py:25`, `pyproject.toml:7`, `README.md:5`, `SPEC.md:1`: 0.2.11.
- `SPEC.md:42,178`: `ref_cast` and block modes 11-13 "from 0.2.12"; `mlcodec/torch_ckpt.py:432`: "a library built
  before 0.2.12"; the folder `benchmarks/results/server-0.2.12/` exists.
- `CHANGELOG.md` has no 0.2.12 entry: its newest numbered entry is 0.2.11 (`CHANGELOG.md:68`), above it three "Unreleased" entries (`:5`, `:12`, `:18`).

A reader cannot tell which version string a file with mode 13 blocks was written by; `SPEC.md:178` says "a 0.2.11
reader reports such a block as damaged", while the code that writes them calls itself 0.2.11.

### 2.2 (A) The changelog does not record what the code now does

No entry in `CHANGELOG.md` for: block modes 11, 12, 13 (`src_c/fdl4.c:647-808`, `src_c/fdl4_tpl.h:575-700`);
`ref_cast` (`mlcodec/__init__.py:98-120`); the profile `auto` and `fdl4_encode3` (`src_c/fdl4.c:1009-1024`);
`mlcodec.rules`; `mlcodec.gguf_repo`, `_ggufq`, `gguf_parse` and `src_c/ggufq.c`; `ref_coded`
(`mlcodec/torch_ckpt.py:970-1093`); tensors stored as a name (`kind: "same"`, `torch_ckpt.py:173-176`); integer
tensors through the coder (`torch_ckpt.py:139-192`). The git log has them; the changelog stops earlier.
(Commit `abd076b` added an entry for the integer coder, `CHANGELOG.md:5-10`; the others are still missing.)

### 2.3 (A) SPEC.md does not specify five formats the code writes

Not in `SPEC.md`: `MLRSTEP1` (`mlcodec/replay.py:34`), `MLCVERS1` (`mlcodec/versions.py:26`), `FDLRULE1`
(`mlcodec/rules.py:35`), `FDLGGUF1` manifest version 5 (`mlcodec/gguf_repo.py:22,408`), `FDLI` version 2
(`src_c/fdli.c:44`, `457-460`) with its wrapper `FDLJ` (`mlcodec/ints.py:26,90`). In `FDLT2CKP`, the entry kind `same` with `src`, and the fields `code_dtype` / `code_shape`
(`mlcodec/torch_ckpt.py:175-176,191`) are absent from `SPEC.md:72-73`. `STATUS.md:133` says "format: `SPEC.md`".
The entry kind `fdli` (`mlcodec/torch_ckpt.py:181-184`) and rule stream version 2 with stream code 201
(`mlcodec/rules.py:36,265-268`) are unspecified too.

### 2.4 (A) "Integer tensors are stored raw" is no longer true for checkpoints

`SPEC.md:9`: "Integer, boolean and other unsupported-dtype tensors are stored raw and restored exactly."
`mlcodec/torch_ckpt.py:180-192`: integer and boolean tensors of 2, 4 or 8 bytes per value are coded through
`fdl4` as 16- or 32-bit words (`kind: "fdl4"` with `code_dtype`). The statement still holds for `FDLS0001`
(`mlcodec/__init__.py:515-516`) and `FDLT0001` (`mlcodec/st.py:52-54`).
Since commit `abd076b` integer and boolean tensors of every width go to the integer coder first
(`kind: "fdli"`, `mlcodec/torch_ckpt.py:181-184`); the word view is the fallback when the `fdli` library is
missing.

### 2.5 (A) "Damaged data ... never returned as values" has holes

`SPEC.md:11-14` and `paper/mlcodec.tex:73` state it without qualification. Checked here:

1. The JSON metadata blob of `FDLT2CKP` has no checksum (`mlcodec/torch_ckpt.py:551-562`, `825-827`). Flipping one
   byte of `"step":1000` loaded as `1001` with no error.
2. The JSON footers have no checksum (`mlcodec/__init__.py:517`, `torch_ckpt.py:608-610`, `mlcodec/st.py:56`).
   Flipping one letter of a tensor name in an `FDLS0001` footer returned the tensor under the key `ueight`.
3. Readers accept `fdl4` format version 0, which has no checksum (`SPEC.md:202`, `src_c/fdl4.c:1034,1038`,
   `mlcodec/__init__.py:44,60`). The version is one header byte: after setting byte 6 from 1 to 0 on a one-block
   stream, 392 of 400 single-bit payload flips decoded to wrong values without an error. With the byte intact,
   0 of 400 did.

The guarantee holds for tensor values in version-1 streams against a single error; it does not hold for
metadata, names, or two errors of which one hits the version byte.

### 2.6 (B) FDL4STRM does not carry the fdl4 block checksum

`SPEC.md:11` "Every fdl4 block carries a 64-bit checksum". In the streaming container the writer keeps only the
block payload and drops the index entry with its checksum (`mlcodec/__init__.py:327-336`), and the reader rebuilds
a **version-0** one-block header (`mlcodec/__init__.py:45`, `437-445`), so no checksum is verified by C. Integrity
there is the two BLAKE2b digests (`SPEC.md:135-136`), which is adequate, but `SPEC.md:138-140` ("Readers
reconstruct a one-block fdl4 header") does not say it is a version-0 header, and `README.md:230-233` says the
per-block checksum "catches damaged payloads in all three formats" without mentioning the fourth.

### 2.7 (A) Level 2 is not "the same as 0"

- `src_c/fdl4.c:1009`: "2 = same as 0 (kept for callers)". `CHANGELOG.md:292`: "Level 2 ('turbo') is now the same
  as level 0 for 16-bit values".
- `src_c/fdl4.c:815,825` test `S->level == 0` before trying modes 11 and 12, so with a reference level 2 skips
  them.
- Checked here: 200 000 float32 values, 1 % changed against the reference: level 0 wrote a mode-11 block, 7731
  bytes; level 2 wrote a mode-0 block, 6864 bytes; both decode exactly. Without a reference the two levels gave
  identical bytes.
- Documents still describe a separate profile: `STATUS.md:16` "`2` turbo (16-bit)"; `README.md:219-223` "turbo:
  16-bit data: low byte raw, high part coded"; `src_c/fdl4.c:1111` usage text "2=turbo";
  `mlcodec/__init__.py:139` accepts 2.

(The example also shows the fast profile's mode 11 being 13 % larger than plain mode 0 on that input, which is the
effect `FINDINGS.md:61` records.)

### 2.8 (B) A comment describes a different algorithm from the code under it

`src_c/fdl4.c:159-161`: "lengths: start from the smallest length with count * 2^len >= total (never
over-subscribed), clamp to maxlen, repair if the clamp over-subscribed, then hand the unused code space to the most
frequent symbols." The function that follows (`src_c/fdl4.c:168-190`) is package-merge, as its own comment at
`:168-169` says. The older heuristic is not in the file.

### 2.9 (B) The paper's description of the base coder

- `paper/mlcodec.tex:33`: "Our base coder follows the construction of ULPack: ordered-integer residuals ..., a
  symbol of bit length plus the two bits below the leading one". The code's base coder (mode 0) codes the bit
  length only (`src_c/fdl4_tpl.h:719-720`); the two extra bits exist only in mode 13. `paper/mlcodec.tex:78`
  describes mode 0 correctly, and `FINDINGS.md:43` says mode 0 "= ULPack's base coder", which contradicts
  `paper/mlcodec.tex:49` (ULPack's symbol has two further bits).
- `paper/mlcodec.tex:77`: "$d = o(t) - o(r)$ (modulo $2^W$)". Modes 0, 2 and 8 take the difference in wider
  integers and code a zigzag of up to $W+1$ bits (`src_c/fdl4_tpl.h:718-719`, alphabet `NSDW`,
  `src_c/fdl4.c:207,210`). Only mode 12 works modulo $2^W$ (`src_c/fdl4.c:744`).

### 2.10 (B) "One IEEE operation with one rounding"

`SPEC.md:84` and `paper/mlcodec.tex:99`: every prediction operation is "one IEEE operation with one rounding".
`src_c/fdl4.c:1063`: `pow` is a double multiplication followed by a conversion to float (two roundings).
`src_c/fdl4.c:1068`: `fma` is an exact product, a double subtraction and a conversion. Both are deterministic,
which is what matters; the wording is loose.

### 2.11 (A) README example that cannot run

`README.md:100`: `mlcodec.stream_decompress("weight.fdl4strm", "weight_out.bin")`. The signature is
`stream_decompress(src, dst, dtype, shape, ref=None)` (`mlcodec/__init__.py:379`); the call raises `TypeError`.
The same on `README.md:106`.

### 2.12 (B) "The fdl4 bitstream did not change in 0.2.x"

`README.md:240`. Against it: format version 1 in 0.2.7 (`CHANGELOG.md:349`), new 16-bit layouts in 0.2.8 and 0.2.9
(`CHANGELOG.md:221-222,281-293`), modes 9 and 10 in 0.2.10 (`CHANGELOG.md:155`), kind 4 in 0.2.11, modes 11-13
(`SPEC.md:178`).

### 2.13 (A) A licence is named in source files while the documents say none is chosen

`README.md:5,286`, `STATUS.md:125`, `FINDINGS.md:237`: licence undecided. `src_c/replay.c:18`,
`mlcodec/replay.py:29`, `mlcodec/versions.py:21`, `setup.py:3` each name a licence and refer to a `LICENSE.md`.
There is no `LICENSE.md` (or any licence file) in the repository. Other source files carry a copyright line only.
This documentation states no licence; see the repository's licence file once there is one.

### 2.14 (B) The GGUF module's docstring describes an earlier design

`mlcodec/gguf_repo.py:1-17`: "(v0)", "keeps the finest file as the reference", "the block law bytes ... as they
are", prediction "from the file's OWN dequantisation of each block (dequantise it once with every code 0 and once
with every code 1)", "Needs: numpy, gguf (reader + dequantisation), zstandard".
The code: one seat per tensor (`gguf_repo.py:373-380`), manifest version 5 (`:408`), the law predicted and
differenced (`:199-213`, `:511-528`), prediction in C (`mlcodec/_ggufq.py`), reader `mlcodec/gguf_parse.py`. The
Python functions `predict`, `_predict_iq3s`, `_dequant`, `_grid3` (`gguf_repo.py:54-60`, `216-267`) that use the
`gguf` package are not called by `pack` or `unpack`. `STATUS.md:35` says the module "dequantises through" `gguf`;
`tests/test_gguf_repo.py:9-12` skips without it because the tests build their fixtures with it.
`FINDINGS.md:52` also describes the old design ("reference = finest file, residuals from each file's own law").

### 2.15 (B) STATUS.md and FINDINGS.md lag the code on GGUF and on the coded reference

- `STATUS.md:23`: "11-repo run in flight". `research/gguf/run3_11repos_results.txt` (last lines): "ALL 11 repos
  108.9 GB: ours 51.67 % | Xet 81.02 % | zstd long 82.55 %".
- `STATUS.md:120-121` lists "a reference per TENSOR NAME instead of per file" as open work; it is what
  `mlcodec/gguf_repo.py:373-380` does.
- `STATUS.md:70` attributes the bartowski total to rejected types 31-33 and "IQ3_S (no predictor)"; both are
  handled now (`gguf_repo.py:48-50`, `src_c/ggufq.c:275-287`). The row is a dated measurement, not a description
  of the code.
- `STATUS.md:11-12` lists the C sources without `ggufq.c`.
- `FINDINGS.md:72` lists "the reference held ENCODED in memory" as MISSING / computed; it exists
  (`mlcodec/torch_ckpt.py:970-1093,1204-1205`; `STATUS.md:21`).
- `FINDINGS.md:80` lists "GGUF block law via llama.cpp's own `make_qkx2_quants` on the reference" as "not built",
  six lines after `FINDINGS.md:74` says "BUILT and measured" (`src_c/ggufq.c:469-518`).

### 2.16 (B) Test count

`STATUS.md:35`: "all 14 test files in `tests/`: 14 / 14 pass". There were 18 files matching `tests/test_*.py` at `876f9ae`; there are 19 after `abd076b`.

### 2.17 (B) PERFORMANCE.md describes code that no longer exists

- `PERFORMANCE.md:90-93`: "the multithreaded encoder assigns block payloads in completion order, so 4-thread
  `code_hash` can vary". Fixed in 0.2.7 (`CHANGELOG.md:338-339`); `src_c/fdl4.c:975-981` places blocks in block
  order; `SPEC.md:23-24` says the bytes do not depend on the thread count.
- `PERFORMANCE.md:39,55,61,95`: `read_codes`, `READ8`, `SHORT8`, and "the existing `PROF_T0`/`PROF_ADD` hooks".
  No `read_codes`, `READ8` or `SHORT8` in `src_c/`; `PROF_T0` / `PROF_ADD` are empty macros
  (`src_c/fdl4.c:84-85`) used nowhere. The file's own header note (`PERFORMANCE.md:3-6`) withdraws part of this.
- `PERFORMANCE.md:32`: "BLAKE2b checks run only for delta tensors": coded payloads carry no BLAKE2b since 0.2.7.
- `mlcodec/hooks.py:314`: "delta coding and payload digests work as usual" (same staleness).

### 2.18 (B) Replay gradient "as bfloat16"

`mlcodec/replay.py:136-139` stores the gradient as bfloat16 only when every float32 gradient value has a zero low
half, else as float32; `CHANGELOG.md:40-41` says so. Summaries that say "gradient in bf16 plus correction" hold
only under bfloat16 autocast.

### 2.19 (C) Build and packaging text

- `setup.py:1` and `README.md:10`: "compile / builds the bundled fdl4 library". `build_lib.py:66-69` builds four libraries (three before `abd076b`).
- `pyproject.toml:11`: `dependencies = ["numpy"]`. `mlcodec.gguf_repo` needs `zstandard` (only in the `bench`
  extra, `pyproject.toml:18`); `mlcodec.versions` imports `torch` at module import (`versions.py:24`) and
  optionally `triton`; `gguf` is not declared anywhere (as `STATUS.md:35` notes).
- `src_c/fdl4.c:5-7`: the header comment lists `fdl4_encode` and `fdl4_decode` only; the exported functions also
  include `fdl4_encode2`, `fdl4_encode3`, `fdl4_decode2`, `fdl4_hash64`, `fdl4_predict`, `fdl4_cpu_level`,
  `fdl4_trim`.

### 2.20 (C) Branch names

`STATUS.md:129`: "branch `mlcodec`"; `STATUS.md:61`: "branch `mlcodec-gguf`". The working copy is on branch
`gguf`.

## Part 3. Defects and risks seen in the code (not document mismatches)

### 3.1 (B) `mlcodec.rules` on edge shapes. Checked here.

- An empty array: `rules.encode(np.zeros((0,), np.float32))` raises `TypeError: mlcodec.rules handles float32 and
  float64; got float32`. Cause: the bit-packed candidate of an empty stream is `b""`, it wins as the shortest, and
  `mlcodec/rules.py:313-314` reads an empty blob as "unsupported dtype".
- A 0-d array comes back with shape `(1,)` (same bytes): `np.ascontiguousarray` at `mlcodec/rules.py:307`
  promotes it, the trap `mlcodec/__init__.py:73-76` documents for the rest of the package.
- `mlcodec/rules.py:346`: `size = int(np.prod(shape)) if shape else 0` would give 0 values for a 0-d shape; it is
  unreachable today because of the promotion above.
- `mlcodec/rules.py:141`: `+ (0 if levels else 0)` adds nothing in either case.
- The bit-packed streams (`rules.py:172-238`) carry no checksum; a damaged packed stream decodes to wrong values
  silently.

### 3.2 (B) `auto` and floating-point contraction. Not verified.

`src_c/fdl4.c:856-858` says the bytes written "do not depend on the machine that writes them". The comparison at
`src_c/fdl4.c:881` (`(double)lf * C->kb + dec_ns(...)`) and `dec_ns` itself (`:870`) are double arithmetic, and
`fdl4` is built with `-O3` only (`build_lib.py:66`), without `-ffp-contract=off`. A compiler that fuses the
multiply-add (the default of GCC, and of clang within an expression, on targets with FMA such as ARM64) can change
the last bit of $T_f$ or $T_c$ and so, in a near-tie, which profile a block gets. `fdl4.c:13` ("Whole-number
arithmetic only: same bytes everywhere") is true of levels 0 and 1; for `auto` it rests on this comparison. I have
no evidence that it has happened; `tests/test_auto_profile.py` exists and I did not run it.

### 3.3 (C) Untracked temporary files inside the tree

`mlcodec/sedyQlS46` (byte-identical to `mlcodec/versions.py`), `tests/sedYkQ3jt` (identical to
`tests/test_versions.py`), `benchmarks/sed1w9wXp` (identical to `benchmarks/gpu_versions_kernel.py`): leftovers of
an interrupted in-place `sed`. `git status` shows them as untracked.

### 3.4 (resolved by commit `abd076b`) `fdli.c` was not connected to anything

When reading started, `src_c/fdli.c` was untracked, not built, without a Python binding or a test. Commit
`abd076b` added the build entry (`build_lib.py:67`), `mlcodec/ints.py`, `tests/test_ints.py` and the calls from
`torch_ckpt.py` and `rules.py`. What remains is in Part 0 (0.1, 0.4, 0.5). The C design still differs from the
note written before it (`research/intcoder/PREDICTION_int1.md` lists three predictors; the C has seven, added
after `postmortem1.log`).

### 3.5 (C) Thread-safety notes

`fdli.c:79-88` (`tabs_init`) and `ggufq.c:238-253` (`lut3`) fill a static table on first use without a lock.
`ggufq` provides `gq_init` and the Python wrapper calls it once at load (`mlcodec/_ggufq.py:32`); `fdli` has no
such call. Both races write identical values, so the practical risk is small.

### 3.6 (C) `fdl4_bound` is far above the size bound

`src_c/fdl4.c:1005-1008` returns about $6n$ bytes for 32-bit data plus 280 KB per block: working room for nested
wrappers, not a bound on the output, which is at most raw size plus one byte per block plus header and index
(`src_c/fdl4.c:849-855`). Callers that size long-lived buffers from it over-allocate (`mlcodec/__init__.py:124-128`
keeps such a buffer per thread until `trim()`).
