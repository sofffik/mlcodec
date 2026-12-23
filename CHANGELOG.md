# Changelog

All notable changes to `mlcodec` are recorded here. The folder `research/` and the notes named in older entries are on the `dev` branch.

## 0.2.14 - 2026-12-24

- **Fixed: the Windows package of 0.2.13 crashed on processors without AVX-512** (`Windows Error 0xc000001d`). It had been built for the
  processor of the build machine. The build now uses plain x86-64, and each release is checked for such instructions. The other packages of
  0.2.13 are not affected. The file format is unchanged.

## 0.2.13 - 2026-12-23

- **Documentation of the GGUF module** in `docs/gguf/`: getting started, how-to guides, how it works, commands with exit codes, Python,
  limits, questions and problems; diagrams in `docs/images/`; runnable examples in `examples/gguf/`; `tests/test_docs.py` checks links,
  option lists and examples. New: `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, `AGENTS.md`, `llms.txt`, type stubs, issue forms.
- **Fixed: `gguf-pack` and `gguf-unpack` could delete files.** A pack that failed removed an older container of the same name, a pack over
  one of its own inputs destroyed it, and unpacking one file could delete others in the same folder. Files are now built aside and take
  their names only when finished and checked. A different file of the same name is replaced only with `--overwrite` (`tests/test_gguf_no_loss.py`). 0.2.12.post1 on PyPI still has this fault.
- The `gguf-*` commands report a missing file, a missing package or a damaged container in one line. `gguf-verify` then ends with 3, so that
  1 and 2 always are answers about the file. A name the container or the mirror does not hold is an error. `gguf-rank` refuses `.safetensors`.
- The libraries name `libm` themselves, so that C and Go programs link them without `-lm`.
- Licence texts: companies may evaluate mlcodec free for 60 days (`COMMERCIAL.md`). The PolyForm text is unchanged.
- `gguf-pack --imatrix`: quants made with matrix values (sum + 1) / (count + 1) (unsloth/Qwen3.5-0.8B-GGUF) are recognised
  on a sample and packed with that reading; the format is unchanged, older readers restore such a container.
- Rebuilding and packing IQ quants on the CPU is faster, same bytes: one thread on an EPYC 9V74 2-2.5x for IQ1-IQ3
  (1.5-2.3x with hints), 7x for IQ4; Q2_K / Q3_K with a matrix 4-5x. 64-bit ARM (Linux, Apple) runs the vector code too, K types
  included: 2-4.6x there for K types, 4.3x for IQ4, 1.1-2.1x for IQ1-IQ3 (`src_c/x8_neon.h`, `tests/test_ggufq_lanes.py`).
- `mlcodec gguf-verify`: is a downloaded quant really made from the published weights? Every tensor is re-derived and compared
  byte for byte, without the uploader's help (docs/GGUF_VERIFY.md, `tests/test_gguf_verify.py`). 24 of 24 files of four
  uploaders (2023-2026), up to 7B parameters, come out exact.
- `mlcodec gguf-recipe` / `gguf-pull` (extra `hub`): a small folder instead of quants; the weights are named by Hub repository,
  commit and SHA-256 and fetched when the files are rebuilt. unsloth's Qwen3.5-0.8B IQ4_XS: 3.8 MB for a 493 MB file.
- The build of the quantiser is chosen by all tensors of a file together, not tensor by tensor.
- K types quantised from an F16 file of the model are recognised (`h16`; container version 8, format 2). bartowski's
  Llama-3.2-1B: the last unexplained Q4_K / Q5_K blocks of the sample (49 of 6,000) are gone.
- That reading is found wherever in a tensor the evidence is: a block that comes out wrong is tried with the other reading, then the whole
  tensor decides. SmolLM2-1.7B Q5_K_M had one such block of 65,536 in nine tensors.
- Orders of heads measured on quantised data are snapped to the converter's own order.
- IQ4_XS / IQ4_NL: the rounding of a sub-block scale is fused in the builds seen (site 61 of the masks); 1-3 blocks in 65,536 were missed.
- A law search asked for a type without one refuses instead of writing into an empty array.
- `gguf-pack`, `gguf-mirror` and `gguf-recipe` write only the frozen format (container version 7); `--format2` / `pack(format2=True)` allows
  the unfrozen version 8, slightly smaller on some files.
- `gguf-mirror` uses the importance matrix that lies next to a model's quants; before, only `gguf-pack --imatrix` did.
  unsloth/Qwen3.5-0.8B: UD-IQ2_XXS costs 0.20 % of its size instead of 5.66 % (packing 113 s instead of 57 s).
- The Linux x86_64, Linux aarch64, macOS arm64 and macOS x86_64 wheels were installed and tested on real machines of each
  kind (13 test files, 2026-12-22); all four wrote the same container, bit for bit, from a real quant and restored it.
- Version 0.2.13: PyPI already has 0.2.12, so this branch's version moves past it (it read 0.2.11). README install line:
  `mlcodec` is on PyPI; GGUF repo mode needs the `gguf` extra (`zstandard`), `--gpu` the `gpu` extra (CuPy).
- `FDLGGUF1` version 8 documented in SPEC.md as format 2, not frozen: `pack` writes it only for stored column orders
  or an outside header and 7 otherwise; format-1 readers refuse it by its version number.
- The GPU restore's CUDA source ships in the wheel: `build_lib.py` writes `mlcodec/_lib/ggufq_gpu.cu` from
  `src_c/ggufq.c` (`mlcodec/_gpu_source.py`, standard library only); an installed package has no C source, and `--gpu`
  used to fall back to the CPU there without a word. Checked by installing the built wheel into an empty folder.
- `zstandard` missing: the `gguf-*` commands now say how to install it (`pip install "mlcodec[gguf]"`) instead of a bare
  `ModuleNotFoundError`.

- **GGUF restore on an NVIDIA GPU** (`gguf-unpack --gpu`, `unpack(gpu=True)`, `mlcodec/_ggufq_gpu.py`,
  `tests/test_ggufq_gpu.py`): the law searches (plain, fused builds, importance matrix; Q2_K-Q6_K) and the code decode
  (Q4_0-Q8_0, Q2_K-Q6_K) run through CuPy. The CUDA source is the C library's own functions, cut verbatim from
  `src_c/ggufq.c` and compiled with `--fmad=false`: the same bytes (0 differences in the test; a build with fused
  multiply-add fails it). Without CuPy or a device the CPU does it, as before.
  Measured (Colab, Tesla T4 + 8 vCPUs, Qwen2.5-1.5B / Llama-3.2-1B / TinyLlama, three quants each, every file exact):
  restore 101-114 -> 160-211 MB/s without the original weights, 88-96 -> 171-182 MB/s with them (1.6-2.0x). Only
  the K types are decoded on the GPU; the 32-weight types stay on the CPU, where they are faster.
- `--gpu`: the reference of a K-type segment is made on the GPU from the file's own bytes (f32, f16 / bf16 bits,
  K-quant blocks dequantised there); pinned copies on a CUDA stream per thread. T4: 157-215 -> 217-276 MB/s without
  weights, 175-185 -> 204-218 MB/s with them; against the CPU now 2.1-2.4x. Same bytes (test: GPU reference ==
  `_ref_values` for every source type).
- `--gpu`: a chunk of a K-type segment is rebuilt in one kernel (law search, law difference, scale re-derivation,
  law bytes, codes; `k_full`); pass 2 runs in file order so each file's SHA-256 follows the writes. T4: 255-268 ->
  308-315 MB/s without weights, 206-237 -> 249-305 MB/s with them (2.6-3.3x the CPU). Same bytes (test: `Gpu.restore`
  == the CPU path for every law kind, 64 cases; two mutations of the kernel caught). The remaining limit on that
  machine is SHA-256 itself (one stream a file, ~300 MB/s).
- `--gpu`: the codebook types IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS are
  re-quantised on the GPU. Llama-3.2-1B-Instruct-i1, 11 files, T4: 7 -> 28 MB/s, with `--hints` 13 -> 106 MB/s, all
  exact. The CUDA code is now compiled through NVRTC: CuPy's `RawModule` forced `-ftz=true`, which flushed subnormal
  floats (IQ3_S blocks near 1e-22 came out wrong; the K types were not affected in a sweep of 1e-18..1e-25).
- restore: the importance weights of a chunk are tiled, not gathered (22-38 % of an IQ restore before).
- GGUF restore: sha256 while writing, AVX2 code predictor, no barrier between phases (same bytes, +9-16 % with weights).
- **GGUF rebuild hint of IQ3_S: 8 a block, not 16** (`mlcodec/_ggufq.py` `HINT`, `mlcodec/gguf_repo.py` reader,
  `tests/test_ggufq_hint.py`). `gq_cbx_requant_h` strides the hint by 256 / 32 = 8 sub-blocks a block for IQ3_S while
  Python sized and sliced it as 16, so a call starting at block a read its hints from 16a instead of 8a: a hinted
  rebuild split into other calls (chunks, threads) than the pack used gave other bytes (56 of 64 blocks in calls of 8)
  and the sha256 check failed. Now 8; the other four types were right. Containers packed before with `hints=True`
  hold IQ3_S hints of 16 a block laid out by that pack's own thread split, which the reader cannot know: it drops
  them and runs the full search (same bytes, slower). A reader before this change refuses a new IQ3_S hint (wrong
  length). Hints of the other types are unchanged both ways.
- **GGUF repo mode documentation**: `docs/GGUF_REPO.md` (plain language: what it gives, the measured sizes and
  restore speed of the three-model run of 2026-12-19, who it helps, when it is not worth it, install, commands and a
  Python example, each run on a small test model) and `docs/GGUF_REPO_TECHNICAL.md` (container, law prediction by
  re-running ggml's search, fused-multiply-add masks, residuals, the restore passes, why `--gpu` gives the same
  bytes, limits, credit and prior art). README quick-start section; `docs/README.md` map; `docs/PRIOR_ART.md` GGUF row
  (developed independently; prior art ggufpacker and arXiv 2610.19498); `docs/API.md` `unpack` signature
  (`check_external`, `gpu`) and container versions 5-8.
- `pyproject.toml`: optional extras `gguf` (`zstandard`, which repo mode needs) and `gpu` (`zstandard`,
  `cupy-cuda12x[ctk]`).

## Format version 1 frozen - 2026-12-03 (tag `format-v1`)

- Decided by the author on 2026-12-03 together with the merges of the branches `finish`, `rules-c` and `ints-speed`
  into `dev`. Format version 1 = fdl4 stream version 1 with block forms 0-3, 6-14 (14: kinds 0 and 1) and narrowed
  blocks, `FDL4STRM` 1, `FDLS0001`, `FDLT0001`, `FDLT2CKP` 2, `MLRSTEP1` 1, `MLCVERS1` 1, `FDLRULE1` 4 with
  `FDLRSET1` / `FDLRTAB1` / `FDLRREC1` / `FDLRCAL1`, `FDLI` 3 in `FDLJ` (`FDLY`, `FDLR` pieces), `FDLGGUF1` 7.
  `mlcodec.FORMAT_VERSION = 1`, `mlcodec.FORMAT_PARTS`; SPEC.md "Format version 1 - FROZEN".
- `tests/test_format_frozen.py` with `tests/format_v1_cases.py` and 31 stored files in `tests/data/format_v1/`
  (1.5 MB): one file of every fdl4 block form and of eight containers; it decodes each and re-encodes its input and
  fails if a byte differs. A change of written bytes needs format version 2.
- GGUF repository mode default: exact re-quantisation without rebuild hints (`laws="predict"`, `hints=False`).

## Unreleased - branch `finish`, 2026-12-03

- **Block form 14: 16-bit values whose low bits are not random** (`src_c/fdl4.c` `skew16`, `enc_skew16`, `dec_vals16`;
  `SPEC.md`; `tests/test_low_plane.py`). The plain 16-bit coder keeps the low plane (seven mantissa bits and the sign)
  as a raw byte a value. A half-precision value that holds a bfloat16 number has three zero bits there, so a
  half-precision file converted from bfloat16 weights - the float file of most GGUF repositories - cost 84.4 % of raw
  where zstd reaches 77 %. Form 14 writes both byte planes with prefix codes when a sample says the low plane costs at
  most seven bits a value: 67 % of raw on such data, both profiles. Data with a random low plane (trained bfloat16
  weights, true half-precision values) and every block coded against a reference write the same bytes as before.
  FORMAT ADDITION: a reader built before this change reports such a block as damaged. Found by running ggufpacker on
  the same repositories (`research/finish/PREDICTION_ggufpacker.md`).
- **Fast profile, modes 11 and 12**: the two byte forms are now one function (`enc_bytes`); the default build writes
  the same bytes as before (checked on blocks that take each form). Compile-time switches for measurement builds
  only: `FDL4_FAST_NOBYTES`, `FDL4_FAST_TOL=<percent>`, `FDL4_FAST_PICK`, `FDL4_NO_FORM14`
  (`research/finish/m1112_job.py`).
- Licence commits of branch `licence/noncommercial` brought onto the current code; `mlcodec/imatrix.py` carries the
  notice too. All test files pass on the laptop (`research/finish/results/tests_after_licence_laptop.txt`).
- Documents follow raw files (`docs/DISCREPANCIES_STATUS.md` items 1.2, 1.5, 1.8, 1.9): exact replay 1.08-1.16 bytes
  per parameter with the shipped module on the stored GPU captures; speed against ULPack's published figures 5.9x
  encode / 8.7x decode for the compact profile; monitoring rates -27.6 % against pcodec; the tied pair of the
  2.78 MB figure is 8192x256; checksum 19.2 GB/s on a server core. Item 1.6: the size of a version held on a card
  now has one set of figures in every document (12.5-78.6 % of a full copy, median 27.4 %, for fine-tunes related to
  their base; a full copy for unrelated ones), parsed from the raw files into `research/finish/results/versions_sizes.txt`.
- Block form 14 checked on four platforms (Linux x86-64 and ARM64, macOS ARM64, Windows): the digest of coded bytes of
  fixed inputs is the same on all four and on the laptop (1895f43b1dba48bd), every test file passes (the one that needs
  torch runs on Linux x86-64 only), and five test files run clean under the address and undefined-behaviour sanitizers
  (`research/finish/results/form14_fourplatforms_*.txt`).

## Unreleased - licence, 2026-12-02

- Licence chosen: PolyForm Noncommercial 1.0.0; any commercial use, internal company use included, needs a written licence from Sofia Budman (`LICENSE.md`, `COMMERCIAL.md`, `AUTHORS`). Every source file of the package and of `src_c/` carries the notice; `pyproject.toml` declares it. The ggml IQ3_S table keeps its MIT notice (in `LICENSE.md`).

## Unreleased — features recorded in code (documentation)

- **`mlcodec.rules` in C** (`src_c/fdlr.c`, library `fdlr`, `mlcodec/_fdlr.py`, `mlcodec/_tables.py`; branch
  `rules-c`): the step search, the decimal grid, the rank transform, the monitoring-rate recovery (shared scrape
  window, counter / window, float-counter dyadic grid), the 2-D median predictor and the record split, each with its
  inverse; the numpy code stays as the reference. `FDLRULE1` version 4 (plain form with whole numbers of either sign
  and its own step; decimal-grid body; rank body), `FDLRSET1` (`encode_each`), `FDLRTAB1` (`encode_table`),
  `FDLRREC1` (`encode_records`). `encode(..., effort=0|1|2, forms=...)`. Streams of more than 4096 values go to the
  integer coder alone. Measured results and their predictions: `research/rules_c/`.
- **`mlcodec.rules`, later on branch `rules-c`**: exception body (code 4: non-finite values and strays listed, the rest
  through a rule); block-minimum whole numbers (`kind` 2); repeated table columns (table kind 5);
  `encode_calibrated` / `decode_calibrated` (`FDLRCAL1`: SDSS frames and GALEX intensity maps back to whole detector
  counts; the calibration is given, not stored); decode speed: ordered-bit maps and block sums in C, one output buffer
  for record streams, no second CRC inside them (no format change).
- GGUF repo mode, container version 7: every container written now ends with a checksummed file table (`[table][BLAKE2b-8][length][FDLGGUF2]`); containers with the earlier trailer (versions 5, 6) are still read. `unpack` and `pack` remove what they started to write when anything fails. `unpack(check_external="after" | "first")`. Command line: `mlcodec gguf-pack / gguf-unpack / gguf-rank / gguf-info`. `mlcodec.rules` stream version 3 ends with a CRC-32 of the original bytes.
- **Block modes 11, 12, 13** (`src_c/fdl4.c`, `src_c/fdl4_tpl.h`, `SPEC.md`): reference blocks can be stored as
  mode 11 (unchanged values marked, count 0 = block equals reference), mode 12 (small steps as bytes), mode 13
  (compact, per-table rANS on a magnitude-difference symbol); readers that do not know these forms reject them.
- **`ref_cast`** (`mlcodec/__init__.py`, `mlcodec/torch_ckpt.py`, `SPEC.md`): a delta reference of another float
  type (`float32`/`float16`/`bfloat16`) is converted to the entry's own type (widening exact; narrowing rounds to
  nearest, ties to even; bfloat16 by integer arithmetic on bits; NaN/inf keep their top half) and its type recorded;
  reader rebuilds the same reference on every machine.
- **Profile `auto` and `fdl4_encode3`** (`src_c/fdl4.c`, `mlcodec/__init__.py`): `level="auto"` / `"auto:<MB/s>"` /
  `"auto:<MB/s>:<threads>"`; every block tried by both profiles and the smaller estimated load time kept
  (`fdl4_encode3(..., kb)`, `kb` = decode-thread nanoseconds per stored byte); bytes depend only on input and `kb`;
  `fdl4_encode` / `fdl4_encode2` are `kb = 0`. `fdl4` built `-O3 -ffp-contract=off`.
- **`mlcodec.rules`** (`FDLRULE1`, `src_c/` none): float32/float64 data that is really `reference + n*step` found
  from the values; exact whole numbers + rounding correction, or a plain fallback; stream version 3, CRC-32.
- **`mlcodec.gguf_repo` / `_ggufq` / `gguf_parse` / `src_c/ggufq.c`** (`FDLGGUF1` versions 5-7): GGUF repo mode;
  `gguf_parse` strict reader; `_ggufq` ctypes wrapper; `ggufq.c` prediction + packing; `laws="predict"|"fast"`;
  integer-coder residuals; `gq_init`; `-ffp-contract=off`. (See the Unreleased integer-coder section for version-6/7
  details.)
- **`ref_coded`** (`mlcodec/torch_ckpt.py`): reference kept coded in memory or one scratch file (`ref_coded=True`),
  decoded per tensor; `ref_dir`; `ref_cache`.
- **`kind: "same"`** (`mlcodec/torch_ckpt.py`, `SPEC.md`): a tensor sharing memory with an earlier tensor in the
  file is stored as a name (`src`), `len` 0, no payload; exact; checkpoint-wide dedup.
- **Integer tensors through the integer coder** (`mlcodec/torch_ckpt.py`, `mlcodec/ints.py`, `src_c/fdli.c`): integer
  and boolean tensors of every width (1/2/4/8 bytes) go through `mlcodec.ints` first (entry kind `fdli`); word-view
  `fdl4` (`kind` `fdl4` + `code_dtype` / `code_shape`) then raw is the fallback. (Details in the integer-coder
  section below.)

## Unreleased — integer coder (`mlcodec.ints`), 2026-12-02

- `src_c/fdli.c`, `mlcodec.ints`: lossless coder for 8/16/32/64-bit integers and bools, 1-D or a grid. Seven exact predictors chosen by coded cost, a 256-token rule, contexts from the neighbours' bit lengths, static 12-bit tables, four rANS states; integer arithmetic only; checksum of the values in every stream.
- Checkpoints: integer and bool tensors of every width go through it (entry kind `fdli`); files written before the integer coder still load. The `FDLI` stream format is version 2 (rANS states in [2^15, 2^31)); version-1 integer streams are not readable.
- `mlcodec.rules`: stream code 201 carries the whole numbers through the integer coder, with the row above on a grid (rule stream version 3; versions 1 and 2 still decode).
- `tests/test_ints.py`; measured numbers in `STATUS.md`, design numbers computed before the C in `research/intcoder/`.
- **Copy mode.** `mlcodec.ints` pieces can be stored as a LITERAL / COPY parse: magic `FDLZ`, minimum match 3 values, four streams (literals, literal run lengths, match lengths, distances; distance 0 = same distance as previous match), each coded by the plain coder (literals `_plain`, i.e. plain `FDLI` or `FDLR` when smaller; match streams plain `FDLI`); the outer CRC-32 field is written but not checked (inner `FDLI` streams are checksummed). `_worth_copy` probes three windows of up to 2^15 values (greedy parse) and requires an estimated 15 % saving; `_piece` keeps copy only if strictly smaller. New C `src_c/fdli.c` exports `fdli_lz_parse`, `fdli_lz_parse_opt`, `fdli_lz_expand`. **Price-optimal parse** `fdli_lz_parse_opt`: shortest path over positions, integer 1/16-bit prices (`lz_mprice`, order-0 literal price; `LZ_DEPTH` 12; `LZ_MIN` 3; `LZ_LONG` 48). Real token ids measured on `research/codec_free/tok_result_3_optimal_parse_long_window_ranks.txt`; see `docs/RESULTS.md`.
- **Rank form.** `mlcodec.ints` pieces can be stored as magic `FDLR`: values renumbered by frequency (most frequent -> 0; ties by smaller value; piece >= 4096; tried when order-0 entropy saving >= 1 bit/value); dictionary stores sorted distinct values + counts; the outer CRC-32 field is written but not checked (inner `FDLI` streams are checksummed); chosen when strictly smaller. `decode` signature unchanged; old calls to `encode` unaffected; **old blobs still decode**.
- **Longer pieces when repeats are present.** `mlcodec.ints` piece `2^20` -> `2^22` values for a plain sequence with repeats (`_worth_copy(flat, 12.0)`; `PIECE` / `PIECE_COPY`; `stride = 0`); docs corrected (was `2^22` always).
- **GGUF repo mode, container version 6: references from another repository** (`mlcodec.gguf_repo`, MATH.md 13.8). `pack(..., external=...)`: GGUF files of another repository are **named, not stored**; manifest `version` 6 when `external` is non-empty else **5 (unchanged)**; external entry `{"name", "size", "sha256", "ext": 1, "segs": [{"k": "ext", "len": n}, ...]}`; **segment kind `"ext"`**; tensors use external tensors as a **link**, a **seat coded against the external tensor**, or a **non-seat quant coded against the external tensor** (middle-sample `m = min(nblk, max(64, (1 << 18) // wpb))` blocks; **more codes predicted exactly wins**, strict `hx > hs`, tie keeps local seat); `_validate` reads 5, 6 and 7. `unpack(..., external=...)`: reader supplies externals (basename); **checked by size and sha256 before use**; **never written, never deleted, cannot be asked for as output**; rebuild **files coded against an external file first**. New `rank_external(path, candidates, threads=None, tensors=8)`: nearest relative by share of codes predicted exactly on the `tensors` largest quantised tensors, middle sample; best first; **model card `base_model` not a reliable guide**. Numbers for real files (7.13 % / 18.45 % / 21.47 % / 72.26 % / 74.06 %) were measured by packing reference + file **together** and subtracting; the run with the reference named and not stored is **in progress**, not presented as measured for this feature.
- **Integer coder decode: the outer CRC-32 of copy and rank pieces is no longer recomputed** (`mlcodec.ints`, `src_c/fdli.c`, MATH.md 15.11, 15.13, 15.14). `FDLZ` / `FDLR` pieces still **write** the `crc` field (CRC-32, `zlib.crc32`, `& 0xFFFFFFFF`, of the original piece's raw bytes); `_uncopy` / `_unrank` no longer check it. No protection is lost: every sub-stream is a plain `FDLI` stream whose header carries `hash64`, a checksum of its decoded values, checked in `fdli_decode` (decoder code -7); the expansion (`fdli_lz_expand`) / renumbering (`np.lexsort` + `np.take`) are deterministic functions of those streams. Measured (`research/intcoder/fuzz_copy.py`, laptop): 12 000 single-bit damages of copy / rank streams (three dtypes), every one refused or decoded exactly, none decoded to wrong values. **A single copy piece decodes its four streams on four threads** (`par`, `_uncopy`, `nl + 3*nm > 2^17`, `ThreadPoolExecutor(4)`). Measured on 2.96 M real GPT-2 token ids (laptop, `research/intcoder/prof_dec.py`): decode **851 -> 1413 MB/s with all threads, 876 -> 1195 MB/s with one**; before the change the CRC-32 was **30 %** of decode time and the four streams decoded in turn **another 30 %**. Docs corrected (sections 15.11, 15.13, 15.14 previously described the CRC-32 check and a -7 result from it). **FDLGGUF1 containers without `rc` / `lc` read as before.**
- **`mlcodec.ints.encode(..., copy=True)`** (`mlcodec/ints.py`; MATH.md 15.10, 15.14; API.md 9a). New keyword. **`copy=False` skips both the search for repeated runs (no `FDLZ` copy pieces, no `_worth_copy` probe / no `_copy`) and the longer pieces (no `2^22` `PIECE_COPY` lengthening)**; rank `FDLR` pieces are still considered; `decode` reads any piece kind regardless. Used with `copy=False` in `_res_pack` (`mlcodec/gguf_repo.py`): a residual stream has no repeats worth it; the search costs time. (`_piece(..., copy)`, `encode(..., copy=...)`.)
- **GGUF repo mode: residual streams through the integer coder** (`mlcodec/gguf_repo.py`, `src_c/ggufq.c`, MATH.md 13.3-13.4, 13.7; ARCHITECTURE.md 2.5, 3; `_res_pack`, `_res_unpack`, `_code_quant`, `q` segments, `gq_zig`, `gq_unzig`, `_ggufq.zig` / `unzig`, `unpack`). **Code residuals:** integer coder `mlcodec.ints.encode(..., stride=0, copy=False)` (`uint8`, or `uint16` when `wide`; zigzagged `gq_zig`); streams **under 2^20 values are coded both ways and the smaller kept**; zstd -9 fallback when smaller; **`rc`** = 1 marks integer-coded `res`. **Law residuals:** zigzag 32-bit, one plane per law integer, `uint8` / `uint16` (`lwide`), only if max < 2^16; **ALWAYS coded both ways, smaller kept**; **`lc`** = 1 marks integer-coded `law` (`lawp` = 1); or plain law bytes under zstd when smaller. `q` segments **without `rc` / `lc` read as zstd**; containers without them read as before. Why integer coder wins on code residuals: fractional bits a symbol and contexts; zstd's byte coder has a floor near one bit a byte unless it finds matches. Measured on synthetic residual streams (`research/packprof/res_coder.py`, laptop): at 95 % of codes exact 0.470 vs 0.747 bits a weight (zstd -9), encode 355 vs 92 MB/s; at 99 % 0.124 vs 0.206; at 85 % 1.074 vs 1.524; code-residual part fell 38-40 % on fake test files (2.50 -> 1.55 %, 2.69 -> 1.61 %, 1.57 -> 0.95 %; `tests/test_gguf_law.py`). Law residuals tried both ways because the law stream is several unlike components and the integer coder builds one set of tables per 2^18 values; alone up to 6x larger than zstd on small tensors (0.35 % -> 2.11 %). Pack speed vs reference (laptop, fake files 38-55 MB, `research/packprof/prof_pack2.py`): Q6_K 20.6 -> 31.9 MB/s, Q4_K 12.1 -> 15.7 MB/s; before zstd -9 of residuals 26 %, numpy passes 31 %, law prediction 35 %; after law prediction 48-60 %. **Real repositories are not measured yet for this change.**
- **GGUF repo mode: the model's original safetensors file as an external reference** (`mlcodec/gguf_repo.py`, MATH.md 13.9; API.md 11; ARCHITECTURE.md; `_is_st`, `_st_tensors`, `_pair`, `float_bits`, `_ref_values`). An `external=` reference may be a **`.safetensors` file** (`_is_st`; named, not stored; checked size + sha256 at unpack); `_st_tensors` reads the safetensors header and **float tensors F32 / F16 / BF16 only**, other dtypes fall into gaps; gives up (`None`, opaque `ext`, no pairing) on short file, header length `n < 2` or `n > min(size - 8, 2^28)`, non-JSON header, missing/unparseable `dtype` / `shape` / `data_offsets`, count <= 0, length mismatch, `a < 0`, `8 + n + b > size`, or overlapping kept tensors. **Pairing** `_pair`: not by name; same element count; **measured sample**: float tensor share bit-equal after the cast (**floor 0.5**, `m = min(n, 2^14)`, middle); quantised tensor share of codes predicted exactly (**floor 0.3**, `m = min(nblk, max(16, 2^14 // wpb))` blocks, middle); **tensors whose name has the same first number tried first** (`first[:32]`, then `rest[:64]`); then coded as in 13.8. **Cast** `float_bits`: F32 kept; **F16 round-to-nearest-even**; **BF16 `(u + 0x7FFF + ((u >> 16) & 1)) >> 16`, NaN -> `(u >> 16) | 0x40`**. Unpack needs no change: every reference is a (file, segment, type) pointer. Measured (`research/codec_free/stref_probe.py`, laptop, range requests): bartowski Qwen2.5-0.5B-Instruct f16 vs published weights 24 tensors sampled 100.0000 % bit-equal after cast, float file 0.00 % vs 84.7 % float coder; SmolLM2-360M same except attention q (3.2 %; rows permuted); Qwen's own GGUF does NOT match published weights (0.90-0.99 correlation, 33-74 % size difference; another checkpoint; old coding); fake-file float file 0.20 % (229 937 -> 7 820 bytes); quant-only 74 041 -> 7 359; byte-identical rebuild; whole real repositories not measured yet (a run is in progress).
- **GGUF repo mode: a reference whose rows are in another order** (`mlcodec/gguf_repo.py`, MATH.md 13.9; `_pair`, `_ref_perm`; `pm`, `pc`). When no candidate passes, for a **2-D tensor**, `n % c == 0`, `1 < n // c <= 2^16`, `n <= 2^26`, row length `c = t[5]`: for **48 evenly spaced columns** each row (dequantised if quant) is matched to the nearest upstream **float** row of the same row length in **squared distance** `sum (mine-theirs)^2 = m2 + t2 - 2 mine.theirs` (float64, blocks of 2048; `(first or rest)[:8]`); accepted only if the sample then passes the same floor (0.5 / 0.3). Stored: order as **`rows * 4` bytes** uint32 little-endian, **zstd'd, once per reference tensor**; **`pm`** blob index, **`pc`** = `c`. `_ref_perm` checks: float reference; `c != 0`; `perm.size == rows`; `rows * c * isz == nb`; `perm.max() < rows`. Why: converters of llama-architecture models permute rows of attention q / k matrices. Fake-file tests: float 0.20 % + 110 bytes vs rows in place; quant-only 74 041 -> 7 489; byte-identical. Real files not measured yet.

## Unreleased — versions on one card (`mlcodec.versions`), 2026-12-01

- `mlcodec.versions`: base + fine-tune versions on one GPU, bit-exact switch; one-pass Triton kernel for a whole foreign version (T4: 1028 -> 36.7 ms).
- `replay.c`: canonical NaN, so replay digests agree across platforms.
- `STATUS.md`: one-page state of every direction; `research/`: every benchmark round's scripts and results.

## Unreleased — exact per-step checkpoints (`mlcodec.replay`)

A per-step training checkpoint that stores the step's gradient and, for every state tensor, the correction between a
reproducible CPU replay of the optimizer step and the state the GPU really produced. Restoring = replay + correction,
bit for bit, on any CPU. New files only; nothing else changes and every earlier file reads as before.

### Added
- **`src_c/replay.c` → library `mlreplay`** (built by `build_lib.py` next to `fdl4`): one optimizer step in plain C with a
  fixed operation order, `-ffp-contract=off`, no fast-math, `-mfma` on x86-64, and fused multiply-adds only where
  PyTorch's CUDA kernel has them (explicit `__builtin_fma` / `__builtin_fmaf`, correctly rounded on every CPU). Per-step
  scalars (bias corrections, step size) are computed by the writer and stored, so the reader never calls `pow()`.
  Recipes: `adamw_fused` (fused kernel of torch 2.5: moments in double), `adamw_fused32` (fused kernel of newer torch,
  seen on 2.14.1: everything in float), `adamw_foreach`, `sgd_fused`, `sgd_foreach` (with Nesterov, dampening, weight
  decay, first step). `TorchStepRecorder` picks between the two fused-AdamW recipes on its first save, by trying both
  on a sample of the largest tensor (`choose_kind`).
- **The recipes reproduce PyTorch's CUDA kernels exactly** on GPU captures (laptop RTX 4050, torch 2.5.1): fused AdamW
  and foreach AdamW 100.0000% of w / m / v on every one of 35.8 M values over 4 + 2 steps; SGD foreach, SGD Nesterov
  foreach and fused SGD 100.0000% of weights and momentum buffer. Key finding: the fused kernels compute in DOUBLE
  (their hyper-parameters are doubles) with fma; torch's own CPU optimizer computes in float, which is why replaying
  with it matched only 54-89% of the values.
- **`mlcodec.replay`**: `TorchStepRecorder(optimizer, names)` (`before_step()` after backward, `save(path)` after
  `optimizer.step()`), `load_step(path_or_bytes, prev)`, `encode_step` / `save_step`, `replay`, `scalars`, `step_info`,
  `apply_state`. File format `MLRSTEP1`: JSON header with a 64-bit BLAKE2b checksum, per-tensor gradient (stored as
  bfloat16 when every float32 value has a zero low half, else float32) and one fdl4 stream per state tensor coded against the replay;
  every stream carries the codec's per-block checksums, so a damaged file or the wrong previous state raises
  `DecodeError`. Tensors without a gradient are carried over unchanged.
- **Size**: 1.017 bytes per parameter for a full AdamW step (gradient 1.017 + corrections 0.0001), against 7.10 for the
  state coded as a delta of the previous one and 12 raw (35.8 M-parameter model, fused and foreach AdamW).
  [Note of 2026-12-03: the laptop capture behind 1.017 was not kept, so that figure has no raw file. The shipped module on
  the ten stored GPU captures (A100 and T4, torch 2.5.1 and 2.14.1) measures 1.08-1.16 bytes per parameter with
  corrections below 0.0003, against 6.3-7.2 for a plain delta: `research/finish/results/replay_shipped_results.txt`.]
- **Same bits everywhere**: replay bytes and correction bytes identical on Windows x86-64 (zig), Linux x86-64, Linux
  ARM64, macOS ARM64 and Windows x86-64 runners; corrections written on one machine decode bit-exact on the others
  (prototype check, GitHub run 45907035744). `tests/test_replay.py` pins the replay bits of fixed inputs
  (`REFERENCE`), so every test run on a new machine checks it again.
- **Replay time** for 162 M parameters, one thread: 0.4-1.1 s per step (Apple M-series fastest, laptop slowest).
- `tests/test_replay.py`: round trips for all four kinds with 0 / 1% / 50% of values differing from the replay, SGD
  first step / Nesterov / no momentum, chains of steps, 600 damaged files (599 rejected, 1 harmless, 0 wrong),
  wrong previous state detected, a torch optimizer recorded and restored (AdamW single-tensor and foreach, SGD; fused
  AdamW on CUDA when present).

### Limits
- float32 parameters only; AdamW, Adam without weight decay, SGD; no amsgrad / maximize. Other optimizers would need a
  recipe (the correction still makes them exact, at a higher cost).
- The recipe follows the PyTorch version, not the GPU: on one Tesla T4 the torch-2.5.1 kernel matched `adamw_fused`
  100.0000% and the torch-2.14.1 kernel only 51-54% of m, while `adamw_fused32` matched the 2.14.1 kernel 100.0000%
  (T4: Pythia-160m 3 steps + a 36 M model 2 steps; A100-SXM4-40GB: Pythia-160m 3 steps; RTX 4050: 2.5.1 only).
  A future torch may change its kernels again; the correction keeps files exact, `choose_kind` then picks the closest.
- `sgd_fused` and `adamw_foreach` / `sgd_foreach` are checked against torch 2.5.1 only.
- x86-64 builds of `mlreplay` need a CPU with FMA (Haswell, 2013, or later); ARM64 always has it.
- The optimizer's step counter is not part of the state dict; restore it from the full checkpoint plus the number of
  step files.

## 0.2.11 — 2026-11-26

Two holes closed. Fine-tuned weights stored alone no longer lose to byte-wise coders, and the prediction of
checkpoint state no longer depends on the optimizer being Adam or on tensor names. One new kind of the mixed-width
wrapper (kind 4) and one new optional field of the prediction record (`floor`); files written by 0.2.10 read as before.

### Added
- **Low halves from a dictionary (block mode 10, kind 4).** A 32-bit block in which the low 16 bits of many values
  come from a small set (up to 255 values) is split by a bitmap; those values are stored as their high half plus a
  dictionary index. Kind 1 of 0.2.10 was the special case "dictionary = {0}". The case that led to it: weights
  that started as 16-bit numbers and were never touched by training are still multiplied by the weight-decay factor
  every step, so after N steps they are no longer 16-bit numbers, but their low halves take a handful of values
  (18 on the Pythia-70m embedding after 1100 AdamW steps; the claim was checked by replaying the 1100 float32
  multiplications: 100.0000% of 11.2 M values reproduced bit for bit, `benchmarks/why_untouched_weights.py`).
- **Prediction rules read off the data** (`torch_save(..., prev=...)`). For every float32 tensor of 65536 values or
  more a sample of the changed values is examined: when at least 5% of the sample was multiplied by one number, that
  number becomes a candidate prediction, as one multiplication, as K float32 multiplications or as K fused steps
  (K = the step gap when the checkpoints state it, else 1; the float32 constant is the one of five neighbours that
  reproduces most sampled values bit for bit). No optimizer names are involved. This catches weights under AdamW
  weight decay, momentum buffers of SGD and RMSprop, Adadelta's accumulators, ASGD, and Adamax.
- **`floor` in prediction records.** Adamax keeps `max(beta2 * u, eps)`: half of its values sit on eps and never
  move, and a plain multiplication spoiled them (the prediction was, rightly, rejected). With the floor the rule is
  `max(decayed value, floor)`.
- `torch_save(..., predict=False)` codes against the earlier values only.
- `benchmarks/optimizer_survey.py`: every optimizer of the installed PyTorch on one toy model, per state tensor.

### Changed
- Narrowing of 32-bit blocks whose values are 16-bit floats: a block whose first 64 values have zero low halves is
  tested for that kind at once; when every sampled value converts to a 16-bit float, the general conversion is tried
  before the wrappers' counting pass. Cause of the 12-15% loss of 0.2.10 on 16-bit-valued float32 (rounds 28-31):
  every block of the Pythia-70m file holds subnormal halves (0.27% of the values), so no block passes the plain
  IEEE-half test, and on the general path the counting pass ran first. Same bytes.
- Predicted references are computed by the library (`fdl4_predict`: the three kinds and the floor, 4096 values at a
  time) and called from a thread pool. Same bits as the NumPy definition, which stays as `_predict_np` and is tested
  against it with zeros, infinities, NaNs and subnormals. The fused kind stores every NaN it produces as 0x7FC00000:
  x86 and ARM differ in the bits of inf - inf. Round 35: one checksum over 192 calls on Linux x86-64, Linux aarch64,
  macOS arm64 and Windows; address / undefined-behaviour sanitizers clean on both Linux machines.
- Package version 0.2.10 → 0.2.11.

### Verified (public GitHub runners, rounds 29 to 33; reports in `benchmarks/results/server-0.2.11/`)
- Address + undefined-behaviour sanitizers, round 30: 80 runs of 700 damaged inputs and 126 runs on edge sizes on
  Linux x86-64 and on aarch64, thread sanitizer 22 runs on each: no report, no silently wrong result. Round 33
  (narrowing change): 52 runs of 300 damaged inputs on each, none failed.
- Coded bytes identical on Linux x86-64, Linux aarch64, macOS arm64 and Windows x86-64 (34 cases in round 30, 26 in
  round 33, where every case also equals the round-30 source). All seven test files pass on the four systems.
- **Fine-tuned Pythia-70m weights taken alone: 82.15% → 70.75% (ZipNN 0.5.4: 72.84%).** Files built from real
  weights, 30 M values, fast profile, one thread on EPYC 9V45, size and encode / decode MB/s: 43% of the rows
  16-bit-origin after weight decay 83.92% → 67.13%, 1113 / 1918 (ZipNN 74.69%, 526 / 1344); every value of that kind
  82.04% → 44.84%, 1331 / 2366 (49.00%, 598 / 1677); 8-bit weights times a scale 82.98% → 48.52%, 1089 / 2253
  (54.17%, 543 / 1379).
- **Real AdamW checkpoints of a Pythia-70m fine-tune** (weights + both moments, 845 MB), against an earlier one, fast
  profile, % of raw tensor bytes, restored bit for bit. Plain reference / optimizer rules by name (0.2.10) / plus
  rules read off the data: 1 step apart 35.17 / 30.63 / 29.50; 10 steps 42.70 / 37.86 / 35.61; 100 steps
  48.73 / 44.72 / 41.46. The added gain is in the weights: 23.09 → 19.68, 33.14 → 26.40, 42.40 → 32.63.
  The whole checkpoint alone: 67.59 → 63.74.
- Toy model (embedding 20000 x 64, half of the rows never used), 10 steps apart, tensor against its earlier version,
  plain → predicted: AdamW weights 36.3 → 6.8%; SGD momentum buffer 39.4 → 13.5%; SGD with weight decay, weights
  44.5 → 7.9%; Adamax `exp_inf` 28.6 → 0.02%; RMSprop `momentum_buffer` 39.4 → 11.0%, `grad_avg` 33.7 → 0.5%;
  Adadelta 39.3 → 10.8%; ASGD 16.9 → 1.5%. Unchanged where no rule exists (dense layers, Adagrad, Rprop, Adam with
  coupled weight decay).
- Share of optimizer state that training does not touch (second moments equal to the exact replay), same fine-tune:
  39.9 / 37.3 / 35.2% of the whole state over 1 / 10 / 100 steps; the input embedding (37% of the parameters)
  99.8 / 98.9 / 94.8%, all other tensors 5.3 / 1.9 / 0.8%.
- Single encode against 0.2.9, one thread, fast profile, round 34 (EPYC 7763 / Neoverse-N2; sanitizers 52 runs
  clean on each, bytes equal to round 30 on four systems): 16-bit-valued float32 x1.19 / x1.15 (0.2.10: x0.85-0.92);
  bfloat16 kept in float32 x1.02 / x0.98 (round 33, before zero low halves were tested at once: x0.93 / x0.88);
  true float32 x1.03 / x1.12; float16 x1.02 / x0.97.

### Known gaps
- **Cost of prediction.** With the prediction in the C library (round 35, 845 MB, Xeon 8573C, 1 / 10 / 100 steps):
  load 0.74-0.76 s → 0.79 / 0.81 / 0.94 s (+7 / +8 / +24%), save 1.13 s → 1.36 / 1.34 / 1.49 s (+20 / +19 / +31%).
  In NumPy on one thread (round 32) it was +32-90% on load and +40-75% on save. What is left on the save side is
  mostly the search for a rule on a sample of every tensor, done in Python; not broken down further yet.
- Exact replay stops at 256 steps (64 for the fused form); beyond that only the one-multiplication prediction is
  used. SGD stores no step count, so its momentum buffer gets the one-multiplication form only.
- Zeroed low mantissa bits are still paid for in four places (16 kept bits: 4 bits lost per value; 8: 2; 4: 3; 0: 7),
  because raw parts are stored as they are. One change would cover them (code a raw part by its statistics when a
  sample shows it is not random); it matters only for truncated or quantized data.
- 8-bit weights times a scale have 255 distinct values in all; a dictionary of whole values would do far better than
  the 48.5% the low-half dictionary gives.
- The general conversion of 16-bit floats inside float32 (subnormals included) and its inverse are scalar loops:
  decode 2.0-2.7 GB/s against 6.4-8.4 GB/s for the zero-low-half kind.

## 0.2.10 — 2026-11-26

Training checkpoints: what plain weights do not have. Exact zeros and 16-bit numbers inside 32-bit tensors are now
marked instead of being paid for in full, and the checkpoint writer predicts the optimizer's running averages from
the earlier checkpoint. Two new block modes (9, 10) and one new footer field (`pred`); a 0.2.9 reader rejects such
files as damaged rather than misreading them. Nothing was published with the 0.2.9 form.

### Added
- **Zero wrapper (block mode 9).** A bitmap of the non-zero values, then an ordinary block holding only those.
  Used when exact zeros are at least 1/32 of a 16-bit block or 1/48 of a 32-bit block. Minus zero is not a zero.
- **Mixed-width wrapper (block mode 10).** A 32-bit block in which some values, but not all, are exactly 16-bit
  numbers (zero low half, or an exact IEEE half) is split by a bitmap into a 16-bit part and a 32-bit part.
  Both wrappers apply to blocks coded without a reference; with a reference the difference coder already handles
  these values.
- **Prediction of optimizer state in `torch_save(..., prev=...)`.** For Adam / AdamW `exp_avg_sq` and `exp_avg`
  and RMSprop `square_avg`, the reference is not the earlier tensor but what the optimizer would have made of it
  with a zero gradient: the optimizer's own float32 multiplication replayed step by step (bit-exact for every value
  the gradient did not touch), or one multiplication by the decay to the power of the step gap. The choice is made
  per tensor on a sample of 32768 values, the plain reference is kept when it is as good, and the record of what
  was used is stored with the tensor. Loading needs nothing but the same earlier checkpoint.
- AVX2 / BMI2 loops for the 16-bit delta encoder, chosen at run time by the library's own CPU detection
  (`FDL4_SCALAR=1` switches them off; `fdl4_cpu_level()`); the delta code table is built from the sample.
- `tests/test_checkpoint_parts.py`: zeros, mixed widths, minus zero, sizes around the switch-on point and a block
  edge, prediction records (replay exactness, rejection of bad records), a real `torch.optim.AdamW` round trip.

### Changed
- Before counting zeros and 16-bit values over a whole block, the encoder looks at 64 values out of every 1024 and
  counts only when that sample says it may pay. The unconditional count of the first version cost 6-20% of single
  encode on plain data (round 27); with the sample plain float32 encodes at x1.07-1.12 of 0.2.9 (round 28).
- Split and join loops of the wrappers handle eight values at a time, with one test for a group of one kind.
- `always_inline` on the raw-bit loop: the 6% delta-decode loss on Neoverse-N2 seen in round 25 is gone (x1.00).
- Package version 0.2.9 → 0.2.10.

### Verified (public GitHub runners, rounds 27 and 28; reports in `benchmarks/results/server-0.2.10/`)
- Address + undefined-behaviour sanitizers: 56 runs of 700 damaged inputs plus 70 runs on edge sizes (1 to 70001
  values; all zeros, one non-zero, minus zeros, mixed) on Linux x86-64 and on aarch64, both rounds: no report, no
  silently wrong result. Thread sanitizer: 14 runs on each, no report.
- Coded bytes identical on Linux x86-64, Linux aarch64, macOS arm64 and Windows x86-64 (22 cases, both profiles),
  and identical between rounds 27 and 28. All seven test files pass on the four systems.
- Size, % of raw, fast profile (ZipNN 0.5.4 in brackets). Files built from real weights (OLMo-2 7B float32,
  Pythia-70m 16-bit-valued), 30 M values each:
  - float32 with 31% zero rows: 83.48 → 57.71 (68.68); 37% of rows 16-bit-valued: 83.91 → 68.19 (74.68);
    both: 84.46 → 55.07 (66.68); half of the values zero at random places: 82.21 → 44.70 (53.91);
    bfloat16 with 30% zero rows: 65.53 → 45.78 (56.14).
  - Real AdamW state of a Pythia-70m fine-tune (1100 steps), each array alone: first moments 83.8 → 60.2 (64.1),
    second moments 84.5 → 60.8 (62.6).
- Speed where a wrapper is used, Xeon 6975P-C, one thread, fast, encode / decode MB/s: zero rows 935 / 2351
  (ZipNN 434 / 810), mixed widths 831 / 2035 (469 / 994), both 703 / 1945 (432 / 838), bfloat16 zero rows
  1002 / 2958 (612 / 954). Against 0.2.9 on the same files (which did not shrink them): encode x0.68-0.89,
  decode x0.80-0.99.
- Whole checkpoint (weights + both moments, 845 MB) against an earlier one, fast profile, % of raw tensor bytes,
  restored bit for bit: 1 step apart 35.17 → 30.63, 10 steps 42.70 → 37.86, 100 steps 48.73 → 44.72.
  By part at 10 steps: second moments 40.60 → 29.68, first moments 54.31 → 50.70, weights unchanged (33.14).
  Cost: save 0.83-0.87 s → 1.05-1.24 s, load 0.56-0.59 s → 0.69-0.87 s (the prediction runs in NumPy on one thread).

### Known gaps
- **Fine-tuned weights taken alone: 82.15% against ZipNN 72.84%.** Unchanged by this version. Measured cause
  (round 28): the 31% of weights the training never touched started as 16-bit numbers and only went through weight
  decay, so their low 16 bits are almost a function of the high bits (middle byte 3.98 bits of 8, low byte 0.99);
  the weights that were trained have nothing to gain (8.00 / 8.00). The float32 single mode stores the low bits
  raw. Against an earlier checkpoint or the base model the same weights code at 23-42%.
- 16-bit-valued float32, single: encode x0.84-0.87 of 0.2.9 in round 28. A fix (the cheap whole-block check first
  when the sample is all of one narrow kind) is in the source, gives the same bytes, and is not yet timed on a server.
- The exact replay for first moments (`fma`) matches what PyTorch computes with a fused multiply-add; on a machine
  or version that computes it otherwise the writer falls back to the one-multiplication prediction by itself.
- The prediction is not applied to the weights themselves (momentum prediction measured in round 26: 23.0 → 16.4%
  at 1 step, little at 100).

## 0.2.9 — 2026-11-25

Second version of the 16-bit planes layout: the size lost in 0.2.8 comes back, and both directions get faster.
The 16-bit block modes 7 and 8 changed their byte layout (nothing was published with the 0.2.8 form).

### Changed
- **Size of delta blocks.** The loss in 0.2.8 was traced to the 11-bit code-length limit on an alphabet with a long
  tail (231 symbols in use), not to the shared table as such. Quotients of 64 and above now go to a side list of
  17 bits per value, and every class is fitted to the shared table: starting from the mean bit length minus one, each
  class moves its `k` by -1 / 0 / +1 to whatever is cheapest under the current table, twice, on a sample of 1 in 32.
- **Layout.** The raw plane comes first and is written straight into the output; eight code streams (two groups of
  four); the code-length table lists only the symbols up to the highest one used.
- **Encoder.** The sample is copied out so the choice of `k` and of delta or single runs on a few kilobytes; the delta
  passes work in chunks of 4096 values so the 32-bit scratch stays in the first-level cache; a block coded by one
  thread is written straight into the output buffer.
- **Vector loops.** The four plain loops (split and join for single, difference and its inverse for delta) are written
  with SSE2 and NEON, with a scalar form for the tail and other machines. All three forms give the same bytes.
- **Decoder.** Up to four symbols per table lookup when the codes are short (at least 1.5 symbols per lookup on
  average and a block of 32768 values or more), otherwise a one-symbol loop with fixed output steps.
- Package version 0.2.8 → 0.2.9.

### Measured and rejected
- Eight code streams in flight instead of two groups of four: no gain on Neoverse-N2 (2819 vs 2897 MB/s), slower on
  Xeon 8573C (1582 vs 1847). Removed.
- A code table per `k` instead of one shared table: 0.3 to 0.8 points smaller in a prototype, but it rules out
  multi-symbol lookups. Not built.

### Verified (public GitHub runners, rounds 22 to 24; reports in `benchmarks/results/server-0.2.9/`)
- Address + undefined-behaviour sanitizers: 40 runs of 700 damaged inputs on Linux x86-64 and on aarch64, no report,
  no silently wrong result. Thread sanitizer: 6 runs on each, no report.
- Coded bytes identical on Linux x86-64, Linux aarch64, macOS arm64 and Windows x86-64 (SSE2 and NEON builds), and
  identical between the vector and the scalar build. All six test files pass.
- Phase timings on the servers found the Neoverse-N2 regression of 0.2.8: rebuilding values took 0.38 ns per value
  there against 0.11 on EPYC, because the compiler had not vectorised that loop on ARM.
- One thread, encode / decode MB/s (size). 0.2.8 → 0.2.9 on the machines where both were run:
  - Neoverse-N2, float16 single: 1129 / 2137 → 1390 / 2960 (the removed turbo mode of 0.2.7 gave 550 / 2845);
    bfloat16 single decode 2286 → 4697; float16 delta 506 / 864 → 604 / 1096.
  - float16 delta size 61.44% → 60.81% (0.2.7 fast profile: 60.60%); SmolLM2 fine-tune against its base
    46.87% → 46.04% (0.2.7: 45.19%, ZipNN 54.38%).
- Against ZipNN 0.5.4 on Xeon 6975P-C, same files, one thread: float16 delta 639 / 1010 vs 436 / 786; float16 single
  1553 / 2331 vs 651 / 1602; bfloat16 delta 473 / 781 vs 395 / 640; bfloat16 single 1396 / 3455 vs 699 / 1747.
  Four threads: 1334 / 2654 vs 592 / 1120; 3068 / 5810 vs 1040 / 4712; 977 / 1931 vs 569 / 1036; 3044 / 8306 vs
  1102 / 5076.
- Whole models through the module, ZipNN called once per tensor, same machine, in memory:
  - Pythia-70m, four threads: single 1828 / 3917 vs 1405 / 4824; against the previous step 1097 / 1809 vs 641 / 1146.
  - SmolLM2-360M-Instruct (bfloat16), one thread: single 1038 / 2226 vs 1036 / 2534; against its base 560 / 924 vs
    681 / 894. Four threads: 1937 / 5363 vs 1742 / 5630; 821 / 1760 vs 1000 / 1679.

### Known gaps
- Whole bfloat16 models through the module: decode of a single file is at x0.88 to x0.95 of ZipNN and encode against
  the base at x0.82; the other six figures are level or ahead. Pythia-70m single decode at four threads is x0.81.
- Delta files at the default profile are still 0.2 to 0.9 points larger than the 0.2.7 fast profile.
- In delta mode the two scalar passes (coded byte and raw bits in the encoder, raw bits back to values in the decoder)
  take about 70% of the time. Variable shifts cost three micro-operations each on Intel without BMI2; a run-time
  switch to a BMI2 build of these loops has not been tried.

## 0.2.8 — 2026-11-25

A new layout for 16-bit values (float16, bfloat16, and float32 files whose values are 16-bit) at the
default profile. The compact profile and the 32-bit paths are unchanged.

### Changed
- **16-bit "planes" layout (block modes 7 and 8)** replaces the interleaved fast modes and the turbo
  modes for 16-bit values. One prefix table codes one byte per value; everything else is a raw plane.
  - Single: the coded byte is the exponent field (bits 7..14), the raw byte is the low 7 bits and the sign.
  - Delta: `z = zigzag(ord(t) - ord(r))`, `k` comes from a per-class table (class = bits 7..14 of the
    reference, `k` = mean bit length of `z` in the class minus 1 or 2, estimated from every 16th value),
    the coded byte is `min(z >> k, 255)`, the low `k` bits are packed raw, rare large values keep their
    whole `z` in a side list.
  - The coded bytes are cut into four runs, each its own bit stream. The decoder keeps four streams in
    flight and takes up to two symbols per table lookup; the encoder puts four codes into the bit buffer
    per store. In delta mode `k` depends on the reference only, so the raw bit positions do not wait for
    the code streams, and the last step (difference back to a value) is a plain vectorisable loop.
- Level 2 ("turbo") is now the same as level 0 for 16-bit values. 16-bit block modes 2 to 5 are no longer
  written or read (nothing was published with them).
- Package version 0.2.7 → 0.2.8.

### Verified (public GitHub runners, round 19; reports in `benchmarks/results/server-0.2.8/`)
- Address + undefined-behaviour sanitizers: 36 runs of 700 damaged inputs on Linux x86-64 and on aarch64,
  no report, no silently wrong result. Thread sanitizer: 6 runs on each, no report.
- Coded bytes of four generated cases identical on Linux x86-64, Linux aarch64, macOS arm64 and Windows.
  All six test files pass on the four systems.
- One thread, Xeon 6975P-C, encode / decode MB/s (size), Pythia-70m in 16-bit form:
  - single: 0.2.7 fast 625 / 1284 (83.85%), 0.2.7 turbo 665 / 2174 (83.87%), **0.2.8 1249 / 2341 (83.85%)**,
    ZipNN 665 / 1635 (83.78%).
  - against the previous step: 0.2.7 fast 366 / 595 (60.60%), 0.2.7 turbo 538 / 1006 (65.37%),
    **0.2.8 498 / 909 (61.44%)**, compact 312 / 398 (60.32%), ZipNN 442 / 794 (67.92%).
- Four threads, same machine: single 2627 / 5828 vs ZipNN 1077 / 4761; delta 1026 / 2063 vs 608 / 1148.
- Whole models through the module, ZipNN called once per tensor, four threads, in memory:
  - Pythia-70m (16-bit values in float32): single 1831 / 3819 vs 1052 / 4127; delta 974 / 1660 vs 649 / 1167.
  - SmolLM2-360M-Instruct (bfloat16): single 1579 / 4326 vs 1712 / 5615 (66.55% vs 67.19%); against its
    base 724 / 1553 vs 1124 / 1692 (46.87% vs 54.38%). In 0.2.7 these were 630 / 1737 and 334 / 797 on
    another machine, against ZipNN 1863 / 4383 and 1210 / 1752.

### Costs and known gaps
- Delta files at the default profile are larger than in 0.2.7: 61.44% vs 60.60% on Pythia-70m and
  46.87% vs 45.19% on the SmolLM2 fine-tune. The reason is one shared code table instead of one per
  class. The compact profile is unchanged (60.32% on Pythia-70m).
- bfloat16 whole models are still behind ZipNN in three places: single decode x0.77, delta encode
  x0.64-0.72, delta decode x0.92. Encode of a single file is about even.
- On Neoverse-N2 single decode is slower than the removed turbo mode was (2144 vs 2845 MB/s on one
  thread); encode doubled (1132 vs 550).
- 16-bit single files: ZipNN's file is 0.07 points smaller (83.78% vs 83.85%); compact gives 83.70%.

## 0.2.7 — 2026-11-25

Review pass over 0.2.0–0.2.6, then fixes in the codec itself. The fdl4 stream gets format version 1;
version 0 streams and all wrapper files written by earlier versions stay readable.

### Fixed
- **Wrong data from the `SHORT8` decoder shortcut (0.2.5).** In turbo single mode it read the last
  values of a block from stream 0 instead of stream `i mod 8`, so a block whose size is not a multiple
  of 8 decoded to different values (first seen on a float16 tensor of 1,048,581 values). No test covered
  such sizes. On the servers the shortcut gave +1% (Intel Xeon 8370C) and 0% (Neoverse-N2), so it was
  removed rather than repaired; the rejected `READ8` experiment was removed with it.
- **Load speed lost to BLAKE2b digests (0.2.1).** On one 67 MB tensor: `decompress` 3854 MB/s,
  `load_state` 464 MB/s, `torch_load` 329 MB/s. Coded payloads and references are no longer hashed in
  Python (see the block checksum below). Raw (non-float) payloads keep their digest.
- **`torch.load` without `weights_only`** in the safetensors fallback of `integrations.py`.
- **`SPEC.md` said the thread count does not change the output bytes; it could.** Blocks were written
  in completion order. The encoder now places blocks in block order.
- A `.tobytes()` copy of every payload in `torch_save`; a `KeyError` for a tensor missing from the base
  model in `st.py` is now a `ValueError`.

### Added
- **Checked decoder.** `fdl4_decode2(W, ...)` takes the width the caller's buffer was sized for, checks
  everything it parses and where every stream ends, and returns an error code on bad input. It does not
  read outside the input or write outside the output. Bounds checks run once per stretch, not per value:
  each decoder works out how many groups every stream can serve at the longest code, decodes those
  unchecked, and repeats.
- **Block checksum, fdl4 format version 1.** The index entry grows from 12 to 20 bytes and carries a
  64-bit checksum of the block's decoded values (eight lanes of 64x64->128-bit multiply-fold, about
  18 GB/s on one laptop core; measured again 2026-12-03 through `fdl4_hash64`: 19.2 GB/s on a server core and 14.2 on the
  laptop for a 256 MB buffer, 24-40 GB/s for one block that fits the cache, `research/finish/results/claims_server_result.txt`).
  The decoder verifies it in its own threads. It catches damaged payloads
  and a delta reference with other values. `DecodeError` (a `ValueError`) reports both.
- **Stored blocks.** A block that would code to more than its raw size is stored as is (first byte 6):
  random bytes now come out at 100.00% instead of expanding.
- **Whole checkpoints in parallel.** A real checkpoint is hundreds of tensors smaller than one codec
  block, so block threads had nothing to share. `save_state`, `load_state`, `torch_save`, `torch_load`,
  `compress_file` and `decompress_file` now code tensors of at most one block one per pool thread (the
  C calls release the GIL) and larger tensors with the codec's block threads; payloads are written in
  order. Working memory is pooled inside the library and released by `mlcodec.trim()` (called
  automatically after every save and load).
- Self-test: a known-answer check of the checksum and a damaged-input mode
  (`fdl4 W target ref threads reps level trials`).
- Tests: every size from 1 to 40 and around 2^20 at every profile, width and mode; the coded bytes do
  not depend on the thread count; a reference with the right shape but other values is refused in all
  three formats; byte flips must raise or return exactly the original data.

### Changed
- Package version 0.2.6 → 0.2.7. `SPEC.md`, `README.md`, `PERFORMANCE.md` and `benchmarks/README.md`
  updated; the `SHORT8` / `READ8` sections are marked as withdrawn.
- New files no longer carry `digest` for coded payloads or `ref_digest`; readers verify them when an
  older file has them. A file without `ref_digest` is no longer an error.

### Verified (public GitHub runners, rounds 15, 16 and 18; reports in `benchmarks/results/server-0.2.7/`)
- Address + undefined-behaviour sanitizers, Linux x86-64 and aarch64: 21,800 damaged inputs per system
  in round 15 and 9,000 in round 16; no report, no silently wrong result, identical counts on both.
- Thread sanitizer: round 15 reported one race, the shared error flag written by several threads on
  damaged input; it is atomic now. Round 16: 12 runs (4 threads, 5 blocks, encode, decode, 150 damaged
  inputs each) on each Linux system, no report.
- The coded bytes of three generated cases have the same hash on Linux x86-64, Linux aarch64, macOS
  arm64, Windows x86-64 and the development laptop (clang 18, 20 and 21, Apple clang 21, zig), and at
  1 and 4 threads.
- `pip install .` from source and all six test files pass on the four systems (129 robustness checks
  with torch, 122 without).
- Cost of the checks against the unchecked round-12 source, one thread, decode MB/s: fp32 delta
  997 → 953 (EPYC 7763) and 1205 → 1131 (Neoverse-N2); fp32 single 2132 → 2006 and 1778 → 1637;
  16-bit turbo delta 921 → 839 and 921 → 779. Encode loses 2–5%.
- Against ZipNN 0.5.4, EPYC 7763, 4 threads, encode / decode MB/s, separate files per data set:
  fp32 delta 895 / 2054 vs 368 / 721; fp32 single 1600 / 4067 vs 754 / 4002; 16-bit turbo delta
  767 / 1838 vs 420 / 901; 16-bit turbo single 1041 / 4147 vs 2149 / 5842.
- Whole checkpoints through the module, ZipNN called once per tensor, EPYC 7763 (round 15) and Xeon
  8370C (round 18), 4 threads, in memory:
  - Pythia-70m (76 tensors), single 893 / 2070 vs 878 / 3202 (41.9% vs 42.2%); against the previous
    step 579 / 1009 vs 480 / 806 (30.3% vs 35.1%).
  - SmolLM2-360M-Instruct, bfloat16 (290 tensors), single 630 / 1737 vs 1863 / 4383 (66.6% vs 67.2%);
    against its base 334 / 797 vs 1210 / 1752 (45.2% vs 54.4%).
  - The same model at the turbo profile: single 627 / 2571 vs 1394 / 4472 (67.2% vs 67.2%); against
    its base 448 / 1408 vs 839 / 1341, but 57.8% vs 54.4%. Turbo is the wrong profile for a fine-tune
    against its base.
- Laptop, Sofi's world-model checkpoint (448 float32 tensors, 49.8 MB, every tensor smaller than one
  block), in memory, 12 threads: 205 / 436 MB/s before, 885 / 1636 after (single); 166 / 428 before,
  871 / 1959 after (against the previous epoch).

### Known gaps
- 16-bit models: ZipNN is 2.2–3.6x faster through the module on bfloat16 data; mlcodec is 1–17%
  smaller. Not closed.
- The checksum does not authenticate a file. Do not treat it as protection against deliberate tampering.
- The streaming container (`FDL4STRM`) still hashes with BLAKE2b in Python and codes one block at a
  time on one thread.
- One local run of the damaged-input test printed no result line; 60 repeats and all sanitizer runs
  were clean. Unexplained.
- Nothing was measured on more than 4 server threads, on a GPU, or with real FSDP / DeepSpeed.

### Not changed
- `FDLS0001`, `FDLT0001`, `FDLT2CKP` and `FDL4STRM` wrapper layouts; the three profiles' block coding.

## 0.2.6 — 2026-11-24

### Added
- Resharded state helpers in `mlcodec.hooks`: `save_resharded_state()` / `load_resharded_state()`
  use PyTorch's official `torch.distributed.checkpoint.state_dict` API so model and optimizer state
  use canonical fully qualified names and a reader may use a different parallel layout. Delta coding
  against a previous mlcodec file and payload digests work as usual.
- `save_deepspeed_resharded_model()` / `load_deepspeed_resharded_model()` use DeepSpeed's official
  `get_fp32_state_dict_from_zero_checkpoint` to recover ZeRO-1/2/3 FP32 master weights and write them
  with mlcodec. They do not preserve optimizer moments, scheduler state or DeepSpeed metadata.
- The four helpers are exported from `mlcodec` as well as `mlcodec.hooks`.

### Fixed
- An explicit `map_location` promoted 0-D tensors to shape `(1,)` because `np.ascontiguousarray`
  was used when converting numpy leaves to torch. Adam's `step` now round trips through
  `torch_load(..., map_location=...)` and the resharded loader with its original scalar shape.
- The same 0-D promotion was fixed for `Bf16Array` leaves converted by `integrations._as_torch_tree`.

### Changed
- Package version 0.2.5 → 0.2.6 (`mlcodec.__version__`, `pyproject.toml`, docs).
- `README.md` documents the resharded-state and DeepSpeed helpers; `SPEC.md` narrows the open item
  to native writer replacement, arbitrary DeepSpeed optimizer shards and GPU/FSDP validation.
- Resharded saves are rank-0-only when `full_state_dict=True` and `cpu_offload=True`; other ranks
  return `(0, 0)` instead of racing to write empty files. Broadcast loads keep a real state mapping
  on every rank because DCP treats an empty model dict as optimizer-only.
- `tests/test_hooks.py` now checks a CPU model + optimizer resharded round trip, including delta
  coding and simulated rank-0 gating, and duck-types the DeepSpeed converter without installing it.
- `tests/test_torch_ckpt.py` and `tests/test_integrations.py` now check that float32 and bfloat16
  scalar tensors keep shape `()` with and without `map_location`, including `_as_torch_tree`.
- New `tests/test_distributed_resharded.py` exercises real gloo collectives with two DDP writers,
  a one-rank plain reader and a two-rank broadcast reader.

### Verified
- All direct test files pass locally: `test_roundtrip.py`, `test_torch_ckpt.py`,
  `test_integrations.py`, `test_robustness.py` (126 PASS), `test_streaming.py` (30 checks),
  `test_hooks.py` and `test_distributed_resharded.py`.
- `python tests/test_distributed_resharded.py` passes on CPU gloo (`USE_LIBUV=0` is required by
  this local torch build). Two DDP ranks write; only rank 0 produces a file; one plain rank restores
  model and optimizer exactly; two ranks restore through `broadcast_from_rank0=True`.
- DCP normalises tuple-valued optimizer fields such as `betas` to lists on restore, so tests compare
  their values rather than the container type.
- CPU FSDP full-state dicts fail inside this torch build (`setStorage ... storage of size 0`), and
  its DCP broadcast path leaves DDP canonical keys alongside prefixed keys; the distributed test
  therefore uses DDP writers and plain readers. No GPU/NCCL or real DeepSpeed validation was possible.

### Not changed
- File formats, fdl4 bitstream, payload/reference digests, CLI, random-access index and streaming
  container.
- Lightning and Hugging Face callbacks still add an mlcodec copy rather than replacing trainer
  writers.

## 0.2.5 — 2026-11-24

### Added
- Decoder-only `SHORT8` fast path for 16-bit single decode: when all effective Huffman codes fit
  in 8 bits, `read_codes` uses a direct 256-entry table lookup. Delta decode remains on the shipped
  path because its A/B showed no reliable gain. Default `SHORT8=1`; `-DSHORT8=0` keeps the old path.
- `benchmarks/run_decode_ab.py --switch SHORT8` and reports
  `benchmarks/results/short8-ab-single.json` / `short8-ab-delta.json`. The harness now passes the
  requested thread count to the C self-test instead of stringifying the whole list.

### Changed
- Package version 0.2.4 → 0.2.5 (`mlcodec.__version__`, `pyproject.toml`, docs).
- `PERFORMANCE.md` records the accepted A/B, GCC's existing `wr16` vectorisation and the
  multithreaded encoder block-order caveat.

### Verified
- 1-thread A/B on 70 M float16 values, 7 launches x 20 reps, interleaved: `bytes`, `pct` and
  `code_hash` identical between `SHORT8=0/1`, every run `BIT-EXACT`. Single decode median improved
  2375 -> 2563 MB/s (0.842 -> 0.780 ns/value), best 2567 -> 2662 MB/s. Delta decode code was
  identical.
- Width 16/32 x level 0/1/2 x single/delta code-hash matrix at 1 thread: all `SHORT8=0/1` pairs
  identical.
- Rebuilt `fdl4.dll` with zig and re-ran direct tests: `test_roundtrip.py`, `test_torch_ckpt.py`,
  `test_integrations.py`, `test_robustness.py` (126 PASS), `test_streaming.py` (30 checks) and
  `test_hooks.py`.

### Not changed
- Encoder, fdl4 bitstream, file formats, digests, CLI, random-access index and streaming container.
- 4-thread `code_hash` can still vary because block payloads are written in completion order; decode
  remains bit-exact. This does not affect 1-thread byte-identity checks; canonicalising block order
  is a separate encoder task.

## 0.2.4 — 2026-11-24

### Added
- `mlcodec.hooks` with duck-typed `LightningMLCodecCallback`, `HuggingFaceMLCodecCallback`,
  `save_fsdp_model()` and `load_fsdp_model()`. Heavy framework modules are imported lazily, and the
  callbacks write additional mlcodec files rather than replacing native trainers.
- Callback path control: `path_fn(trainer, module, checkpoint)` for Lightning and
  `path_fn(args, state)` for Hugging Face. The Hugging Face default writes
  `checkpoint-<step>/model.fdls` under `args.output_dir`, avoiding one-file overwrites.
- Successive Hugging Face saves update the delta reference from the state just written by default;
  `update_base=False` keeps one fixed base. Lightning saves already used an in-memory previous state.
- `tests/test_hooks.py`: fixed and dynamic paths, delta-write size comparison, opt-in Lightning
  restore, invalid inputs, Hugging Face default step directories and fixed/update base behaviour.
  It uses torch when available but needs no Lightning or Transformers installation.
- `run_checkpoint_benchmark.py --pt-pair TARGET[=BASE]`: loads local `.pt` checkpoints with
  `torch.load(..., weights_only=True)`, compares mlcodec delta coding across checkpoint spacings, and
  generates Adam-like optimizer states from the same model.

### Changed
- Package version 0.2.3 → 0.2.4 (`mlcodec.__version__`, `pyproject.toml`, docs).
- `README.md` documents the hook adapters; `SPEC.md` narrows the open framework item to full native
  integration and resharded optimizer state.
- Checkpoint benchmark: fixed the ZipNN adapter to use `zipnn.ZipNN(...)` rather than module-level
  functions, isolated byte-codec inputs because ZipNN 0.5.4 mutates them, and added one untimed
  warmup per codec. Both changes are reported in each JSON row's `notes`.

### Verified
- `python tests/test_hooks.py` passes, including torch state-dict save/load paths on CPU.
- Direct tests were re-run sequentially after these changes: `test_roundtrip.py`,
  `test_torch_ckpt.py`, `test_integrations.py`, `test_robustness.py`, `test_streaming.py` and
  `test_hooks.py`.
- `benchmarks/results/checkpoints-pt-multi.json`: clean Linux container, four real `.pt` checkpoints
  from two model families, spacings 1/5/8 epochs, 3 repetitions, all mlcodec/zstd/ZipNN rows and
  generated optimizer cases bit-exact. Delta sizes: mlcodec 75.6–83.5%, zstd 91.9–92.6%, ZipNN
  82.8–83.4%; generated optimizer single 93.6–94.1%, delta 71.5–71.8%.

### Not changed
- File formats, digests, fdl4 bitstream, CLI, random-access index and streaming container.
- No framework package was installed or vendored; FSDP helpers were not exercised in a distributed
  process locally.

## 0.2.3 — 2026-11-24

### Added
- `map_location` on `torch_load()` and `load_tensor()`. `None` keeps the previous CPU result; an
  explicit torch device returns torch tensors moved there. Saving from GPU tensors already worked by
  moving them to CPU for coding.
- `map_location` on `load_pretrained()` and `load_lightning_checkpoint()`; these adapters no longer
  reject non-CPU placement. `model.load_state_dict` still copies into the parameters wherever the
  model already lives.
- Tests for explicit CPU placement in `test_torch_ckpt.py` and `test_integrations.py`, including
  bfloat16 dtype, random access and invalid device handling.

### Changed
- Package version 0.2.2 → 0.2.3 (`mlcodec.__version__`, `pyproject.toml`, docs).
- `README.md` and `SPEC.md` describe the new load behaviour and keep the no-native-hook limitation.

### Verified
- `python tests/test_torch_ckpt.py` and `python tests/test_integrations.py` pass with the new
  `map_location` tests.
- CPU-only local environment: non-CPU device placement is implemented but cannot be exercised here.

### Not changed
- File formats, digests, fdl4 bitstream and save-side tensor encoding.

## 0.2.2 — 2026-11-24

### Added
- `stream_compress`, `stream_decompress` and `stream_info`: raw single-tensor files can be coded and
  restored one independent block at a time, so tensor size is no longer limited by RAM.
- New `FDL4STRM` version-1 container (draft): 48-byte header and 48-byte index entry per block.
  Each entry stores offset, length, value count, a BLAKE2b-128 digest of the coded payload and a
  BLAKE2b-128 digest of the raw reference block. Corrupted blocks and wrong references are rejected
  before the C decoder is called.
- CLI: `mlcodec stream-compress FILE OUT --dtype ... --shape ... [--ref ...] [--block-values N]`,
  `mlcodec stream-decompress FILE OUT [--ref ...]`, and `FDL4STRM` support in `mlcodec info`.
- `tests/test_streaming.py`: float32/float16/bfloat16 round trips, multi-block and delta streams,
  comparison of streaming payloads with the in-memory encoder, metadata, and rejection of wrong
  dtype/shape, bad paths, truncated files, corrupt index/payload/digest/reference and plain fdl4 files.

### Changed
- Package version 0.2.1 → 0.2.2 (`mlcodec.__version__`, `pyproject.toml`, `README.md`, `SPEC.md`,
  `PERFORMANCE.md`).
- `SPEC.md` now documents `FDL4STRM` and removes streaming decode from the open-items list.
- `README.md` documents the streaming Python API and CLI; the roadmap no longer lists large-tensor
  streaming as missing.
- `PERFORMANCE.md` marks the 8-state `read_codes` experiment as tested and rejected.

### Verified
- `python tests/test_streaming.py` — 30 PASS, 0 failures (all direct-run checks).
- Direct tests were re-run sequentially after the streaming work: `test_roundtrip.py`,
  `test_torch_ckpt.py`, `test_integrations.py`, `test_robustness.py` (126 PASS) and `test_streaming.py`.
- CLI smoke test: `stream-compress` → `info` → `stream-decompress` restored the raw file byte for byte.

### Not changed
- Default `fdl4` decode path, bitstream and file magics of `FDLS0001`, `FDLT0001` and `FDLT2CKP`.
- `FDL4STRM` reuses ordinary fdl4 block payloads; it does not alter the fdl4 bitstream itself.

## 0.2.1 — 2026-11-24

### Added
- 16-byte BLAKE2b digest for every tensor payload in `FDLS0001`, `FDLT0001` and `FDLT2CKP`.
  A flipped or corrupted byte now raises `ValueError` before the fdl4 decoder is called.
- `tests/test_robustness.py` now flips bytes at four positions in both coded and raw payloads for all
  three file formats, and checks that files written before digests existed still load.
- `benchmarks/Dockerfile`: clean Linux x86-64 runner with gcc, CPU-only torch and a locally built
  ZipNN wheel, so a real ZipNN comparison can be run without publishing anything.
- `benchmarks/run_decode_ab.py`: interleaved A/B runner for the decoder-only `READ8` experiment.
  It compiles variants from one source, checks `BIT-EXACT` and compares compressed bytes with a
  `code_hash` printed by the self-test.
- `-DREAD8=0/1/2` source switch in `src_c/fdl4.c`/`fdl4_tpl.h` for the 8-state decode experiment.
  Default remains `0`, so the shipped decoder and bitstream are unchanged.

### Changed
- Package version 0.2.0 → 0.2.1 (`mlcodec.__version__`, `pyproject.toml`, docs).
- The `digest` footer field is additive and backwards compatible; older files without it remain readable.
- `benchmarks/run_benchmark.py` now gives every codec its own input buffers. ZipNN 0.5.4 writes into the
  bytes object passed to `compress`, which previously made later exactness checks meaningless.
- The bf16 synthetic row now decodes as real `bfloat16` and compares its `int16` bit view, instead of
  allocating an `int16` output that did not exercise the 16-bit decode path.

### Fixed
- ZipNN benchmark rows now stay bit-exact across repetitions; private fresh input buffers are prepared
  outside the timed region and handed out per call.

### Verified
- `python tests/test_robustness.py` — 126 PASS, 0 BUG/FAIL, 0 WARN.
- `python tests/test_roundtrip.py` — all tests passed.
- `python tests/test_torch_ckpt.py` — torch checkpoint tests passed.
- `python tests/test_integrations.py` — integrations tests passed.
- Clean Docker/ZipNN smoke benchmark (`--scale 0.1`, 3 repetitions, all five synthetic cases, all rows
  `exact=true`): `benchmarks/results/docker-zipnn.json`. Same five cases on the host without ZipNN:
  `benchmarks/results/host-after-fixes.json`.
- `READ8` A/B on `t16.bin` (`benchmarks/results/decode-ab.json`): all variants `BIT-EXACT` with identical
  compressed bytes and `code_hash`. Eight states were a regression, so `READ8=0` was kept.
- A fresh shared library compiled from the modified C source still passed `test_roundtrip.py` and
  `test_robustness.py` (126 PASS) in the clean Docker runner.

### Not changed
- Default `fdl4` decode path and bitstream; only self-test output and a compile-time A/B switch were added.
- File magics and the meaning of existing footer fields.

## 0.2.0 — 2026-11-24

### Added
- `torch_save`, `torch_load` and `TorchCheckpointWriter`: full training checkpoints with model weights, optimizer/scheduler state, step counters and arbitrary JSON/picklable Python metadata. Tensor leaves are coded; other values survive the round trip.
- New `FDLT2CKP` version-2 file wrapper: JSON metadata by default (explicit pickle for trusted files), tensor payloads, JSON footer, footer length. No change to the `fdl4` bitstream.
- 16-byte BLAKE2b digest of each reference tensor. Loading a delta file with a missing or wrong `prev` now fails with a clear error instead of decoding garbage.
- Safe metadata default: `torch_save`/`torch_load` use JSON unless `allow_pickle=True` is given; `info` never unpickles.
- `mlcodec info` CLI command. Reads only the footer and reports format, tensor count, delta count and raw/coded sizes for `FDLT2CKP`, `FDLT0001` and `FDLS0001`.
- Random access for full checkpoints: `list_tensors()` and `load_tensor()` read only the selected tensor payload, with tuple or dotted paths. CLI: `mlcodec tensors FILE` and `mlcodec tensor FILE --path ...`.
- `SPEC.md`: draft external format specification covering all three formats, footer layout, object model, error behaviour and compatibility rules.
- `mlcodec/integrations.py`: lazy framework adapters for `save_pretrained`/`load_pretrained`, safetensors model save/load, Lightning-style checkpoint dicts, and generic sharded-directory compression with a size/checksum manifest. No heavy dependency is imported at module import time.
- Optional dependency groups in `pyproject.toml`: `torch`, `safetensors`, `lightning`, `bench`, `all`.
- `tests/test_torch_ckpt.py`: nested object round trip, delta round trip, single vs delta size check, wrong/missing reference checks, writer chain, `info`, random access, and optional PyTorch float32/bfloat16 tensors.
- `tests/test_integrations.py`: round trips for the pretrained, safetensors and Lightning-style adapters plus the sharded-directory adapter.
- `tests/test_robustness.py`: direct-run/pytest-compatible failure-mode suite (wrong magic, truncation, empty/scalar tensors, wrong dtype/shape/prev, pickle policy, digest corruption, nested optimizer-like objects, 24 MB shard, aliasing, CLI info).
- `PERFORMANCE.md`: analysis of the 16-bit single-decode gap, ranked format-neutral fixes and a verification protocol.
- `benchmarks/run_benchmark.py` and `benchmarks/README.md`: offline synthetic benchmark harness with interleaved A/B repetitions, bit-exact checks, environment capture, JSON reports, and optional zstd/ZipNN adapters with placeholders for OpenZL and FM-Delta/ULPack.
- `benchmarks/run_checkpoint_benchmark.py`: real safetensors/delta benchmark plus generated Adam-like optimizer-state cases, with SHA-256 verification and JSON reports.
- `README.md`, `SPEC.md`, `PERFORMANCE.md`, `benchmarks/README.md` and this changelog.

### Changed
- Package version 0.1.0 → 0.2.0.
- `mlcodec.__version__` now 0.2.0.

### Fixed
- Fuzz-found native crash: `decompress` now validates the fdl4 header width, value count, block size and minimum payload length before calling C. Wrong dtype/shape can no longer reach the decoder with a mismatched output buffer.
- Fuzz-found silent corruption: all three formats now validate footer length and the contiguous tensor layout against the footer position. Mid-file cuts and truncated payloads raise clear `ValueError`s instead of returning wrong bytes or causing access violations.
- Short reads are checked explicitly in `load_state`, `st._decode_tensors`, `torch_load` and `load_tensor`.
- 0-d scalar tensors keep their shape `()` in `save_state` and `torch_save`/`torch_load` (`np.ascontiguousarray` used to promote them to `(1,)`).
- Missing or wrong delta references and missing `ref_digest` now raise clear `ValueError`s instead of bare `KeyError`s.

### Verified
- `python tests/test_roundtrip.py` — all tests passed.
- `python tests/test_torch_ckpt.py` — torch checkpoint tests passed.
- `python tests/test_integrations.py` — framework adapters passed.
- `python tests/test_robustness.py` — 101 PASS, 0 BUG/FAIL, 0 WARN.

### Not changed
- `fdl4` C library and bitstream.
- `FDLS0001` and `FDLT0001` file formats.

## 0.1.0 — 2026-11-24

- Initial local package: `fdl4` C library, fast/compact profiles, tensor/state/safetensors APIs,
  `mlcodec` CLI, Windows wheel build, round-trip tests.
- Measured against ZipNN on public x86 and ARM runners; exact decoding on all tested fingerprints.
- Not published, not in Git, licence and name undecided.
