# mlcodec documentation

Technical documentation of the `mlcodec` working copy (author and copyright holder: Sofia Budman), written on
2026-12-02 from the code, not from the existing top-level documents. For the licence, see the repository's licence
file; these documents state none.

## Map

| Document | What it holds |
|---|---|
| [MATH.md](MATH.md) | The mathematics of every stage: problem, notation, the exact transform with `file:line`, a proof that it is lossless, the cost model, the limits. Fifteen sections, from the ordered-integer view of floats to the integer coder. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | How the pieces fit: data flow from a tensor, a file or a repository to bytes and back; the container formats and where each is specified; threads; memory; build and the determinism flags. |
| [API.md](API.md) | Every public Python function, class and command-line command and every exported C function: signature, arguments, return value, errors, a minimal example. |
| [RESULTS.md](RESULTS.md) | Every result the project claims, one row each: number, MEASURED or COMPUTED, data and machine, baseline, and the file that holds the raw evidence (with a mark for whether the number was found there). |
| [PRIOR_ART.md](PRIOR_ART.md) | Per mechanism: what is known elsewhere, and what the repository's own documents claim as new. Unverified claims are marked. |
| [DISCREPANCIES.md](DISCREPANCIES.md) | Where code and documents disagree, documents are out of date, comments do not match code, numbers conflict, or a claim has no evidence file. Also a few defects seen in the code. |
| [GLOSSARY.md](GLOSSARY.md) | Every project term in one or two plain sentences. |

## Reading order

**(a) A user of the package.**

1. The repository's top-level `README.md` for the quick start, keeping in mind the two examples that do not run
   as written (DISCREPANCIES.md 2.11).
2. [API.md](API.md): sections 1-5 for tensors, state dicts, checkpoints, safetensors files and streaming; then the
   section for the module you need (replay, rules, integers, versions, GGUF); section 12 for the command line.
3. [GLOSSARY.md](GLOSSARY.md) for any term.
4. [ARCHITECTURE.md](ARCHITECTURE.md) sections 4-5 if threads or memory matter to you.
5. [DISCREPANCIES.md](DISCREPANCIES.md) items 2.5, 2.7 and 0.4 before relying on integrity checks, on level 2, or
   on integer streams written on 2026-12-02 between 16:53 and 17:04.

**(b) Someone who must re-implement a decoder.**

1. The repository's `SPEC.md` for the byte layouts of `FDL4`, `FDLS0001`, `FDLT0001`, `FDLT2CKP`, `FDL4STRM`.
2. [ARCHITECTURE.md](ARCHITECTURE.md) section 3: which containers `SPEC.md` does not cover, with the source lines
   that define them.
3. [MATH.md](MATH.md) in this order: 1 (notation), 2 (ordered integers and narrowing), 3 (stream and block forms),
   7 (rANS: state range, decode recurrence, tables), 8 (prefix codes: canonical construction from lengths), 4
   (delta, single, mode 13, fast modes, planes), 5 (wrappers and passes), 9 (checksum).
4. Then per format: 10 (prediction records), 11 (replay recipes), 12 (rule streams), 13 (GGUF container, three
   passes), 14 (versions ladder), 15 (integer coder).
5. [API.md](API.md) section 13 for the C entry points and return codes.
6. [DISCREPANCIES.md](DISCREPANCIES.md) Part 2 for every place where `SPEC.md` and the code differ.

A decoder never needs MATH.md section 6 (profiles) or the encoder's cost estimates: one decoder reads every
profile.

**(c) A reviewer of the mathematics.**

1. [MATH.md](MATH.md) from the start; the header lists which formulas were re-derived numerically.
2. The statements that carry the correctness of the whole: Proposition 1 (section 2.2), the delta round trip
   (4.2), the rANS range invariant and inverse (7.2-7.3), package-merge optimality and what is only approximated
   (8.2-8.3), the determinism argument for predicted references (10.6) and for replay (11.4), the exactness of
   rule decoding (12.4) and of the GGUF rebuild (13.5), the wrap-around identity of the ladder (14.2), the
   invertibility of the integer predictors (15.3).
3. [DISCREPANCIES.md](DISCREPANCIES.md) items 2.5 (what the integrity guarantee does not cover), 2.9 (the paper's
   description of the base coder), 2.10, 3.2 (floating point in the `auto` comparison).
4. [RESULTS.md](RESULTS.md) with DISCREPANCIES.md Part 1 for which numbers the raw files support.
5. [PRIOR_ART.md](PRIOR_ART.md) section 5 before any statement of novelty.

## How this documentation was made, and its limits

- Every C and Python source file of the package was read in full; `ggufq_tables.h` (constant tables) and the
  test, benchmark and research scripts were not. `tests/`, the benchmarks and the builds were **not run**.
- Formulas were checked with short Python transcriptions (listed at the top of MATH.md) and a few behaviours with
  tiny inputs against the built libraries (level 0 versus level 2, single-bit flips, edge shapes of
  `mlcodec.rules`, a round trip through `mlcodec.ints`). Each such statement is marked "checked here".
- No literature search was made; PRIOR_ART.md attributes every external statement to the repository document
  that makes it.
- Numbers in RESULTS.md are copied from the repository's documents and raw files; none was measured for this
  documentation.
- **The repository changed during the writing.** Reading began at commit `876f9ae`; commit `abd076b` (16:53) added
  the integer coder to the build and to the package; commit `3f7391a` (17:04) replaced `src_c/fdli.c`. All
  `file:line` references were re-pointed to the state at 17:10 (HEAD `3f7391a`). DISCREPANCIES.md Part 0 gives
  the details. A further commit, `89f4ff4` (17:11), added only `research/codec_free/` (predictions and scripts for
  runs not yet made) and touches none of the files cited here; it is not otherwise covered.
- Mechanisms not fully documented: the transcription of ggml's scale searches in `src_c/ggufq.c` was read but not
  compared with ggml's source; the collision behaviour of the two checksums is not analysed anywhere; the
  integer coder's tests were not run by me.

## Revision of `src_c/fdli.c` documented

MATH.md section 15 and API.md sections 9a and 13.4 describe `src_c/fdli.c` as it stood at the end of the writing:
**23 403 bytes, last modified 2026-12-02 17:00:42, committed as `3f7391a`, stream format version 2**. An earlier
draft of 19 839 bytes (16:32) and the version of commit `abd076b` (20 625 bytes, stream version 1) are not what
is described.
