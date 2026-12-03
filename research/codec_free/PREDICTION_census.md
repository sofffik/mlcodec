# Census of the most-downloaded GGUF repositories: how many files are exact derivations, build unknown

Asked for by Sofi on 2026-12-03 ("da zapuskaj, podlinnost' eto kruto"). Design and the first prediction are in
VERIFIER_evaluation.md section 5 (written before the list was looked at): exact on the sample 30-50 % of the files
whose upstream is reachable; exact or >= 99.9 %: 45-65 %; upstream not reachable or gated: 15-30 % of repositories.

## The sample, looked at before the run (census_list.py, 11:13; census_repos.json)
200 repositories by downloads (10.2 M .. 0.43 M). Created in 2026: 168, 2025: 23, 2024: 8, 2023: 1.
Authors: unsloth 38, handy-computer 11, mradermacher 10, Qwen 7, ornith-ai 6, turintech 6, DavidAU 6, HauhauCS 6,
ggml-org 6, ISTA-DASLab 5, Serveurperso 5, AtomicChat 5, huihui-ai 4, prism-ml 4, others 81.
A base model on the card: 181 (relation "quantized" 172). Kinds: image-text-to-text 67, text-generation 53, none 35,
speech recognition 12, text-to-speech 7, text-to-image 7, image-to-image 4, video 3.
What this changes: my first prediction imagined 2023-2024 files of two or three known uploaders. The sample is
this year's files, a fifth of them unsloth's (whose files leave 0.1-2 % of blocks unexplained), a third not text
models at all (speech, image: other tools write those GGUF files), many authors whose build was never met.

## Second prediction (written 11:13 after the list, before any run; the first one stays on record)
Of the files whose upstream is reachable and whose tensors pair:
- exact on the sample under one build: 15-30 %;
- exact or >= 99.9 %: 25-45 %; partly (>= 90 %): another 20-35 % (unsloth mostly here or in "near");
- not derived (< 90 %) or tensors not paired: 25-45 % (fine-tunes whose card names the base, other tools, QAT files).
Repositories with no reachable float upstream (none on the card, gated, no safetensors): 25-40 %.
Chat template (described, not judged): equal to the upstream one in 50-75 % of the files that have both.
Controls, run first on the laptop: bartowski/Qwen2.5-0.5B-Instruct-GGUF and
mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF must come out exact or near (whole-repository runs of the night
restored them byte for byte). If a control fails, the census code is wrong, not the files.

## What a row means
A sample (whole rows from the middle of up to 8 tensors a file, about 2^18 weights each) can show that a file is NOT
an exact derivation; it cannot prove that it is. "Exact on the sample" = a candidate for a full check.
The census names no file as tampered: a file that does not derive is, by far most likely, a file made from other
weights or by another tool.

## Controls and smoke runs (2026-12-03 11:20-11:47)
- Positive controls on the laptop: bartowski/Qwen2.5-0.5B-Instruct-GGUF (Q4_K_M: 30,126 of 30,126 sampled blocks,
  IQ3_M: 26,542 of 26,542) and mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF (the same counts): "exact on the
  sample" under one build, template equal, 0 bytes after the last tensor. As predicted.
- Negative control: the mradermacher file against the WRONG weights (Qwen2.5-0.5B-Instruct instead of the Coder
  model): "no tensor paired with the upstream", 0 blocks. As it must.
- A defect of mine the first control exposed: "exact under one build" came out 99.8 % although every block was exact.
  The count credited a build only for tensors that have a result under that very build; Q8_0 tensors (no search, no
  build) and tensors whose values pass fp16 unchanged counted for none. Fixed: such results count for every build.
- First runner smoke (run 47076867214): the step was killed after 8 minutes (exit 143), nothing kept. Cause NOT
  isolated; two suspects removed at once: the gguf library's reader on a partly fetched file, and requests whose
  answer was read whole into memory. Now: answers are streamed and cut at the bytes asked for, the header is read by
  a bounded reader of our own, the job sets its own memory limit, a "started" record is written before each
  repository, and the branch's workflow uploads what exists after a failed step.
- Second runner smoke (run 47079011526, 4 repositories in 1 minute, 0.2 GB): passed. unsloth/gemma-4-E2B-it Q4_K_M
  4,992 of 5,083 blocks (98.2 %), its template differs from the upstream one (similarity 0.99); InternScience Sage
  3,072 of 3,072 on the paired tensors; one repository with no safetensors upstream; one audio repository not paired.
- Full run started 11:47: run 47079501906, 8 jobs.

## Outcome (run 47079501906, 2026-12-03 11:47-11:55; census_results/*.jsonl; census_summary.py)
8 jobs, 8 minutes of wall clock, 43 machine-minutes, 6.5 GB fetched. 200 repositories, 264 files (199 K-type, 65
codebook-type), 2 repositories with no GGUF file to choose.
- Float upstream found: 160 of 200 repositories (80 %). Without: no base model on the card 18, base named but no
  safetensors or not reachable 15, gated 7. (Predicted 25-40 % without: it is 20 %, better.)
- Importance-matrix file shipped: 35 of 200 repositories.
- Files whose tensors paired with the upstream (198):
  | outcome on the sample | files | share |
  |---|---|---|
  | every sampled block exact, one build, every chosen tensor paired | 33 | 17 % |
  | every block of the paired tensors exact, some chosen tensors not paired | 37 | 19 % |
  | near (>= 99.9 % of blocks) | 3 | 2 % |
  | partly (>= 90 %; median 98.4 %) | 36 | 18 % |
  | not derived (< 90 %; median 26 %, 24 files below 5 %) | 89 | 45 % |
  Others: no upstream 41 files, no tensor paired 14, no quantised matrix of a known type 7, header not readable 4
  (image / video models written by other tools).
- First prediction (exact 30-50 %): FAILED. Second (15-30 %, written after the list was looked at): holds at its
  lower edge, 15 % of the 221 files whose upstream was found, 17 % of the 198 with paired tensors. "Exact or
  >= 99.9 %: 25-45 %": 18 % strictly (FAILED), 37 % when the partly-paired exact files are counted. "Partly 20-35 %":
  18 %. "Not derived or not paired 25-45 %": 47 % of the 221. Template equal 50-75 %: 48 % (85 of the 178 files
  where both exist; 93 differ).
- WHY files do not derive (breakdown by the header key quantize.imatrix.file and by what the repository ships):
  | | files | exact (all / paired tensors) | near | partly | not derived |
  |---|---|---|---|---|---|
  | file names a matrix, the repository ships none | 44 | 0 / 5 | 0 | 0 | 39 |
  | file names a matrix, the repository ships one | 55 | 8 / 3 | 0 | 29 | 15 |
  | file names no matrix | 94 | 25 / 26 | 3 | 7 | 33 |
  | (matrix shipped, file names none) | 5 | 0 / 3 | 0 | 0 | 2 |
  So 39 of the 89 not-derived files were made with a matrix nobody published: no method can re-derive them. With
  the matrix at hand most files are "partly" (unsloth: 23 partly, 22 not derived, 6 exact of its 60 files - the
  unexplained blocks of STATUS.md, now seen at scale). Files that name no matrix: 51 of 94 (54 %) exact on what
  paired (54, 57 %, with the 3 near ones); 33 not derived, cause NOT measured (other weights than the card's base, another tool, a quantiser version
  or build never met).
- A check on the pairing: Q8_0 tensors (no search, no matrix) are fully exact in 96-97 % where no matrix is in
  play. So the float weights are the right ones nearly always; what fails is the K-type and codebook search.
- Builds: 66 of the 70 exact files derive with NO fused arithmetic, 4 with the second gcc mask. This year's files are
  mostly unfused; the fused-site search matters for the 2024 files.
- Bytes after the last tensor: 0 of 264 files have more than the alignment. Nothing appended to any popular file.
- Template: equal 85, differs 93, file has none 60, upstream has none 26. A different template is the usual case
  among popular repositories, so by itself it is no sign of anything.

What it decides (the rule written in VERIFIER_evaluation.md: above 50 % strong, below 20 % weak): 17 % strict, 37 %
lenient - between, nearer the weak end. The largest limit is not the method: matrix-made files need the matrix
file, and only 35 of 200 repositories publish it. The second is ours: unsloth's files (45 of its 60 neither exact
nor absent). The third is unexplained (33 static files). A sample is not a verdict; no file is called tampered.

## Second pass with the tie rule (written 13:31, before the run)
Change: for each sampled tensor that is at least 80 % exact, the missed blocks are tried again with the float changed by
1e-6 relative (8 fixed seeds) under the build found for that tensor; 5 exact blocks with one bit flipped go through
the same test as a control. derive_exact.tie_pass.
Predictions: (1) the "partly (90-99.9 %)" group (36 files, unsloth 23 of them) moves to >= 99.9 % with ties in 25-33
of its files; (2) "exact on the sample" rises from 33 to 50-65 files (17 % -> 25-33 % of 198); (3) the "not derived"
group (89) hardly moves (< 5 files), since the pass only runs on tensors at >= 80 %; (4) tampered blocks accepted:
0 of all tried (some hundreds). If (4) fails even once, the rule is not safe and the verdict stays strict.
Laptop check before the run (unsloth/gemma-4-E2B-it-GGUF, 13:42): Q4_K_M 4,992 exact + 77 ties of 5,083 sampled
blocks (98.2 -> 99.72 %), UD-IQ3_XXS 4,983 + 58 (98.0 -> 99.17 %); tampered blocks accepted 0 of 15 in each file.
Ties explain most of the misses, not all (14 and 42 blocks left).

## OUTCOME of the second pass (run 47098522335, 13:42-13:52; census_results_tie/)
263 files with paired tensors as in pass 1 (strict counts identical in 263 of 263: the pass is reproducible).
| outcome | strict | with ties |
|---|---|---|
| exact, every chosen tensor paired | 33 (16.8 %) | 34 (17.3 %) |
| exact on the paired tensors | 37 | 37 |
| near (>= 99.9 %) | 3 | 11 |
| partly (90-99.9 %) | 36 | 27 |
| not derived (< 90 %) | 88 | 88 |
Tie pass: 2,148 blocks explained as ties; tampered blocks accepted 0 of 725.
Predictions: (1) 25-33 of the partly files to >= 99.9 %: FAILED, 9 moved. (2) exact 50-65 files: FAILED, 34.
(3) not-derived group unchanged: HELD. (4) 0 tampered accepted: HELD (0 of 725).
Post-mortem of (1)-(2): I generalised from the fixtures (where 1e-6 float noise reproduced 92-100 % of misses) to
unsloth's census files without checking which inputs their misses come from. Measured now: in unsloth's partly files
the tensors made WITHOUT the matrix are 100 % exact and those WITH it miss 2-8 % (Q4_K 96.5 %, Q6_K 97.8 %, IQ3_XXS
92.1 %); float noise closes about half of that gap (Q4_K 96.5 -> 98.6 %, Q6_K 97.8 -> 99.35 %), IQ3_XXS hardly
(92.1 -> 93.4 %). Their misses are in the matrix path, which float noise does not reach well; the fixtures' unsloth
blocks were a smaller, easier sample (1-2 % missed).
What changes in the finding: nothing in its headline (17 % strict, 17 % with ties); the tie rule is safe (0 of 725)
and moves only files already at 99 %.
