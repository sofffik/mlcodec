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
