# SPEC: one benchmark script, `zn_job.py`

Write ONE Python file `zn_job.py` in this folder (and nothing else except, if you want, a tiny `selftest.py`).
Do not install anything, do not download anything, do not touch files outside this folder.

## Purpose
A single table comparing our codec `mlcodec` (profiles fast, compact, auto) with ZipNN on one machine in one job:
size, encode speed, decode speed, at 1 and 4 threads, for single files and for delta pairs, both "raw tensors"
(one call per tensor) and "whole model through the Python module". The script will run on a Linux x86-64 runner
(4 cores, 16 GB RAM, Python 3.12) where `numpy`, `torch` (CPU), `zipnn`, `psutil` and `mlcodec` are installed and
`curl` exists. It must also start on Windows with `--smoke` (see below) where zipnn is NOT installed.

## Reference code (read it; reuse its calls exactly)
`ref_module_speed.py` and `ref_fmd_job.py` in this folder are working scripts of the project. They show:
- how to read a `.safetensors` file into numpy arrays (BF16 tensors become `mlcodec.as_bf16(int16 array)`);
- `mlcodec._encode_stream(jobs, threads, level)` / `mlcodec._decode_stream(...)`: per-tensor coding in memory, jobs =
  `[(array, width 16 or 32, reference array or None)]`; level 0 = fast, 1 = compact, the string `"auto"` = auto;
- `mlcodec.save_state(path, dict, prev=dict_or_None, threads=, level=)` / `mlcodec.load_state(path, prev=, threads=)`:
  the whole model through the module (use a file under `/dev/shm` when that directory exists);
- how ZipNN is called: `ZipNN(bytearray_dtype="bfloat16"|"float16"|"float32", threads=th,
  delta_compressed_type="byte")`, `z.compress(bytearray(x.tobytes()), delta_second_data=bytearray(y.tobytes()))` for a
  delta and without `delta_second_data` (and without `delta_compressed_type`) for a single tensor, `z.decompress(c)` /
  `z.decompress(c, delta_second_data=bytearray(y.tobytes()))`; for bfloat16 data try dtype "bfloat16" then "float16"
  (function `zn` in ref_fmd_job.py);
- how `.bin` torch checkpoints are loaded with `torch.load(..., mmap=True, weights_only=True)` and how float tensors
  become bit-pattern arrays (function `bits`);
- how files are fetched with curl from `https://huggingface.co/<repo>/resolve/<revision>/<file>`.

## Data sets (downloaded by the job into the directory given by env `WORK`, default `/mnt/work`; each file deleted
as soon as it is no longer needed; a failed download prints `ZN SKIP <name>: download failed` and the job goes on)
| key | kind | files |
|---|---|---|
| bf16 | single, bfloat16 | `Qwen/Qwen2.5-0.5B` main `model.safetensors` |
| f16 | single, float16 | `ShadyAdham0/smol-sft-test` main `model.safetensors` |
| f32 | single, float32 | `openai-community/gpt2` main `model.safetensors` |
| f32as16 | single, float32 holding 16-bit values | `EleutherAI/pythia-70m` revision `step101000` `model.safetensors` |
| d-bf16 | delta, bfloat16 | target `HuggingFaceTB/SmolLM2-360M-Instruct`, reference `HuggingFaceTB/SmolLM2-360M`, both main `model.safetensors` |
| d-pythia | delta, float32 holding 16-bit values | target `EleutherAI/pythia-70m` `step101000`, reference `step100000`, `model.safetensors` |
| d-pythia16 | delta, the same pair cast to float16 (`.astype(np.float16)`) | same files |
| d-mberts | delta, float32 | target `google/multiberts-seed_0-step_100k`, reference `google/multiberts-seed_0-step_80k`, main `pytorch_model.bin` |
| d-bloom | delta, bfloat16, large | `bigscience/bloom-intermediate`, file `pytorch_model_00036-of-00072.bin`, target revision for step 90000, reference revision for step 80000. Revision names must be looked up as `ref_fmd_job.py` does (the `/api/models/<repo>/refs` call and its regular expression). Run this one LAST and only if at least 5 GB of memory is free after loading (psutil); print peak memory after it. |
For a delta only tensors present in both files with the same shape and dtype are used (for d-pythia16 after the cast).
Tensors that are not float16 / bfloat16 / float32 are ignored. Print for each data set: number of tensors, MB, dtype.

## What is measured, for every data set
Two modes:
1. `tensors`: one call per tensor, in memory. Ours through `_encode_stream` / `_decode_stream` (one job per tensor as
   in ref_module_speed.py, which passes the whole list - keep that), ZipNN with one `compress` / `decompress` call per
   tensor. Time for ZipNN must NOT include building the bytearrays: build `bytearray(x.tobytes())` for all tensors
   before starting the clock (and fresh copies for each repetition if ZipNN modifies its input - check by comparing).
2. `module`: the whole model through `mlcodec.save_state` / `mlcodec.load_state` (file on `/dev/shm`); ZipNN has no
   such call, so for ZipNN this mode repeats the `tensors` figures and says so in the line.
Coders: `mlcodec fast` (level 0), `mlcodec compact` (level 1), `mlcodec auto` (level "auto"), `ZipNN`.
Threads: 1 and 4 (pass to both libraries). Each timing is the best of 3 repetitions. For d-bloom: best of 1, and
skip `mlcodec auto` and the `module` mode.
Every decode is compared with the input bytes; a mismatch prints `ZN ERROR ...` and that row is not reported.

## Output (exactly these line shapes; nothing longer than 300 characters; flush after each line)
- first line: `ZN machine | <cpu model from lscpu or platform> | <cores> cores | python <v> | numpy <v> | mlcodec <v> | zipnn <v or "absent">`
- one line per measurement:
  `ZN row | <data key> | <mode> | <threads> thr | <coder> | <size as % of raw, 2 decimals> % | enc <MB/s, integer> | dec <MB/s, integer>`
- after the four coders of one (data, mode, threads) one verdict line per mlcodec profile:
  `ZN verdict | <data key> | <mode> | <threads> thr | <profile> vs ZipNN | size <ours-zipnn in points, signed, 2 decimals> | enc x<ours/zipnn, 2 decimals> | dec x<ours/zipnn, 2 decimals> | <WORD>`
  where WORD is `WIN` (ours smaller-or-equal and both speeds >= ZipNN's), `LOSS` (ZipNN smaller-or-equal AND faster
  in encode or in decode while we are not smaller), or `TRADE` (anything else), followed for TRADE by which side is
  smaller and which speed is behind.
- at the end: `ZN summary | rows <n> | WIN <n> | TRADE <n> | LOSS <n>` and one line listing every LOSS row key.
- MB/s = raw megabytes (1e6 bytes) of the data set divided by seconds.

## Command line
`python zn_job.py` runs everything. `python zn_job.py --only bf16,d-bf16` runs a subset. `python zn_job.py --smoke`
uses NO network: it builds two small synthetic models in memory (a dict of 6 tensors each, sizes from 1000 to
3,000,000 values, one bfloat16 pair, one float16 pair, one float32 pair; the second model = the first with small
changes) and runs the same code paths on them (keys `smoke-bf16`, `smoke-f16`, `smoke-f32` as singles and deltas).
If `zipnn` cannot be imported the ZipNN rows print `ZN row | ... | ZipNN | absent` and verdict lines are skipped;
the script must still finish with exit code 0. A time budget: env `BUDGET_MIN` (default 300); when less than 15
minutes are left no new data set is started and `ZN SKIP <name>: time budget` is printed. Any exception inside one
data set is caught, printed as `ZN ERROR <name>: <repr, 200 chars>` and the job continues.

## Checks you must do before finishing
- `python -m py_compile zn_job.py`
- `python zn_job.py --smoke` in this folder must run to the summary line on this Windows machine. To import mlcodec
  put `C:\tmp\finish-scratch\pkg_zn` first on `sys.path` when that folder exists (it holds a private copy of the
  package); on the runner the package is installed normally.
- Keep the script under 260 lines, plain functions, no classes needed, no external files.
