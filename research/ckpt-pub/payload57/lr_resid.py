"""Round 57 test 2: idea "fine-tune = low-rank part + lossless residual". For each community fine-tune (cast to its
base's bfloat16, as served): per 2-D matrix, delta = ft - base (float32); share of delta energy (sum of squared singular
values) in the top 16 / 64 / 256. Model-level share = energy-weighted. Then, only where the model-level rank-64 share is
>= 50%: lossless size with reference = round_bf16(base + A @ B) (A = U_r S_r, B = V_r^T, both kept as bf16 and coded
with our coder), our delta mode against that reference, plus the factors' bytes; against the plain delta vs the base.
NOTE: a real decoder would need A @ B computed bit-identically everywhere (fixed-order matmul); not addressed here."""
import os, sys, json, time, glob
import numpy as np, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import mlcodec
torch.set_num_threads(os.cpu_count())
DL = "/tmp/dl2"
PAIRS = [("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"), ("Qwen/Qwen2.5-0.5B", "numind/NuExtract-1.5-tiny"),
         ("HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct"), ("HuggingFaceTB/SmolLM2-360M", "saheedniyi/YarnGPT2"),
         ("HuggingFaceTB/SmolLM2-360M", "ShadyAdham0/smol-sft-test"), ("HuggingFaceTB/SmolLM2-360M", "adiitya0929/SmolLM2-360M-WikiSQL-baseline"),
         ("HuggingFaceTB/SmolLM2-360M", "trantam31/smollm2-360m-e2-pilot-lr1e-5"), ("HuggingFaceTB/SmolLM2-360M", "trantam31/smollm2-360m-e2-pilot-lr1e-4"),
         ("HuggingFaceTB/SmolLM2-360M", "trantam31/smollm2-360m-e2-pilot-lr5e-5"), ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct")]
RANKS = (16, 64, 256); bases = {}
def bf(t): return mlcodec.as_bf16(t.contiguous().view(torch.int16).numpy())
def csize(x, ref=None): return len(mlcodec.compress(bf(x), ref=bf(ref) if ref is not None else None, level=1, threads=os.cpu_count()))
print("######## share of delta energy in the top-r singular values (energy-weighted over all 2-D matrices; median per matrix)")
for base, ft in PAIRS:
    if base not in bases: bases.clear(); bases[base] = load_file(hf_hub_download(base, "model.safetensors", cache_dir=DL))
    B = bases[base]; t0 = time.time()
    F = {k: v.to(torch.bfloat16) for k, v in load_file(hf_hub_download(ft, "model.safetensors", cache_dir=DL)).items()}
    tot = 0.0; top = {r: 0.0 for r in RANKS}; per = {r: [] for r in RANKS}; plain = 0; raw = 0; mats = []
    for k, w in F.items():
        if k not in B or B[k].shape != w.shape: continue
        raw += w.numel() * 2; plain += csize(w, B[k])
        if w.dim() != 2: continue
        d = w.float() - B[k].float(); e = float((d * d).sum())
        if e == 0: continue
        U, S, Vh = torch.linalg.svd(d, full_matrices=False); s2 = S * S; tot += e
        for r in RANKS: x = float(s2[:r].sum()); top[r] += x; per[r].append(x / e)
        mats.append((k, U[:, :256] * S[:256], Vh[:256]))
    share = {r: top[r] / tot for r in RANKS}
    print("  %-44s rank 16 %5.1f%%  64 %5.1f%%  256 %5.1f%%  (median per matrix %s)  plain delta vs base %.2f%% of 16-bit size  [%d matrices, %.0f s]" % (
        ft, 100 * share[16], 100 * share[64], 100 * share[256], " / ".join("%.1f%%" % (100 * np.median(per[r])) for r in RANKS), 100 * plain / raw, len(mats), time.time() - t0), flush=True)
    if share[64] < 0.5:
        print("      rank 64 holds < 50%% of the delta energy: lossless low-rank test not run for this model"); del F, mats; continue
    for r in RANKS:
        tot_b = 0; fac_b = 0
        lr = {k: (a[:, :r].to(torch.bfloat16), b[:r].to(torch.bfloat16)) for k, a, b in mats}
        for k, w in F.items():
            if k not in B or B[k].shape != w.shape: continue
            if k in lr:
                a, b = lr[k]; ref = (B[k].float() + a.float() @ b.float()).to(torch.bfloat16)
                tot_b += csize(w, ref); fac_b += csize(a) + csize(b)
            else: tot_b += csize(w, B[k])
        print("      rank %3d: residual %.2f%% + factors %.2f%% = %.2f%% of 16-bit size (plain delta %.2f%%)" % (r, 100 * tot_b / raw, 100 * fac_b / raw, 100 * (tot_b + fac_b) / raw, 100 * plain / raw), flush=True)
    del F, mats
print("LR DONE")
