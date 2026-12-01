"""Round 63: can a published GGUF quant be rebuilt byte for byte from the repo's own F16 with the SAME llama.cpp release
and the SAME importance matrix the uploader states? Reports identity, share of identical bytes, and which tensors differ.
usage: requant.py <repo> <f16 suffix> <imatrix file or -> <quant:suffix,...> <llama-quantize binary>"""
import os, sys, hashlib, subprocess, shutil
import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files
repo, f16suf, imat, quants, qbin = sys.argv[1:6]; DL = "/tmp/dl63"
fs = list_repo_files(repo)
def get(suf):
    hit = [f for f in fs if f.lower().endswith(suf.lower()) and "/" not in f]
    return hf_hub_download(repo, hit[0], cache_dir=DL) if hit else None
src = get(f16suf); im = get(imat) if imat != "-" else None
print("repo %s | F16 %s | imatrix %s" % (repo, os.path.basename(src) if src else None, os.path.basename(im) if im else "none"), flush=True)
def tensor_at(path):
    from gguf import GGUFReader
    r = GGUFReader(path); return [(t.name, int(t.data_offset), int(t.n_bytes)) for t in r.tensors]
def by_tensor(x, y):
    """compare two GGUF files TENSOR BY TENSOR (by name), not by file offset: a metadata block that differs by one byte
    shifts every offset, which made the first version of this test read ~1% 'identical' on files whose data may match"""
    from gguf import GGUFReader
    rx, ry = GGUFReader(x), GGUFReader(y)
    tx = {t.name: t for t in rx.tensors}; ty = {t.name: t for t in ry.tensors}
    n_same = 0; b_same = 0; b_tot = 0; diff = []; blocks_same = 0; blocks_tot = 0
    for name, a in tx.items():
        if name not in ty: diff.append((name, "missing")); continue
        da = np.asarray(a.data).view(np.uint8).reshape(-1); db = np.asarray(ty[name].data).view(np.uint8).reshape(-1)
        b_tot += da.size
        if a.tensor_type != ty[name].tensor_type or da.size != db.size: diff.append((name, "%s vs %s" % (a.tensor_type.name, ty[name].tensor_type.name))); continue
        if np.array_equal(da, db): n_same += 1; b_same += da.size; continue
        diff.append((name, a.tensor_type.name))
        bs = {"Q8_0": 34, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "F16": 2, "F32": 4}.get(a.tensor_type.name, 1)
        m = da.size // bs * bs; eq = np.all(da[:m].reshape(-1, bs) == db[:m].reshape(-1, bs), axis=1)
        blocks_same += int(eq.sum()); blocks_tot += eq.size
    kx = {f: rx.fields[f] for f in rx.fields}; ky = {f: ry.fields[f] for f in ry.fields}
    meta = sorted(set(kx) ^ set(ky)) + [f for f in kx if f in ky and not np.array_equal(np.asarray(kx[f].parts[-1]), np.asarray(ky[f].parts[-1]))]
    return n_same, len(tx), b_same, b_tot, diff, blocks_same, blocks_tot, meta
for spec in quants.split(","):
    qn, suf = spec.split(":"); pub = get(suf)
    if pub is None: print("  %s: published file not found" % qn); continue
    s = by_tensor(pub, pub)                                            # check the check: a file against itself
    print("  %-7s self-check: %d/%d tensors identical, %.2f%% of tensor bytes" % (qn, s[0], s[1], 100.0 * s[2] / max(s[3], 1)), flush=True)
    if s[0] != s[1]: print("     SELF-CHECK FAILED - comparison is broken, not trusting anything below"); continue
    out = "/tmp/req63.gguf"; use_im = bool(im) and qn != "Q8_0"
    cmd = [qbin] + (["--imatrix", im] if use_im else []) + [src, out, qn, "4"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(out): print("  %s: quantize failed: %s" % (qn, " ".join((r.stdout + r.stderr)[-300:].split()))); continue
    n_same, n, b_same, b_tot, diff, bls, blt, meta = by_tensor(out, pub)
    print("  %-7s %s imatrix | file %d vs %d bytes | tensors identical %d of %d = %.2f%% of tensor bytes | in the differing tensors %.2f%% of blocks identical | metadata fields that differ: %s" % (
        qn, "with" if use_im else "without", os.path.getsize(out), os.path.getsize(pub), n_same, n, 100.0 * b_same / max(b_tot, 1),
        100.0 * bls / max(blt, 1), ", ".join(meta[:8]) or "none"), flush=True)
    if diff: print("     differing tensors (first 6): %s" % ", ".join("%s[%s]" % d for d in diff[:6]), flush=True)
    os.remove(out)
shutil.rmtree(DL, ignore_errors=True)
print("REQUANT DONE")
