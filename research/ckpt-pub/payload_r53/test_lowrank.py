"""Check 1. Is the difference 'fine-tuned minus base' low-rank, and would predicting it shrink the file?
For sampled weight matrices: singular values of the difference; then the fine-tuned matrix is coded against
bf16(base + best rank-r approximation of the difference) instead of against the base, and the bytes of the two factors
(r * (rows + cols) float32 numbers) are added. r = 0 is the plain delta the codec does today."""
import json, sys, time
import numpy as np
import mlcodec
def load_st(path):
    b = np.fromfile(path, np.uint8); n = int(b[:8].view("<u8")[0]); h = json.loads(bytes(b[8:8 + n])); out = {}
    for k, v in h.items():
        if k == "__metadata__" or v["dtype"] != "BF16" or len(v["shape"]) != 2: continue
        a, e = v["data_offsets"]; out[k] = b[8 + n + a:8 + n + e].view(np.int16).reshape(v["shape"])
    return out
def to_f32(a16): return (a16.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
def to_bf16(x32):                                              # round to nearest, ties to even
    u = np.ascontiguousarray(x32, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).view(np.int16)
def coded(t16, r16): return len(mlcodec.compress(mlcodec.as_bf16(np.ascontiguousarray(t16)), mlcodec.as_bf16(np.ascontiguousarray(r16)), level=1))
RANKS = (0, 4, 16, 64)
def analyse(W16, F16):
    W = to_f32(W16).astype(np.float64); F = to_f32(F16).astype(np.float64); D = F - W; m, n = D.shape
    U, s, Vt = np.linalg.svd(D, full_matrices=False); e = np.cumsum(s * s) / max(float((s * s).sum()), 1e-300)
    res = {"raw": 2 * m * n, "energy": [float(e[min(r, len(e)) - 1]) for r in (4, 16, 64)], "same": float(np.mean(W16 == F16))}
    for r in RANKS:
        ref = W16 if r == 0 else to_bf16((W + (U[:, :r] * s[:r]) @ Vt[:r]).astype(np.float32))
        res[r] = coded(F16, ref) + (4 * r * (m + n) if r else 0)
    return res
def run(title, base, ft, every):
    names = [k for k in ft if k in base and base[k].shape == ft[k].shape and min(ft[k].shape) >= 256 and ft[k].size <= 6_000_000]
    picked = names[::every]; tot = {r: 0 for r in RANKS}; raw = 0; en = []; same = []; t0 = time.time()
    for k in picked:
        r = analyse(base[k], ft[k]); raw += r["raw"]; en.append(r["energy"]); same.append(r["same"])
        for q in RANKS: tot[q] += r[q]
    en = np.array(en)
    print("%s: %d of %d matrices sampled (%.0f MB), %.0f s" % (title, len(picked), len(names), raw / 1e6, time.time() - t0))
    print("   share of the difference's energy in the top 4 / 16 / 64 singular directions: median %.1f%% / %.1f%% / %.1f%%, largest %.1f%% / %.1f%% / %.1f%%; weights left unchanged: %.2f%%" % (
        100 * np.median(en[:, 0]), 100 * np.median(en[:, 1]), 100 * np.median(en[:, 2]), 100 * en[:, 0].max(), 100 * en[:, 1].max(), 100 * en[:, 2].max(), 100 * float(np.mean(same))))
    print("   size, %% of raw:  plain delta %.2f%%  |  with rank-4 prediction %.2f%%  |  rank-16 %.2f%%  |  rank-64 %.2f%%   (factors included)" % tuple(100.0 * tot[q] / raw for q in RANKS), flush=True)
    return picked
PAIRS = [("SmolLM2-360M -> Instruct", "s_base.st", "s_ft.st", 9), ("Qwen2.5-0.5B -> Instruct", "q_base.st", "q_ft.st", 9)]
first = None
for title, pb, pf, every in PAIRS:
    try:
        base = load_st(pb); ft = load_st(pf); run(title, base, ft, every)
        if first is None: first = base
    except Exception as e: print("%s: failed %r" % (title, e))
# mechanism check on made-up data: a real base matrix plus a rank-16 update of the size of a real fine-tune step, rounded to bf16
try:
    rng = np.random.default_rng(1); syn_b = {}; syn_f = {}
    for k in [k for k in first if min(first[k].shape) >= 256 and first[k].size <= 6_000_000][::40][:4]:
        W = to_f32(first[k]).astype(np.float64); m, n = W.shape; BA = rng.standard_normal((m, 16)) @ rng.standard_normal((16, n))
        BA *= 0.05 * np.sqrt(np.mean(W * W)) / np.sqrt(np.mean(BA * BA))                 # update at 5% of the weights' size
        syn_b[k] = first[k]; syn_f[k] = to_bf16((W + BA).astype(np.float32)).reshape(m, n)
    run("MADE-UP rank-16 update on real SmolLM2 matrices (shows the mechanism, not a real model)", syn_b, syn_f, 1)
except Exception as e: print("made-up check failed %r" % (e,))
