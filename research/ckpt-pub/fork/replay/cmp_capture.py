"""Compare a capture made by train_capture2.py (fused AdamW unless meta says otherwise) with the C replay; print match rates
and save a sample (every 64th value) of each step for a recipe search elsewhere.
usage: cmp_capture.py <capture dir> <creplay dir> <sample out dir> <label>"""
import json, os, sys, time
import numpy as np, torch
D, CR, OUT, LABEL = sys.argv[1:5]; sys.path.insert(0, CR); import creplay; os.makedirs(OUT, exist_ok=True)
meta = json.load(open(os.path.join(D, "meta.json"))); hp = meta["hp"]; kind = "fused" if meta["fused"] else "foreach"
steps = sorted(int(f[2:-4]) for f in os.listdir(D) if f.startswith("g_"))
def ld(k, s): return np.load(os.path.join(D, "%s_%d.npy" % (k, s)))
for t in steps:
    w0, m0, v0, w1, m1, v1 = ld("w", t - 1), ld("m", t - 1), ld("v", t - 1), ld("w", t), ld("m", t), ld("v", t)
    g = torch.from_numpy(ld("g", t)).view(torch.bfloat16).float().numpy(); s = json.load(open(os.path.join(D, "s_%d.json" % (t - 1))))["step"] + 1
    sc = creplay.scalars(kind, hp["lr"], hp["betas"][0], hp["betas"][1], hp["eps"], hp["weight_decay"], s)
    rw, rm, rv = creplay.replay(kind, w0, m0, v0, g, sc)
    r = lambda a, b: 100 * np.mean(a.view(np.int32) == b.view(np.int32))
    print("%s | %s | torch %s | %s AdamW step %d, all %d values: C replay = GPU  w %.4f%%  m %.4f%%  v %.4f%%" % (
        LABEL, meta["gpu"], meta["torch"], kind, t, w0.size, r(rw, w1), r(rm, m1), r(rv, v1)), flush=True)
    k = slice(None, None, 64)
    np.savez(os.path.join(OUT, "%s_step%d.npz" % (LABEL, t)), w0=w0[k], m0=m0[k], v0=v0[k], g=g[k], w1=w1[k], m1=m1[k], v1=v1[k], step=s, hp=json.dumps(hp))
