"""Post-mortem of a wrong prediction: the two extra context-coded bits give 2.3 points on BLOOM 20k->30k but 0.5-0.8 elsewhere. Where
does the saving come from? Per bit length L of the difference: share of values, and bits saved per value of that length."""
import os, sys
import numpy as np, torch
sys.argv = [sys.argv[0], "import", sys.argv[1]]
import refine_est as R
import subprocess
WORK = sys.argv[2]; H = "https://huggingface.co"
def bloom(step):
    p = os.path.join(WORK, "bloom_%d.bin" % step)
    if not os.path.exists(p) and subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "%s/bigscience/bloom-intermediate/resolve/global_step%d/pytorch_model_00036-of-00072.bin" % (H, step)]).returncode != 0: raise RuntimeError("download")
    return p
def ubits(x): x = x.contiguous().reshape(-1); return x.view(torch.int16).numpy().view(np.uint16)
def why(pa, pb, label):
    Rf, T = torch.load(pa, map_location="cpu", mmap=True, weights_only=True), torch.load(pb, map_location="cpu", mmap=True, weights_only=True)
    tot = np.zeros((256, 64), np.int64); n = 0; cross = 0; sign = 0
    for k, v in T.items():
        if not (torch.is_tensor(v) and v.is_floating_point() and v.element_size() == 2 and k in Rf and Rf[k].shape == v.shape): continue
        t, r = ubits(v), ubits(Rf[k]); a = R.Acc(16); a.tensor_start()
        for i in range(0, t.size, R.NB * R.BLK):
            tc, rc = np.asarray(t[i:i + R.NB * R.BLK]), np.asarray(r[i:i + R.NB * R.BLK]); a.add(tc, rc)
            cross += int((((tc ^ rc) >> 7) & 0xFF != 0).sum()); sign += int(((tc ^ rc) >> 15).sum())
        tot += a.tens; n += t.size
    a = R.Acc(16); L = a.L; print("%s: %.2f G values; exponent of target differs from reference in %.1f%%, sign differs in %.2f%%" % (label, n / 1e9, 100 * cross / n, 100 * sign / n))
    print("   L = bit length of the difference | share of values | extra bits coded with context | their cost | saved per value of this length | saved per value overall")
    total = 0.0
    for l in range(2, 18):
        cols = np.where(L == l)[0]; nl = int(tot[:, cols].sum())
        if nl == 0: continue
        cost = R.ent(tot[:, cols]); k = min(2, l - 1); sv = nl * k - cost; total += sv
        if nl / n > 0.003: print("   L=%2d  %5.1f%%   %d   %.3f bits   %.3f   %.4f" % (l, 100 * nl / n, k, cost / nl, sv / nl, sv / n))
    print("   total saved: %.3f bits per value = %.2f points of 16 bits" % (total / n, 100 * total / n / 16), flush=True)
a, b = bloom(20000), bloom(30000); why(a, b, "BLOOM 20k->30k"); os.remove(a); os.remove(b)
a, b = bloom(90000), bloom(91000); why(a, b, "BLOOM 90k->91k"); os.remove(a); os.remove(b)
print("DONE why")
