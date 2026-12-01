"""Follow-up of the post-mortem: on BLOOM 20k->30k the whole 3x gain of the two extra bits sits in values whose SIGN flipped
(15.6% of values, difference 16 bits long). Variant D treats a sign flip directly:
   D: flip = sign(t) != sign(r);  z = zigzag(magnitude(t) - magnitude(r));  symbol = (flip, L, q1, q2) in the context of the exponent
      class of r;  L-3 raw bits.  One symbol per value; 128 symbols for 16-bit values, 256 for 32-bit.
Printed next to A (ours today, as modelled) and C (L, q1, q2 of the ordered-number difference). Ideal static tables per 2^20 block
plus 12 bits per non-empty table cell.   usage: est2.py raw16 <target> <ref> | est2.py rows <work dir>"""
import os, sys, time
import numpy as np
BLK = 1 << 20; NB = 8
def ent(h):
    h = h.astype(np.float64); n = h.sum(-1); s = np.where(h > 0, h * np.log2(np.maximum(h, 1)), 0).sum(-1)
    return float((np.where(n > 0, n * np.log2(np.maximum(n, 1)), 0) - s).sum())
def sym(z, f8):                                        # (L, q1, q2) symbol of z, and L
    L = np.frexp(z.astype(f8))[1].astype(z.dtype)
    q1 = (z >> np.maximum(L - 2, 0)) & 1; q2 = (z >> np.maximum(L - 3, 0)) & 1
    return np.where(L < 2, L, np.where(L == 2, 2 + q1, 4 + (L - 3) * 4 + q1 * 2 + q2)), L
class Acc:
    def __init__(self, W): self.W = W; self.N = 64 if W == 16 else 128; self.n = 0; self.tot = np.zeros(3); self.flip = 0; self.flipbits = np.zeros(2)
    def add(self, t, r):
        W = self.W; n = t.size; N = self.N; it, f8, top, mm = (np.int32, np.float32, 15, 0x7FFF) if W == 16 else (np.int64, np.float64, 31, 0x7FFFFFFF)
        st, sr = (t >> top).astype(it), (r >> top).astype(it); mt, mr = (t & mm).astype(it), (r & mm).astype(it)
        d = (mt ^ (st * -1)) - (mr ^ (sr * -1))        # ordered numbers: magnitude, or its complement when negative
        z = (d << 1) ^ (d >> (31 if W == 16 else 63)); sC, LC = sym(z, f8)
        dm = mt - mr; zm = (dm << 1) ^ (dm >> (31 if W == 16 else 63)); sD, LD = sym(zm, f8); fl = st ^ sr
        e = ((r >> (7 if W == 16 else 23)) & 0xFF).astype(np.int64); nb = (n + BLK - 1) // BLK; base = (np.arange(n, dtype=np.int64) // BLK) * 256 + e
        hC = np.bincount(base * N + sC, minlength=nb * 256 * N).reshape(nb, 256, N); hD = np.bincount(base * 2 * N + fl * N + sD, minlength=nb * 256 * 2 * N).reshape(nb, 256, 2 * N)
        hA = np.bincount(base * 34 + LC, minlength=nb * 256 * 34).reshape(nb, 256, 34)
        self.tot[0] += ent(hA) + float(np.maximum(LC - 1, 0).sum()) + 12 * int((hA > 0).sum())
        self.tot[1] += ent(hC) + float(np.maximum(LC - 3, 0).sum()) + 12 * int((hC > 0).sum())
        self.tot[2] += ent(hD) + float(np.maximum(LD - 3, 0).sum()) + 12 * int((hD > 0).sum())
        self.n += n; k = fl == 1; self.flip += int(k.sum()); self.flipbits += (float(LC[k].sum()), float(LD[k].sum()))
def run_arrays(pairs, label, extra=""):
    accs = {}
    for t, r in pairs:
        a = accs.setdefault(t.dtype.itemsize * 8, Acc(t.dtype.itemsize * 8))
        for i in range(0, t.size, NB * BLK): a.add(np.asarray(t[i:i + NB * BLK]), np.asarray(r[i:i + NB * BLK]))
    raw = sum(a.n * a.W for a in accs.values()); A, C, D = (sum(a.tot[k] for a in accs.values()) / raw for k in range(3)); n = sum(a.n for a in accs.values()); fl = sum(a.flip for a in accs.values())
    fb = sum(a.flipbits for a in accs.values()) / max(fl, 1)
    print("   %-22s %5.2f G values | ours as modelled %.4f | C: 2 extra bits %.4f | D: sign flip coded directly + 2 bits %.4f (%+.2f points vs ours, %+.2f vs C) | sign flipped in %.2f%% of values; their difference is %.1f bits long today, %.1f as magnitudes%s" % (
        label, n / 1e9, A, C, D, 100 * (D - A), 100 * (D - C), 100 * fl / n, fb[0], fb[1], extra), flush=True)
if sys.argv[1] == "raw16":
    t = np.memmap(sys.argv[2], np.uint16, "r"); r = np.memmap(sys.argv[3], np.uint16, "r"); t0 = time.time(); run_arrays([(t, r)], os.path.basename(sys.argv[2])); print("   %.0f s" % (time.time() - t0))
else:
    import subprocess, torch
    WORK = sys.argv[2]; H = "https://huggingface.co"
    def get(url, name):
        p = os.path.join(WORK, name)
        if not os.path.exists(p) and subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, url]).returncode != 0: raise RuntimeError("download failed: " + url)
        return p
    def load(path):
        try: return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        except Exception: return torch.load(path, map_location="cpu", weights_only=True)
    def ubits(x): x = x.contiguous().reshape(-1); return x.view({2: torch.int16, 4: torch.int32}[x.element_size()]).numpy().view({2: np.uint16, 4: np.uint32}[x.element_size()])
    def pair(pa, pb, label, extra):
        R, T = load(pa), load(pb)
        keys = [k for k, v in T.items() if torch.is_tensor(v) and v.is_floating_point() and k in R and R[k].shape == v.shape and R[k].dtype == v.dtype and v.numel() > 0 and v.element_size() in (2, 4)]
        run_arrays(((ubits(T[k]), ubits(R[k])) for k in keys), label, " | " + extra); del R, T
    def bloom(step): return get("%s/bigscience/bloom-intermediate/resolve/global_step%d/pytorch_model_00036-of-00072.bin" % (H, step), "bloom_%d.bin" % step)
    a, b = get(H + "/google/multiberts-seed_0-step_80k/resolve/main/pytorch_model.bin", "mb_80.bin"), get(H + "/google/multiberts-seed_0-step_100k/resolve/main/pytorch_model.bin", "mb_100.bin")
    pair(a, b, "MultiBERTs 80k->100k", "measured compact 0.7978, ULPack 0.7920"); os.remove(a); os.remove(b)
    a, b = get(H + "/LLM360/Amber/resolve/ckpt_100/pytorch_model-00002-of-00002.bin", "amber_100.bin"), get(H + "/LLM360/Amber/resolve/ckpt_101/pytorch_model-00002-of-00002.bin", "amber_101.bin")
    pair(a, b, "Amber ckpt_100->101", "measured compact 0.4220, ULPack 0.4167"); os.remove(a); os.remove(b)
    a, b = bloom(90000), bloom(91000); pair(a, b, "BLOOM 90k->91k", "measured compact 0.3327, ULPack 0.3294"); os.remove(b)
    b = bloom(80000); pair(b, a, "BLOOM 80k->90k", "measured compact 0.4659, ULPack 0.4605"); os.remove(b)
    b = bloom(85000); pair(b, a, "BLOOM 85k->90k", "measured compact 0.4200, ULPack 0.4157"); os.remove(a); os.remove(b)
    a, b = bloom(20000), bloom(30000); pair(a, b, "BLOOM 20k->30k", "measured compact 0.6533, ULPack 0.6348"); os.remove(b)
    b = bloom(10000); pair(b, a, "BLOOM 10k->20k", "measured compact 0.6594 (mostly without the reference), ULPack 0.6682"); os.remove(a); os.remove(b)
    print("DONE rows")
