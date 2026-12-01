"""How much would ULPack's "refinement bits" give OUR delta coder? Offline estimate, no codec change.
Ours (compact):  symbol = bit length L of z = zigzag(ord(t) - ord(r)), static table per exponent class of r, per 2^20-value block; L-1 low bits raw.
Variant B:       symbol = (L, q1), q1 = the bit below the leading one;           L-2 bits raw.
Variant C:       symbol = (L, q1, q2), the two bits below the leading one;       L-3 bits raw.   One symbol per value in all three,
                 so the entropy coder does the same number of steps; C needs 64 symbols for 16-bit values (ours has room for 64) and 128 for 32-bit.
Costs are ideal static-table entropies (what rANS reaches to ~0.1%), plus a table charge of 12 bits per non-empty table cell.
usage: refine_est.py raw16 <target.bin> <ref.bin> | refine_est.py rows <work dir>"""
import os, sys, time
import numpy as np
BLK = 1 << 20; NB = 8                                  # blocks of the codec; blocks per numpy chunk
def ent(h):                                            # bits to code every row of counts h[..., cells] with its own ideal table
    h = h.astype(np.float64); n = h.sum(-1); s = np.where(h > 0, h * np.log2(np.maximum(h, 1)), 0).sum(-1)
    return float((np.where(n > 0, n * np.log2(np.maximum(n, 1)), 0) - s).sum())
class Acc:
    def __init__(self, W):
        self.W = W; self.NSY = 64 if W == 16 else 128; self.n = 0; self.bits = np.zeros(4); self.cells = np.zeros(3); self.raw = np.zeros(3); self.tens = None
        s = np.arange(self.NSY); L = np.where(s < 2, s, np.where(s < 4, 2, 3 + (s - 4) // 4)); self.L = L
        self.mapA = L; self.mapB = np.where(s < 4, s, 4 + (s - 4) // 2)             # C symbol -> A symbol, -> B symbol
        self.rawA = np.maximum(L - 1, 0); self.rawB = np.maximum(L - 2, 0); self.rawC = np.maximum(L - 3, 0)
    def tensor_start(self): self.tens = np.zeros((256, self.NSY), np.int64)
    def add(self, t, r):                               # t, r: unsigned bit patterns of one chunk
        W = self.W; n = t.size
        if W == 16:
            ot = (t ^ ((t >> 15) * 0x7FFF)).astype(np.int16).astype(np.int32); orr = (r ^ ((r >> 15) * 0x7FFF)).astype(np.int16).astype(np.int32)
            d = ot - orr; z = ((d << 1) ^ (d >> 31)).astype(np.int32); e = ((r >> 7) & 0xFF).astype(np.int32); L = np.frexp(z.astype(np.float32))[1].astype(np.int32)
        else:
            ot = (t ^ ((t >> 31) * 0x7FFFFFFF)).astype(np.int32).astype(np.int64); orr = (r ^ ((r >> 31) * 0x7FFFFFFF)).astype(np.int32).astype(np.int64)
            d = ot - orr; z = (d << 1) ^ (d >> 63); e = ((r >> 23) & 0xFF).astype(np.int64); L = np.frexp(z.astype(np.float64))[1].astype(np.int64)
        q1 = (z >> np.maximum(L - 2, 0)) & 1; q2 = (z >> np.maximum(L - 3, 0)) & 1
        s = np.where(L < 2, L, np.where(L == 2, 2 + q1, 4 + (L - 3) * 4 + q1 * 2 + q2))
        nb = (n + BLK - 1) // BLK; blk = np.arange(n, dtype=np.int64) // BLK
        h = np.bincount(blk * (256 * self.NSY) + e * self.NSY + s, minlength=nb * 256 * self.NSY).reshape(nb, 256, self.NSY)
        self.tens += h.sum(0); self.n += n
        for k, (mp, rw, ns) in enumerate(((self.mapA, self.rawA, 34), (self.mapB, self.rawB, 66), (None, self.rawC, self.NSY))):
            if mp is None: g = h
            else:
                g = np.zeros((nb, 256, ns), np.int64); np.add.at(g, (slice(None), slice(None), mp), h)
            self.bits[k] += ent(g); self.cells[k] += int((g > 0).sum()); self.raw[k] += float((h.sum((0, 1)) * rw).sum())
    def tensor_end(self):                              # variant C with ONE table set for the whole tensor (ULPack's choice)
        self.bits[3] += ent(self.tens); self.cellsT = getattr(self, "cellsT", 0) + int((self.tens > 0).sum())
def report(label, accs, extra=""):
    n = sum(a.n for a in accs); raw_total = sum(a.n * a.W for a in accs)
    tot = [sum(a.bits[k] + a.raw[k] + 12 * a.cells[k] for a in accs) for k in range(3)]; totT = sum(a.bits[3] + a.raw[2] + 12 * getattr(a, "cellsT", 0) for a in accs)
    ra, rb, rc, rt = (x / raw_total for x in (tot[0], tot[1], tot[2], totT))
    print("   %-24s %6.2f G values | ours as modelled %.4f | + 1 bit %.4f | + 2 bits %.4f (%+.2f points, %+.2f%%) | 2 bits, one table set per tensor %.4f | table charge: %.3f%% -> %.3f%% of output%s" % (
        label, n / 1e9, ra, rb, rc, 100 * (rc - ra), 100 * (rc / ra - 1), rt, 100 * sum(12 * a.cells[0] for a in accs) / tot[0], 100 * sum(12 * a.cells[2] for a in accs) / tot[2], extra), flush=True)
    return ra, rc
def run_arrays(pairs, label, extra=""):               # pairs: iterable of (target bits, ref bits) numpy unsigned arrays, any mix of 16 / 32 bits
    accs = {}
    for t, r in pairs:
        W = t.dtype.itemsize * 8; a = accs.setdefault(W, Acc(W)); a.tensor_start()
        for i in range(0, t.size, NB * BLK): a.add(np.asarray(t[i:i + NB * BLK]), np.asarray(r[i:i + NB * BLK]))
        a.tensor_end()
    return report(label, list(accs.values()), extra)
if __name__ == "__main__" and sys.argv[1] == "raw16":
    t = np.memmap(sys.argv[2], np.uint16, "r"); r = np.memmap(sys.argv[3], np.uint16, "r"); lim = int(sys.argv[4]) if len(sys.argv) > 4 else t.size
    t0 = time.time(); run_arrays([(t[:lim], r[:lim])], os.path.basename(sys.argv[2])); print("   %.0f s" % (time.time() - t0))
elif __name__ == "__main__" and sys.argv[1] == "rows":
    import subprocess, torch
    WORK = sys.argv[2]; H = "https://huggingface.co"
    def get(url, name):
        p = os.path.join(WORK, name)
        if not os.path.exists(p):
            if subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, url]).returncode != 0: raise RuntimeError("download failed: " + url)
        return p
    def load(path):
        try: return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        except Exception: return torch.load(path, map_location="cpu", weights_only=True)
    def ubits(x): x = x.contiguous().reshape(-1); return x.view({2: torch.int16, 4: torch.int32}[x.element_size()]).numpy().view({2: np.uint16, 4: np.uint32}[x.element_size()])
    def pair(pa, pb, label, extra):
        R, T = load(pa), load(pb); t0 = time.time()
        keys = [k for k, v in T.items() if torch.is_tensor(v) and v.is_floating_point() and k in R and R[k].shape == v.shape and R[k].dtype == v.dtype and v.numel() > 0 and v.element_size() in (2, 4)]
        run_arrays(((ubits(T[k]), ubits(R[k])) for k in keys), label, " | " + extra + " | %.0f s" % 0); print("      (%d tensors, %.0f s)" % (len(keys), time.time() - t0), flush=True); del R, T
    def bloom(step): return get("%s/bigscience/bloom-intermediate/resolve/global_step%d/pytorch_model_00036-of-00072.bin" % (H, step), "bloom_%d.bin" % step)
    print("numpy %s, torch %s. Measured in fork run 2 / published ULPack are printed for reference." % (np.__version__, torch.__version__), flush=True)
    a, b = get(H + "/google/multiberts-seed_0-step_80k/resolve/main/pytorch_model.bin", "mb_80.bin"), get(H + "/google/multiberts-seed_0-step_100k/resolve/main/pytorch_model.bin", "mb_100.bin")
    pair(a, b, "MultiBERTs 80k->100k", "measured compact 0.7978, ULPack 0.7920"); os.remove(a); os.remove(b)
    a, b = get(H + "/LLM360/Amber/resolve/ckpt_100/pytorch_model-00002-of-00002.bin", "amber_100.bin"), get(H + "/LLM360/Amber/resolve/ckpt_101/pytorch_model-00002-of-00002.bin", "amber_101.bin")
    pair(a, b, "Amber ckpt_100->101", "measured compact 0.4220, ULPack 0.4167"); os.remove(a); os.remove(b)
    a, b = bloom(90000), bloom(91000); pair(a, b, "BLOOM 90k->91k", "measured compact 0.3327, ULPack 0.3294"); os.remove(b)
    b = bloom(80000); pair(b, a, "BLOOM 80k->90k", "measured compact 0.4659, ULPack 0.4605"); os.remove(a); os.remove(b)
    a, b = bloom(20000), bloom(30000); pair(a, b, "BLOOM 20k->30k", "measured compact 0.6533, ULPack 0.6348"); os.remove(b)
    b = bloom(10000); pair(b, a, "BLOOM 10k->20k", "measured compact 0.6594, ULPack 0.6682"); os.remove(a); os.remove(b)
    print("DONE rows")
