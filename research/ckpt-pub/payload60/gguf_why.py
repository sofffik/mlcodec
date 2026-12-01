"""Round 59: WHY our coder gains nothing on GGUF files, measured. Streams every tensor in chunks of blocks and only
keeps symbol counts, so memory stays flat (the first attempt was killed by the runner's OOM killer).
Part A - inside ONE file: where the bytes are per block type, and the real entropy of each field: order-0, conditioned
  on the sub-block position, on the previous symbol, and (for the fp16 scales) the delta against the previous block.
  Their minimum is the floor for any coder that reads one file alone.
Part B - across the quants of ONE model, which is what a GGUF quantiser repo holds (Q4_K_M, Q5_K_M, Q6_K, Q8_0 of the
  same weights). The small file's integer codes are predicted from the Q8_0 reconstruction of the same weights, using the
  affine law of the small file's own sub-block (fitted exactly from its own code/value pairs, which the file already
  stores as scales), and the entropy of the residual is measured = the small file's size when stored next to the Q8_0.
usage: gguf_why.py <repo:file,...>   e.g. "Qwen/Qwen2.5-1.5B-Instruct-GGUF:q8_0.gguf,q4_k_m.gguf"
"""
import os, sys, json, time, shutil
import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files
from gguf import GGUFReader
import gguf
DL = "/tmp/dl59"
CODEB = {"Q8_0": 32, "Q4_K": 128, "Q5_K": 160, "Q6_K": 192}       # bytes per block holding the integer codes
FIELDS = {  # block bytes, weights per block, [(name, byte slice, symbol kind)]
    "Q8_0": (34, 32, [("d (fp16 scale)", slice(0, 2), "f16"), ("qs (int8 codes)", slice(2, 34), "byte")]),
    "Q4_K": (144, 256, [("d (fp16)", slice(0, 2), "f16"), ("dmin (fp16)", slice(2, 4), "f16"), ("scales (6-bit packed)", slice(4, 16), "byte"), ("qs (4-bit codes)", slice(16, 144), "nib")]),
    "Q5_K": (176, 256, [("d (fp16)", slice(0, 2), "f16"), ("dmin (fp16)", slice(2, 4), "f16"), ("scales (6-bit packed)", slice(4, 16), "byte"), ("qh (5th bits)", slice(16, 48), "byte"), ("qs (4-bit codes)", slice(48, 176), "nib")]),
    "Q6_K": (210, 256, [("ql (low 4 bits)", slice(0, 128), "nib"), ("qh (high 2 bits)", slice(128, 192), "byte"), ("scales (int8)", slice(192, 208), "byte"), ("d (fp16)", slice(208, 210), "f16")]),
}
CHUNK = 1 << 14                                                    # blocks per chunk (<= ~70 MB of float32 per array)
def ent(c):
    c = np.asarray(c, np.float64); s = c.sum()
    if s <= 0: return 0.0
    p = c[c > 0] / s; return float(-(p * np.log2(p)).sum())
def cond_ent(j):                                                   # j[ctx, sym] counts
    j = np.asarray(j, np.float64); n = j.sum()
    if n <= 0: return 0.0
    tot = 0.0
    for r in j:
        s = r.sum()
        if s == 0: continue
        p = r[r > 0] / s; tot += (s / n) * float(-(p * np.log2(p)).sum())
    return tot
class Acc:
    """symbol counts for one field: order-0, by sub-block position, order-1, and (fp16) delta against the last block"""
    def __init__(self, k, kpos, bits):
        self.k, self.kpos, self.bits = k, kpos, bits
        self.c0 = np.zeros(k, np.int64); self.cd = np.zeros(k, np.int64)
        self.wide = k > 256                                        # 16-bit fields: no order-1 / position matrices (65536^2)
        self.cpos = None if self.wide else np.zeros((kpos, k), np.int64)
        self.c1 = None if self.wide else np.zeros((k, k), np.int64)
        self.n = 0; self.bytes = 0; self.last = 0
    def add(self, sym, pos, delta=None):
        sym = np.asarray(sym).reshape(-1).astype(np.int64); self.n += sym.size
        self.c0 += np.bincount(sym, minlength=self.k)
        if not self.wide:
            self.cpos += np.bincount(np.asarray(pos).reshape(-1).astype(np.int64) * self.k + sym, minlength=self.kpos * self.k).reshape(self.kpos, self.k)
            prev = np.concatenate([[self.last], sym[:-1]])
            self.c1 += np.bincount(prev * self.k + sym, minlength=self.k * self.k).reshape(self.k, self.k)
        self.last = int(sym[-1]) if sym.size else self.last
        if delta is not None: self.cd += np.bincount(np.asarray(delta).reshape(-1).astype(np.int64), minlength=self.k)
    def best(self):
        o = [("order-0", ent(self.c0))]
        if not self.wide: o += [("by position", cond_ent(self.cpos)), ("order-1", cond_ent(self.c1))]
        if self.cd.sum(): o.append(("delta", ent(self.cd)))
        return o, min(x[1] for x in o)
def part_a(path, name):
    r = GGUFReader(path); n = os.path.getsize(path); per = {}
    for t in r.tensors:
        ty = t.tensor_type.name
        if ty not in FIELDS: per.setdefault(ty, None); continue
        bs, wpb, fl = FIELDS[ty]; raw = np.asarray(t.data).view(np.uint8).reshape(-1)
        e = per.setdefault(ty, {"bytes": 0, "f": {}}); e["bytes"] += raw.size
        nb = raw.size // bs
        for i0 in range(0, nb, CHUNK):
            blk = raw[i0 * bs:min(nb, i0 + CHUNK) * bs].reshape(-1, bs)
            for fn, sl, kind in fl:
                x = np.ascontiguousarray(blk[:, sl])
                if kind == "f16":
                    s = x.view(np.uint16).reshape(-1)
                    a = e["f"].setdefault(fn, Acc(1 << 16, 8, 16)); a.bytes += x.size
                    prev = np.concatenate([[a.last], s[:-1].astype(np.int64)])
                    a.add(s, np.zeros(s.size, np.int64), ((s.astype(np.int64) - prev) & 0xFFFF))
                elif kind == "nib":
                    lo = (x & 15).reshape(-1); hi = (x >> 4).reshape(-1)
                    s = np.concatenate([lo, hi]); w = x.shape[1]
                    a = e["f"].setdefault(fn, Acc(16, 8, 4)); a.bytes += x.size
                    p = np.tile((np.arange(w) * 8 // w).astype(np.int64), x.shape[0]); a.add(s, np.concatenate([p, p]))
                else:
                    s = x.reshape(-1); w = x.shape[1]
                    a = e["f"].setdefault(fn, Acc(256, 8, 8)); a.bytes += x.size
                    a.add(s, np.tile((np.arange(w) * 8 // w).astype(np.int64), x.shape[0]))
    print("  == %s (%.0f MB)" % (name, n / 1e6), flush=True)
    floor = n - sum(v["bytes"] for v in per.values() if v)
    for ty, v in sorted(per.items()):
        if not v: print("     %-6s not a quantised block type here (stored as is)" % ty); continue
        print("     %-6s %6.0f MB of the file" % (ty, v["bytes"] / 1e6))
        for fn, a in v["f"].items():
            o, b = a.best(); floor += a.n * b / 8
            print("        %-22s %5.1f%% of the type | %s -> best %4.2f of %d bits (%.1f%%)" % (
                fn, 100 * a.bytes / v["bytes"], " | ".join("%s %4.2f" % (k, x) for k, x in o), b, a.bits, 100 * b / a.bits), flush=True)
    print("     FLOOR for any coder reading this file alone: %.2f%% of raw" % (100 * floor / n), flush=True)
    return 100 * floor / n
def codes(blk, ty):
    """integer code of every weight, in weight order (blocks, weights-per-block), and the sub-block count"""
    if ty == "Q8_0": return blk[:, 2:34].view(np.int8).astype(np.int16), 1
    if ty in ("Q4_K", "Q5_K"):
        qs = blk[:, (16 if ty == "Q4_K" else 48):]; lo = qs & 15; hi = qs >> 4
        q = np.empty((blk.shape[0], 256), np.int16)
        for g in range(4):
            q[:, g * 64:g * 64 + 32] = lo[:, g * 32:(g + 1) * 32]; q[:, g * 64 + 32:(g + 1) * 64] = hi[:, g * 32:(g + 1) * 32]
        if ty == "Q5_K":
            qh = blk[:, 16:48]
            for g in range(8): q[:, g * 32:(g + 1) * 32] += (((qh >> g) & 1) << 4).astype(np.int16)
        return q, 8
    if ty == "Q6_K":
        ql = blk[:, 0:128]; qh = blk[:, 128:192]; q = np.empty((blk.shape[0], 256), np.int16)
        for h in range(2):
            l = ql[:, h * 64:(h + 1) * 64]; g = qh[:, h * 32:(h + 1) * 32]
            for j in range(4):
                lo = (l[:, (j % 2) * 32:(j % 2) * 32 + 32] >> (4 * (j // 2))) & 15
                q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32] = lo.astype(np.int16) + (((g >> (2 * j)) & 3).astype(np.int16) << 4)
        return q, 16
    raise KeyError(ty)
def part_b(small, big, ty):
    rs = GGUFReader(small); rb = GGUFReader(big); byname = {t.name: t for t in rb.tensors}
    bs, wpb, fl = FIELDS[ty]; hist = np.zeros(257, np.int64); fits = 0; subs = 0; tens = 0
    for t in rs.tensors:
        if t.tensor_type.name != ty or t.name not in byname: continue
        o = byname[t.name]
        if o.tensor_type.name != "Q8_0": continue
        raw = np.asarray(t.data).view(np.uint8).reshape(-1); rawb = np.asarray(o.data).view(np.uint8).reshape(-1)
        nb = raw.size // bs; tens += 1
        if rawb.size // 34 * 32 < nb * wpb: continue
        for i0 in range(0, nb, CHUNK):
            i1 = min(nb, i0 + CHUNK); blk = raw[i0 * bs:i1 * bs].reshape(-1, bs)
            q, nsub = codes(blk, ty)
            vs = gguf.quants.dequantize(raw[i0 * bs:i1 * bs], t.tensor_type).reshape(-1)[:(i1 - i0) * wpb]
            w0 = i0 * wpb; w1 = i1 * wpb                                   # the same weights in the Q8_0 file
            vb = gguf.quants.dequantize(rawb[w0 // 32 * 34:w1 // 32 * 34], o.tensor_type).reshape(-1)[:w1 - w0]
            sub = wpb // nsub
            qq = q.reshape(-1, sub).astype(np.float32); a_vs = vs.reshape(-1, sub).astype(np.float32); a_vb = vb.reshape(-1, sub).astype(np.float32)
            mq = qq.mean(1, keepdims=True); mv = a_vs.mean(1, keepdims=True); dq = qq - mq
            den = (dq * dq).sum(1, keepdims=True); num = (dq * (a_vs - mv)).sum(1, keepdims=True)
            a = np.where(den > 0, num / np.where(den > 0, den, 1.0), 1.0).astype(np.float32); b = mv - a * mq
            err = np.abs(a * qq + b - a_vs).max(1, keepdims=True)
            ok = (err <= 1e-4 * (np.abs(a_vs).max(1, keepdims=True) + 1e-30)) & (np.abs(a) > 0)
            fits += int(ok.sum()); subs += ok.size
            pred = np.rint(np.where(np.abs(a) > 0, (a_vb - b) / np.where(np.abs(a) > 0, a, 1.0), 0.0))
            pred = np.clip(pred, qq.min(), qq.max())
            r = np.clip((qq - pred).astype(np.int64), -128, 128) + 128
            hist += np.bincount(r[np.repeat(ok[:, 0], sub).reshape(-1, sub)].reshape(-1), minlength=257)
    n = int(hist.sum())
    if not n: return None
    return {"n": n, "bits": ent(hist), "zero": hist[128] / n, "within1": hist[127:130].sum() / n, "fits": fits, "subs": subs, "tensors": tens}
if __name__ == "__main__":                                           # importable: the script part must not run on import
    have = {}
    print("### Part A: the floor for a coder that reads one GGUF file alone", flush=True)
    for spec in sys.argv[1:]:
        repo, files = spec.split(":"); have[repo] = {}
        for f in files.split(","):
            hits = [x for x in list_repo_files(repo) if x.lower().endswith(f.lower()) and "/" not in x]
            if not hits: print("  %s *%s not found" % (repo, f)); continue
            p = hf_hub_download(repo, hits[0], cache_dir=DL); have[repo][f] = p
            try: part_a(p, hits[0])
            except Exception as e: print("  part A failed on %s: %r" % (hits[0], e), flush=True)
    print("### Part B: a smaller quant stored NEXT TO the Q8_0 of the same model (what a quantiser repo always holds)", flush=True)
    for repo, fs in have.items():
        big = next((p for f, p in fs.items() if "q8" in f.lower()), None)
        if big is None: print("  %s: no Q8_0 file, part B skipped" % repo); continue
        for f, p in fs.items():
            if p == big: continue
            for ty in ("Q4_K", "Q5_K", "Q6_K"):
                try: r = part_b(p, big, ty)
                except Exception as e: print("     %s %s: part B failed %r" % (os.path.basename(p), ty, e), flush=True); continue
                if not r: continue
                bs, wpb, _ = FIELDS[ty]; newb = (bs - CODEB[ty]) + wpb * r["bits"] / 8.0
                print("  %-42s %-5s %10d codes in %d tensors | residual %4.2f bits/code (%.1f%% exactly 0, %.1f%% within 1) | codes %.2f -> %.2f bits per weight | file at ~%.1f%% of its size (sub-blocks whose law was recovered: %d of %d)" % (
                    os.path.basename(p), ty, r["n"], r["tensors"], r["bits"], 100 * r["zero"], 100 * r["within1"], 8.0 * CODEB[ty] / wpb, r["bits"], 100 * newb / bs, r["fits"], r["subs"]), flush=True)
        shutil.rmtree(DL, ignore_errors=True)
    print("WHY DONE")
