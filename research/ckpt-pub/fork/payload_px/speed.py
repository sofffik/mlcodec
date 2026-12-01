"""Old codec (commit be94bd3) against the prototype (block mode 5: sign flip + bit length + two bits in one symbol), both built
from source on this machine with the same compiler, on rows of ULPack's Table 2. Compact profile, ONE thread, the codec's own
test program (it checks the bit-exact round trip itself). Tensors of a pair are written out as raw chunks of at most 512 MB.
usage: speed.py <work dir> <plan: x86 | arm>"""
import os, re, subprocess, sys, time
import numpy as np, torch
WORK, PLAN = sys.argv[1], sys.argv[2]; H = "https://huggingface.co"; HERE = os.path.dirname(os.path.abspath(__file__)); CH = 512 << 20
def get(url, name):
    p = os.path.join(WORK, name)
    if not os.path.exists(p) and subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, url]).returncode != 0: raise RuntimeError("download failed: " + url)
    return p
def load(path):
    try: return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception: return torch.load(path, map_location="cpu", weights_only=True)
def raw(x): x = x.contiguous().reshape(-1); return x.view({2: torch.int16, 4: torch.int32}[x.element_size()]).numpy()
def run(ver, W, tp, rp):
    o = subprocess.run([os.path.join(HERE, "fdl4_" + ver), str(W), tp, rp, "1", "2", "1"], capture_output=True, text=True).stdout
    m = re.search(r"bytes=(\d+) pct=[\d.]+ enc_MBps=(\d+) dec_MBps=(\d+).*BIT-EXACT", o)
    if not m: raise RuntimeError("codec run failed: " + o[-200:])
    return int(m.group(1)), float(m.group(2)), float(m.group(3))
def pair(pa, pb, label, extra):
    R, T = load(pa), load(pb); t0 = time.time()
    keys = [k for k, v in T.items() if torch.is_tensor(v) and v.is_floating_point() and k in R and R[k].shape == v.shape and R[k].dtype == v.dtype and v.numel() > 0 and v.element_size() in (2, 4)]
    res = {"old": [0, 0.0, 0.0], "new": [0, 0.0, 0.0]}; total = 0; tp, rp = os.path.join(WORK, "t.raw"), os.path.join(WORK, "r.raw")
    for W in (16, 32):
        ks = [k for k in keys if T[k].element_size() * 8 == W]; i = 0
        while i < len(ks):
            size = 0
            with open(tp, "wb") as ft, open(rp, "wb") as fr:
                while i < len(ks) and (size == 0 or size + T[ks[i]].numel() * W // 8 <= CH):
                    a, b = raw(T[ks[i]]), raw(R[ks[i]])
                    for s in range(0, a.size, 1 << 24): ft.write(a[s:s + (1 << 24)].tobytes()); fr.write(b[s:s + (1 << 24)].tobytes())
                    size += a.nbytes; i += 1
            for ver in ("old", "new"):
                n, e, d = run(ver, W, tp, rp); res[ver][0] += n; res[ver][1] += size / 1e6 / e; res[ver][2] += size / 1e6 / d
            total += size
    os.remove(tp); os.remove(rp); o, n = res["old"], res["new"]
    print("   %-22s %5.2f GB | old %.4f  %4.0f / %4.0f MB/s | prototype %.4f  %4.0f / %4.0f MB/s | size %+.2f points (%+.2f%%), encode x%.2f, decode x%.2f | %s | %.0f s" % (
        label, total / 1e9, o[0] / total, total / 1e6 / o[1], total / 1e6 / o[2], n[0] / total, total / 1e6 / n[1], total / 1e6 / n[2],
        100 * (n[0] - o[0]) / total, 100 * (n[0] / o[0] - 1), o[1] / n[1], o[2] / n[2], extra, time.time() - t0), flush=True); del R, T
def bloom(step): return get("%s/bigscience/bloom-intermediate/resolve/global_step%d/pytorch_model_00036-of-00072.bin" % (H, step), "bloom_%d.bin" % step)
print("compact profile, 1 thread, both versions built here; every chunk decoded and compared by the test program", flush=True)
a, b = get(H + "/LLM360/Amber/resolve/ckpt_100/pytorch_model-00002-of-00002.bin", "amber_100.bin"), get(H + "/LLM360/Amber/resolve/ckpt_101/pytorch_model-00002-of-00002.bin", "amber_101.bin")
pair(a, b, "Amber ckpt_100->101", "ULPack 0.4167"); os.remove(a); os.remove(b)
if PLAN == "x86":
    a, b = get(H + "/google/multiberts-seed_0-step_80k/resolve/main/pytorch_model.bin", "mb_80.bin"), get(H + "/google/multiberts-seed_0-step_100k/resolve/main/pytorch_model.bin", "mb_100.bin")
    pair(a, b, "MultiBERTs 80k->100k", "ULPack 0.7920"); os.remove(a); os.remove(b)
a, b = bloom(90000), bloom(91000); pair(a, b, "BLOOM 90k->91k", "ULPack 0.3294"); os.remove(b)
if PLAN == "x86":
    b = bloom(85000); pair(b, a, "BLOOM 85k->90k", "ULPack 0.4157"); os.remove(b)
    b = bloom(80000); pair(b, a, "BLOOM 80k->90k", "ULPack 0.4605"); os.remove(b)
os.remove(a)
a, b = bloom(20000), bloom(30000); pair(a, b, "BLOOM 20k->30k", "ULPack 0.6348"); os.remove(b)
if PLAN == "x86":
    b = bloom(10000); pair(b, a, "BLOOM 10k->20k", "ULPack 0.6682"); os.remove(b)
os.remove(a); print("DONE speed")
