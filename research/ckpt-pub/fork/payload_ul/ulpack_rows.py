"""Our codec on the rows of ULPack's Table 2 (arXiv 2610.14184), following their protocol: every floating-point tensor
of the target checkpoint coded against the same tensor of the preceding checkpoint, ONE thread, ratio = compressed
bytes / target payload bytes, mean over pairs. Their published numbers are printed next to ours.
usage: ulpack_rows.py <plan: bloom10k_1k | bloom5k | small> [work dir]"""
import os, subprocess, sys, time
import numpy as np, torch
import mlcodec
PLAN = sys.argv[1]; WORK = sys.argv[2] if len(sys.argv) > 2 else "."
H = "https://huggingface.co"
PUB = {  # ULPack, FM-Delta, ZipNN, XOR+zstd-19 (their Tables 2, 12, 13)
    "bloom10k": {20: (.6682, .7168, .6912, .6761), 30: (.6348, .6798, .6778, .6569), 40: (.6114, .6545, .6517, .6473), 50: (.5890, .6307, .6248, .6386),
                 60: (.5642, .6050, .6077, .6224), 70: (.5352, .5754, .5900, .6041), 80: (.5006, .5407, .5694, .5783), 90: (.4605, .5007, .5453, .5437)},
    "bloom5k": {20: (.6156, .6592, .6589, .6420), 30: (.5913, .6335, .6279, .6375), 40: (.5702, .6115, .6120, .6282), 50: (.5481, .5888, .5978, .6128),
                60: (.5229, .5633, .5830, .5945), 70: (.4928, .5332, .5648, .5712), 80: (.4568, .4973, .5432, .5407), 90: (.4157, .4567, .5162, .5029)},
    "bloom1k": {91: (.3294, .3716, .4515, .4170), 92: (.3255, .3677, .4482, .4135), 93: (.3216, .3639, .4451, .4097)},
    "amber": (.4167, .4660, .5152, .5053), "pythia": (.6012, .6412, .6791, .6861), "multiberts": (.7920, .8116, .8099, .8172)}
def get(url, name):
    p = os.path.join(WORK, name); t = time.time()
    r = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, url])
    if r.returncode != 0 or not os.path.exists(p): raise RuntimeError("download failed: " + url)
    print("      downloaded %s: %.2f GB in %.0f s" % (name, os.path.getsize(p) / 1e9, time.time() - t), flush=True); return p
def load(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    try: return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception: return torch.load(path, map_location="cpu", weights_only=True)
def bits(x):                                      # the raw bits of a tensor or array, as a numpy array
    if torch.is_tensor(x): x = x.contiguous().view({2: torch.int16, 4: torch.int32}[x.element_size()]).numpy()
    return np.ascontiguousarray(x).view({2: np.int16, 4: np.int32}[x.dtype.itemsize])
ZN = None
try:
    from zipnn import ZipNN
    ZN = ZipNN
except Exception: pass
def pair(ref_path, tgt_path, label, pub=None, zipnn=False, four=False):
    R, T = load(ref_path), load(tgt_path)
    keys = [k for k, v in T.items() if torch.is_tensor(v) and v.is_floating_point() and k in R and R[k].shape == v.shape and R[k].dtype == v.dtype and v.numel() > 0]
    raw = sum(T[k].numel() * T[k].element_size() for k in keys); dts = sorted({str(T[k].dtype).replace("torch.", "") for k in keys})
    out = {}
    for lv, name in ((0, "fast"), (1, "compact")):
        size = 0; te = td = 0.0; ok = True
        for k in keys:
            a, r = T[k].contiguous(), R[k].contiguous(); dt = str(a.dtype).replace("torch.", "")
            t = time.perf_counter(); c = mlcodec.compress(a, ref=r, threads=1, level=lv); te += time.perf_counter() - t
            t = time.perf_counter(); d = mlcodec.decompress(c, dt, tuple(a.shape), ref=r, threads=1); td += time.perf_counter() - t
            ok &= bool(np.array_equal(bits(d).reshape(-1), bits(a).reshape(-1))); size += len(c); del c, d
        out[name] = (size / raw, raw / 1e6 / te, raw / 1e6 / td, ok)
    line = "   %-22s %2d tensors %5.2f GB %s | ours fast %.4f (%4.0f / %4.0f MB/s)  compact %.4f (%4.0f / %4.0f MB/s)  exact: %s" % (
        label, len(keys), raw / 1e9, "+".join(dts), out["fast"][0], out["fast"][1], out["fast"][2], out["compact"][0], out["compact"][1], out["compact"][2], out["fast"][3] and out["compact"][3])
    if pub: line += " | published: ULPack %.4f  FM-Delta %.4f  ZipNN %.4f  XOR+zstd %.4f" % pub
    if four:
        te = td = 0.0
        for k in keys:
            a, r = T[k].contiguous(), R[k].contiguous(); t = time.perf_counter(); c = mlcodec.compress(a, ref=r, threads=4, level=0); te += time.perf_counter() - t
            t = time.perf_counter(); mlcodec.decompress(c, str(a.dtype).replace("torch.", ""), tuple(a.shape), ref=r, threads=4); td += time.perf_counter() - t
        line += " | ours fast, 4 threads: %.0f / %.0f MB/s" % (raw / 1e6 / te, raw / 1e6 / td)
    if zipnn and ZN is not None:
        try:
            size = 0; te = td = 0.0
            for k in keys:
                a, r = bits(T[k]), bits(R[k]); x = np.bitwise_xor(a, r); dt = "float32" if x.dtype.itemsize == 4 else "float16"   # their protocol: plain XOR residual, dtype hint
                z = ZN(bytearray_dtype=dt, threads=1); b = bytearray(x.tobytes()); t = time.perf_counter(); c = z.compress(b); te += time.perf_counter() - t
                t = time.perf_counter(); z.decompress(c); td += time.perf_counter() - t; size += len(c); del b, c, x
            line += " | ZipNN run here (XOR residual, 1 thread): %.4f (%.0f / %.0f MB/s)" % (size / raw, raw / 1e6 / te, raw / 1e6 / td)
        except Exception as e: line += " | ZipNN here failed: %r" % (repr(e)[:70],)
    print(line, flush=True); del R, T
    return out["fast"][0], out["compact"][0]
def mean(rows, pubs, title):
    if not rows: return
    f = np.mean([r[0] for r in rows]); c = np.mean([r[1] for r in rows]); p = np.mean(np.array(pubs), axis=0)
    print(">> %s, mean of %d pairs: ours fast %.4f, compact %.4f | published: ULPack %.4f  FM-Delta %.4f  ZipNN %.4f  XOR+zstd %.4f | ours compact vs ULPack %+.1f%%, vs ZipNN %+.1f%%" % (
        title, len(rows), f, c, p[0], p[1], p[2], p[3], 100 * (c / p[0] - 1), 100 * (c / p[2] - 1)), flush=True)
def bloom(step): return get("%s/bigscience/bloom-intermediate/resolve/global_step%d/pytorch_model_00036-of-00072.bin" % (H, step), "bloom_%d.bin" % step)
print("mlcodec %s; torch %s; ZipNN available: %s; plan %s" % (mlcodec.__version__, torch.__version__, ZN is not None, PLAN), flush=True)
if PLAN == "bloom10k_1k":
    print("BLOOM-176B shard 36, 10k spacing (reference = preceding checkpoint):"); rows = []; pubs = []; prev = bloom(10000)
    for s in range(20000, 90001, 10000):
        cur = bloom(s); rows.append(pair(prev, cur, "%dk -> %dk" % (s // 1000 - 10, s // 1000), PUB["bloom10k"][s // 1000], zipnn=(s == 90000), four=(s == 20000))); pubs.append(PUB["bloom10k"][s // 1000]); os.remove(prev); prev = cur
    mean(rows, pubs, "BLOOM 10k")
    print("BLOOM-176B shard 36, 1k spacing:"); rows = []; pubs = []
    for s in (91000, 92000, 93000):
        cur = bloom(s); rows.append(pair(prev, cur, "%dk -> %dk" % (s // 1000 - 1, s // 1000), PUB["bloom1k"][s // 1000], zipnn=(s == 91000))); pubs.append(PUB["bloom1k"][s // 1000]); os.remove(prev); prev = cur
    os.remove(prev); mean(rows, pubs, "BLOOM 1k")
elif PLAN == "bloom5k":
    print("BLOOM-176B shard 36, 5k spacing:"); rows = []; pubs = []
    for s in range(20000, 90001, 10000):
        a, b = bloom(s - 5000), bloom(s); rows.append(pair(a, b, "%dk -> %dk" % (s // 1000 - 5, s // 1000), PUB["bloom5k"][s // 1000])); pubs.append(PUB["bloom5k"][s // 1000]); os.remove(a); os.remove(b)
    mean(rows, pubs, "BLOOM 5k")
elif PLAN == "small":
    print("Amber-7B shard 2, ckpt_100 -> ckpt_101:")
    a, b = get(H + "/LLM360/Amber/resolve/ckpt_100/pytorch_model-00002-of-00002.bin", "amber_100.bin"), get(H + "/LLM360/Amber/resolve/ckpt_101/pytorch_model-00002-of-00002.bin", "amber_101.bin")
    mean([pair(a, b, "ckpt_100 -> ckpt_101", PUB["amber"], zipnn=True, four=True)], [PUB["amber"]], "Amber"); os.remove(a); os.remove(b)
    print("Pythia-70m, step 100k -> 101k:")
    a, b = get(H + "/EleutherAI/pythia-70m/resolve/step100000/model.safetensors", "py_100.safetensors"), get(H + "/EleutherAI/pythia-70m/resolve/step101000/model.safetensors", "py_101.safetensors")
    mean([pair(a, b, "100k -> 101k", PUB["pythia"], zipnn=True)], [PUB["pythia"]], "Pythia-70m"); os.remove(a); os.remove(b)
    print("MultiBERTs seed 0, 80k -> 100k (their table caption; the paper is ambiguous about which pairs):")
    a, b = get(H + "/google/multiberts-seed_0-step_80k/resolve/main/pytorch_model.bin", "mb_80.bin"), get(H + "/google/multiberts-seed_0-step_100k/resolve/main/pytorch_model.bin", "mb_100.bin")
    mean([pair(a, b, "80k -> 100k", PUB["multiberts"], zipnn=True)], [PUB["multiberts"]], "MultiBERTs"); os.remove(a); os.remove(b)
print("DONE " + PLAN)
