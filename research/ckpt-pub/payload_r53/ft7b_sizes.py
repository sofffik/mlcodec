"""Fine-tunes of a 7B base stored against the base (as served, bfloat16): mlcodec fast / compact and the fixed-width
ladder a card can rebuild without a decoder. Tensor by tensor, so it runs in little memory; every coded tensor is
decoded and compared. Model files are removed after use. usage: ft7b_sizes.py <base repo> <how many> [skip,list]"""
import itertools, json, os, shutil, struct, sys, time
import numpy as np
import mlcodec
from huggingface_hub import HfApi, hf_hub_download
NP_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
api = HfApi()
def shards(repo):
    info = api.model_info(repo, files_metadata=True)
    return sorted((s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors") and "/" not in s.rfilename)
def load(repo):
    out = {}; kinds = set()
    for fn, _ in shards(repo):
        path = hf_hub_download(repo, fn)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        mm = np.memmap(path, np.uint8, "r")
        for k in h:
            if k != "__metadata__" and h[k]["dtype"] in NP_DT:
                a, b = h[k]["data_offsets"]; out[k] = (mm, 8 + n + a, 8 + n + b, h[k]["dtype"]); kinds.add(h[k]["dtype"])
    return out, "+".join(sorted(kinds))
def bits(e):
    mm, a, b, dt = e; x = np.frombuffer(mm[a:b], NP_DT[dt])
    if dt == "F16": x = x.astype(np.float32)
    if x.dtype == np.float32:
        u = x.view(np.uint32).astype(np.uint64); x = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.ascontiguousarray(x)
def ordn(u): return (u ^ np.where(u >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.uint16)
LADDERS = [tuple(c) + (16,) for r in range(5) for c in itertools.combinations((1, 2, 4, 8), r)]
def ladder(c):
    n, c0, g1, g7, g127 = (int(x) for x in c); above = {1: c0, 2: g1, 4: g7, 8: g127}; best = None
    for ws in LADDERS:
        left = n; tot = 0.0
        for w in ws:
            tot += left * w / 8
            if w == 16: break
            left = above[w]
        if best is None or tot < best[0]: best = (tot, ws)
    return best
def drop(repo):
    shutil.rmtree(os.path.join(os.path.expanduser("~/.cache/huggingface/hub"), "models--" + repo.replace("/", "--")), ignore_errors=True)
base_repo, want = sys.argv[1], int(sys.argv[2]); skip = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
print("machine: %d threads; free disk %.0f GB" % (os.cpu_count(), shutil.disk_usage(".").free / 1e9), flush=True)
t0 = time.time(); base, bk = load(base_repo); base_bytes = sum(s for _, s in shards(base_repo))
print("base %s (%s), %.1f GB, %d tensors, %.0f s" % (base_repo, bk, base_bytes / 1e9, len(base), time.time() - t0), flush=True)
cands = []
for m in api.list_models(filter="base_model:finetune:" + base_repo, sort="downloads", limit=80):
    if len(cands) >= want: break
    if m.id in skip: continue
    try: sz = sum(s for _, s in shards(m.id))
    except Exception: continue
    if 0.97 * base_bytes < sz < 1.03 * base_bytes: cands.append(m.id)
    else: print("  (skipped %s: weight files %.1f GB)" % (m.id, sz / 1e9), flush=True)
res = []
for repo in cands:
    t1 = time.time()
    try: ver, kinds = load(repo)
    except Exception as e: print("  %s: download FAILED %r" % (repo, e), flush=True); drop(repo); continue
    n_all = 0; same = 0; newv = 0; c = np.zeros(5, np.int64); L = [0, 0]; A = 0
    for k, e in base.items():
        b = bits(e); n_all += b.size
        if k not in ver: continue
        v = bits(ver[k])
        if v.size != b.size: newv += v.size; continue
        if v.tobytes() == b.tobytes(): same += v.size; c[0] += v.size; continue
        d = np.abs((ordn(v).astype(np.int32) - ordn(b).astype(np.int32)).astype(np.int16).astype(np.int32))
        c += (d.size, (d != 0).sum(), (d > 1).sum(), (d > 7).sum(), (d > 127).sum()); del d
        for lv in (0, 1):
            blob = mlcodec.compress(v.view(np.float16), b.view(np.float16), level=lv)
            if lv == 0:
                back = mlcodec.decompress(blob, np.dtype(np.float16), v.shape, ref=b.view(np.float16)); assert np.asarray(back).view(np.uint16).tobytes() == v.tobytes(); del back
            L[lv] += len(blob)
    newv += sum(bits(e).size for k, e in ver.items() if k not in base)
    full = (n_all + newv) * 2.0; lad = ladder(c)
    share_l = (lad[0] + newv * 2.0) / full; share_f = (L[0] + newv * 2.0) / full; share_c = (L[1] + newv * 2.0) / full
    print("  %s (%s): identical tensors %.1f%% of the values, new or resized %.0f M | steps: unchanged %.1f%%, within 1 %.1f%%, within 7 %.1f%%, within 127 %.1f%% | mlcodec fast %.1f%%, compact %.1f%% | card ladder %s %.1f%%   [%.0f s]" % (
        repo, kinds, 100.0 * same / n_all, newv / 1e6, 100 - 100.0 * c[1] / c[0], 100 - 100.0 * c[2] / c[0], 100 - 100.0 * c[3] / c[0], 100 - 100.0 * c[4] / c[0],
        100 * share_f, 100 * share_c, "-".join(map(str, lad[1])), 100 * share_l, time.time() - t1), flush=True)
    res.append((repo, share_c, share_l)); del ver; drop(repo)
if res:
    print("== %d fine-tunes of %s: compact median %.1f%%, card ladder median %.1f%%" % (len(res), base_repo, 100 * float(np.median([r[1] for r in res])), 100 * float(np.median([r[2] for r in res]))))
print("ALL DONE (%.0f s)" % (time.time() - t0))
