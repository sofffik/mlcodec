"""A mixture of experts built from fine-tunes of one base: how much do its experts take when stored as exact differences?
For every tensor of the MoE (as bfloat16): its partner in the base model (expert e's w1/w3/w2 <-> the base's
gate_proj/up_proj/down_proj; everything else by name), then the cost of the tensor (a) alone, (b) against the base,
(c) against the same tensor of expert 0 (for experts 1..n-1), with mlcodec fast/compact and as the fixed-width
ladder a card can rebuild without a decoder. Every coded tensor is decoded and compared. Results appended to OUT.
usage: moe_delta.py <moe repo> <base repo>"""
import itertools, json, os, re, struct, sys, time
import numpy as np
import mlcodec
OUT = os.environ.get("MOE_OUT", "/content/moe_results.txt")
def say(s=""):
    print(s, flush=True); open(OUT, "a").write(s + "\n")
NP_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
def files(repo):
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    return sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".safetensors") and "/" not in s.rfilename)
def load(repo):
    from huggingface_hub import hf_hub_download
    out = {}; kinds = set()
    for fn in files(repo):
        path = hf_hub_download(repo, fn)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        mm = np.memmap(path, np.uint8, "r")
        for k in h:
            if k == "__metadata__" or h[k]["dtype"] not in NP_DT: continue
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
def counts(v, r):
    d = np.abs((ordn(v).astype(np.int32) - ordn(r).astype(np.int32)).astype(np.int16).astype(np.int32))
    return np.array([d.size, (d != 0).sum(), (d > 1).sum(), (d > 7).sum(), (d > 127).sum()], np.int64)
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
def code(v, r):
    a = v.view(np.float16); rr = None if r is None else r.view(np.float16); out = []
    for lv in (0, 1):
        b = mlcodec.compress(a, rr, level=lv); back = mlcodec.decompress(b, np.dtype(np.float16), a.shape, ref=rr)
        assert np.asarray(back).view(np.uint16).tobytes() == v.tobytes(); out.append(len(b))
    return out
MAP = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
moe_repo, base_repo = sys.argv[1], sys.argv[2]
say("machine: %d CPU threads; mlcodec %s" % (os.cpu_count(), mlcodec.__version__))
t0 = time.time(); moe, mk = load(moe_repo); base, bk = load(base_repo)
say("\n######## %s (%s, %d tensors) against %s (%s, %d tensors); downloads %.0f s ########" % (moe_repo, mk, len(moe), base_repo, bk, len(base), time.time() - t0))
G = {g: {"n": 0, "alone": [0, 0], "base": [0, 0], "base_cnt": np.zeros(5, np.int64), "sib": [0, 0], "sib_cnt": np.zeros(5, np.int64), "best": [0, 0], "best_cnt": np.zeros(5, np.int64)} for g in ("experts", "shared", "router and new")}
nexp = 0
for k in sorted(moe):
    m = re.match(r"(.*\.layers\.\d+)\.block_sparse_moe\.experts\.(\d+)\.(w[123])\.weight$", k)
    if m:
        grp = "experts"; e = int(m.group(2)); nexp = max(nexp, e + 1)
        bkey = "%s.mlp.%s.weight" % (m.group(1), MAP[m.group(3)]); skey = "%s.block_sparse_moe.experts.0.%s.weight" % (m.group(1), m.group(3)) if e else None
    else:
        grp = "shared"; bkey = k; skey = None
    v = bits(moe[k]); b = bits(base[bkey]) if bkey in base else None
    if b is not None and b.size != v.size: b = None
    if b is None: grp = "router and new"
    g = G[grp]; g["n"] += v.size
    al = code(v, None); g["alone"][0] += al[0]; g["alone"][1] += al[1]
    if b is not None:
        cb = counts(v, b); g["base_cnt"] += cb; db = code(v, b); g["base"][0] += db[0]; g["base"][1] += db[1]
        best_c, best_d = cb, db
        if skey is not None and skey in moe:
            s = bits(moe[skey]); cs = counts(v, s); ds = code(v, s); g["sib_cnt"] += cs; g["sib"][0] += ds[0]; g["sib"][1] += ds[1]
            if ds[1] < db[1]: best_c, best_d = cs, ds
        else:
            g["sib_cnt"] += cb; g["sib"][0] += db[0]; g["sib"][1] += db[1]
        g["best_cnt"] += best_c; g["best"][0] += best_d[0]; g["best"][1] += best_d[1]
    else:
        for key in ("base", "sib", "best"): g[key][0] += al[0]; g[key][1] += al[1]
        for key in ("base_cnt", "sib_cnt", "best_cnt"): g[key] += np.array([v.size, v.size, v.size, v.size, v.size])
say("experts per layer: %d; %.0f s" % (nexp, time.time() - t0))
tot_raw = sum(g["n"] for g in G.values()) * 2.0; tot = {"alone": [0, 0], "base": [0, 0], "best": [0, 0]}; tot_lad = {"base": 0.0, "best": 0.0}
for name, g in G.items():
    if not g["n"]: continue
    raw = g["n"] * 2.0; lb = ladder(g["base_cnt"]); lbest = ladder(g["best_cnt"])
    say("  %-15s %6.0f M values (%4.1f%% of the model): alone fast %.1f%% compact %.1f%% | against the base fast %.1f%% compact %.1f%%, card ladder %s %.1f%% | against the base or expert 0, whichever is smaller: compact %.1f%%, ladder %.1f%%" % (
        name, g["n"] / 1e6, 100 * g["n"] * 2 / tot_raw, 100 * g["alone"][0] / raw, 100 * g["alone"][1] / raw, 100 * g["base"][0] / raw, 100 * g["base"][1] / raw,
        "-".join(map(str, lb[1])), 100 * lb[0] / raw, 100 * g["best"][1] / raw, 100 * lbest[0] / raw))
    c = g["base_cnt"]
    if c[0]: say("                  steps to the base: unchanged %.1f%%, within 1 %.1f%%, within 7 %.1f%%, within 127 %.1f%%" % (100 - 100.0 * c[1] / c[0], 100 - 100.0 * c[2] / c[0], 100 - 100.0 * c[3] / c[0], 100 - 100.0 * c[4] / c[0]))
    for key in tot: tot[key][0] += g[key][0]; tot[key][1] += g[key][1]
    tot_lad["base"] += lb[0]; tot_lad["best"] += lbest[0]
say("  == whole MoE (%.1f GB as bfloat16): alone compact %.1f%%; with the base already present: compact %.1f%% (best of base / expert 0: %.1f%%); on a card without a decoder, ladder %.1f%% (best %.1f%%)" % (
    tot_raw / 1e9, 100 * tot["alone"][1] / tot_raw, 100 * tot["base"][1] / tot_raw, 100 * tot["best"][1] / tot_raw, 100 * tot_lad["base"] / tot_raw, 100 * tot_lad["best"] / tot_raw))
say("     in units of one base model (%.1f GB): MoE as it is %.2f; base + MoE stored against it, compact %.2f, card ladder %.2f" % (
    sum(1 for _ in base) and sum(e[2] - e[1] for e in base.values()) / 1e9 * (1 if bk == "BF16" else 0.5), tot_raw / (sum(e[2] - e[1] for e in base.values()) * (1 if bk == "BF16" else 0.5)),
    1 + tot["best"][1] / (sum(e[2] - e[1] for e in base.values()) * (1 if bk == "BF16" else 0.5)), 1 + tot_lad["best"] / (sum(e[2] - e[1] for e in base.values()) * (1 if bk == "BF16" else 0.5))))
say("ALL DONE (%.0f s)" % (time.time() - t0))
