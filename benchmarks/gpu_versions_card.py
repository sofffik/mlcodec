"""Many versions of one model on one card, measured on a real card with real fine-tunes.
The base stays on the card. A version is a LADDER of fixed-width streams of steps (ordered-integer differences to the
base): every value has a short code; a value that does not fit takes the next entry of the next, wider stream, in order,
so no positions are stored. Tensors identical to the base take nothing. The card rebuilds the version with plain tensor
arithmetic (no entropy decoder). Every version is rebuilt on the card and compared bit for bit, and taken away again.
Rungs: 1 bit (changed or not), 2 bits (0, +1, -1, next), 4 bits (-7..7, next), 8 bits (-127..127, next), 16 bits.
Results are appended to /content/card_results.txt line by line."""
import itertools, json, os, struct, sys, time
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import mlcodec
OUT = "/content/card_results.txt"
def say(s=""):
    print(s, flush=True); open(OUT, "a").write(s + "\n")
dev = torch.device("cuda"); NP_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
def load(repo):
    """float tensors of model.safetensors as bfloat16 bit patterns (float32 / float16 are cast, as a server would): {name: uint16 array}"""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, "model.safetensors")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    mm = np.memmap(path, np.uint8, "r"); out = {}; kinds = set()
    for k in sorted((k for k in h if k != "__metadata__" and h[k]["dtype"] in NP_DT), key=lambda k: h[k]["data_offsets"][0]):
        a, b = h[k]["data_offsets"]; x = np.frombuffer(mm[8 + n + a:8 + n + b], NP_DT[h[k]["dtype"]]); kinds.add(h[k]["dtype"])
        if h[k]["dtype"] == "F16": x = x.astype(np.float32)
        if x.dtype == np.float32:
            u = x.view(np.uint32).astype(np.uint64); x = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        out[k] = np.ascontiguousarray(x)
    return out, "+".join(sorted(kinds)), path
def ordn(u): return (u ^ np.where(u >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.uint16)
def sync(): torch.cuda.synchronize()
STEP = 1 << 24
def ord_(v): v.bitwise_xor_(torch.bitwise_and(torch.bitwise_right_shift(v, 15), 0x7FFF))

# ---- packing on the CPU (once, when a version is stored) ----
def far_of(d, w):
    if w == 1: return d != 0
    lim = {2: 1, 4: 7, 8: 127}[w]; return (d > lim) | (d < -lim)
def pack_level(d, w):
    if w == 16: return d.astype(np.int16), d[:0]
    far = far_of(d, w)
    if w == 1: return np.packbits(far, bitorder="little"), d[far]
    if w == 8: b = d.astype(np.int8); b[far] = -128; return b, d[far]
    if w == 4:
        c = (np.clip(d, -7, 7) + 7).astype(np.uint8); c[far] = 15
        if c.size & 1: c = np.append(c, np.uint8(7))
        return (c[0::2] | (c[1::2] << 4)).astype(np.uint8), d[far]
    c = np.zeros(d.size, np.uint8); c[d == 1] = 1; c[d == -1] = 2; c[far] = 3
    pad = (-c.size) % 4
    if pad: c = np.append(c, np.zeros(pad, np.uint8))
    return (c[0::4] | (c[1::4] << 2) | (c[2::4] << 4) | (c[3::4] << 6)).astype(np.uint8), d[far]
def pack(d, widths):
    levels = []; cur = d
    for w in widths:
        s, rest = pack_level(cur, w); levels.append((w, s, cur.size)); cur = rest
        if not cur.size: break
    return levels
LADDERS = [tuple(c) + (16,) for r in range(5) for c in itertools.combinations((1, 2, 4, 8), r)]
def cost(counts, ws):
    """bytes of a ladder, from the counts of values above each rung's limit"""
    n, c0, g1, g7, g127 = counts; above = {1: c0, 2: g1, 4: g7, 8: g127}; left = n; total = 0.0
    for w in ws:
        total += left * w / 8
        if w == 16: break
        left = above[w]
    return total
# ---- unpacking on the card ----
AR8 = None
def unpack(s, w, lo, hi):
    """entries lo..hi of a level: (steps as an int16 card tensor, mask of the entries that continue in the next level or None)"""
    global AR8
    if w == 16: return s[lo:hi].clone(), None
    if w == 8: x = s[lo:hi].to(torch.int16); return x, x == -128
    if w == 4:
        p = s[lo // 2:(hi + 1) // 2]; x = torch.stack((torch.bitwise_and(p, 15), torch.bitwise_right_shift(p, 4)), 1).reshape(-1)[lo & 1:(lo & 1) + hi - lo].to(torch.int16)
        m = x == 15; x.sub_(7); return x, m
    if w == 2:
        p = s[lo // 4:(hi + 3) // 4]; q = torch.stack((torch.bitwise_and(p, 3), torch.bitwise_and(torch.bitwise_right_shift(p, 2), 3), torch.bitwise_and(torch.bitwise_right_shift(p, 4), 3), torch.bitwise_right_shift(p, 6)), 1).reshape(-1)[lo & 3:(lo & 3) + hi - lo]
        return (q == 1).to(torch.int16) - (q == 2).to(torch.int16), q == 3
    if AR8 is None: AR8 = torch.arange(8, device=dev, dtype=torch.uint8)
    p = s[lo // 8:(hi + 7) // 8]; m = torch.bitwise_and(torch.bitwise_right_shift(p.unsqueeze(1), AR8), 1).reshape(-1)[lo & 7:(lo & 7) + hi - lo].bool()
    return torch.zeros(hi - lo, dtype=torch.int16, device=dev), m
def inner_steps(levels):
    """all entries of levels[1], rebuilt on the card from the wider levels behind it"""
    prev = None
    for w, s, cnt in reversed(levels[1:]):
        out = torch.empty(cnt, dtype=torch.int16, device=dev); off = 0
        for i in range(0, cnt, STEP):
            hi = min(cnt, i + STEP); x, m = unpack(s, w, i, hi)
            if m is not None and prev is not None:
                k = int(m.sum())
                if k: x.masked_scatter_(m, prev[off:off + k]); off += k
            out[i:hi] = x
        prev = out
    return prev
def apply(work, segs, levels, sign):
    """adds (sign 1) or removes (sign -1) a version's steps, in place, on the changed tensors only (segs: their ranges in work)"""
    w, s, n = levels[0]; inner = inner_steps(levels) if len(levels) > 1 else None; off = 0; q = 0
    for a, b in segs:
        for i in range(a, b, STEP):
            hi = min(b, i + STEP); L = hi - i; x, m = unpack(s, w, q, q + L); q += L
            if m is not None and inner is not None:
                k = int(m.sum())
                if k: x.masked_scatter_(m, inner[off:off + k]); off += k
            v = work[i:hi]; ord_(v); v.add_(x, alpha=sign); ord_(v)

def one(base, base_cat, gb, repo, tot_gb):
    t0 = time.time(); ver, kinds, path = load(repo)
    segs = []; dparts = []; pos = 0; new_vals = 0; same_vals = 0; n_all = base_cat.size
    for k, b in base.items():
        v = ver.get(k)
        if v is not None and v.size == b.size:
            if v.tobytes() == b.tobytes(): same_vals += b.size
            else:
                segs.append((pos, pos + b.size)); dparts.append((ordn(v).astype(np.int32) - ordn(b).astype(np.int32)).astype(np.int16))
        pos += b.size
    for k, v in ver.items():
        if k not in base or base[k].size != v.size: new_vals += v.size
    missing = sum(b.size for k, b in base.items() if k not in ver or ver[k].size != b.size)
    say("  %s (stored as %s): tensors identical to the base %.1f%% of the values; new or resized tensors %.1f M values (kept as full tensors, not in the test)%s" % (
        repo, kinds, 100.0 * same_vals / n_all, new_vals / 1e6, "; base tensors without a partner %.1f M" % (missing / 1e6) if missing else ""))
    if not dparts:
        say("      nothing to store: the version is the base (0% of a full copy)"); return 0.0
    d = np.concatenate(dparts); del dparts; n = d.size
    counts = (n, int((d != 0).sum()), int(far_of(d, 2).sum()), int(far_of(d, 4).sum()), int(far_of(d, 8).sum()))
    cands = {ws: cost(counts, ws) for ws in LADDERS}; ws = min(cands, key=cands.get)
    full = (n_all + new_vals) * 2.0
    say("      changed tensors hold %.0f M values: unchanged %.1f%%, one step %.1f%%, 2-7 steps %.1f%%, 8-127 %.1f%%, more %.2f%%" % (
        n / 1e6, 100 - 100.0 * counts[1] / n, 100.0 * (counts[1] - counts[2]) / n, 100.0 * (counts[2] - counts[3]) / n, 100.0 * (counts[3] - counts[4]) / n, 100.0 * counts[4] / n))
    lv = pack(d, ws); nbytes = sum(s.nbytes for _, s, _ in lv); share = (nbytes + new_vals * 2.0) / full
    # the version itself, for checking, and as what a plain server would upload
    truth_np = base_cat.copy(); p2 = 0
    for k, b in base.items():
        v = ver.get(k)
        if v is not None and v.size == b.size: truth_np[p2:p2 + b.size] = v
        p2 += b.size
    comp = mlcodec.compress(truth_np.view(np.float16), base_cat.view(np.float16), level=0); comp1 = len(mlcodec.compress(truth_np.view(np.float16), base_cat.view(np.float16), level=1))
    glv = [(w, torch.from_numpy(s).to(dev), c) for w, s, c in lv]; truth = torch.from_numpy(truth_np.view(np.int16)).to(dev); sync()
    def go(sign): apply(gb, segs, glv, sign)
    go(1); ok1 = bool(torch.equal(gb, truth)); go(-1); del truth
    b2 = torch.from_numpy(base_cat.view(np.int16)).to(dev); ok2 = bool(torch.equal(gb, b2)); del b2
    tin = []; tout = []
    for _ in range(4):
        sync(); t = time.perf_counter(); go(1); sync(); tin.append(time.perf_counter() - t)
        sync(); t = time.perf_counter(); go(-1); sync(); tout.append(time.perf_counter() - t)
    # what a plain server does: the full version in pinned RAM, uploaded over the base
    pin = torch.from_numpy(truth_np.view(np.int16)).pin_memory(); tup = []
    spare = torch.empty_like(gb)
    for _ in range(4):
        sync(); t = time.perf_counter(); spare.copy_(pin); sync(); tup.append(time.perf_counter() - t)
    del spare, pin
    # mlcodec in RAM: decode on the CPU against the base, then upload
    tdec = 1e9
    for _ in range(2):
        t = time.perf_counter(); o = mlcodec.decompress(comp, np.dtype(np.float16), (n_all,), ref=base_cat.view(np.float16)); tdec = min(tdec, time.perf_counter() - t)
    okc = np.asarray(o).view(np.uint16).tobytes() == truth_np.tobytes(); del o, truth_np
    say("      on the card: ladder %s = %.1f%% of a full copy (%.0f MB; streams %s); version exact: %s, base restored: %s" % (
        "-".join(map(str, ws)), 100 * share, nbytes / 1e6, ", ".join("%d-bit x %.1f M" % (w, c / 1e6) for w, _, c in lv), ok1, ok2))
    say("      switch to this version: on the card %.0f ms (back %.0f ms) | full copy uploaded from pinned memory %.0f ms | mlcodec in RAM (fast %.1f%%, compact %.1f%%): CPU decode %.0f ms on %d threads + upload = %.0f ms, exact %s   [%.0f s]" % (
        1000 * min(tin), 1000 * min(tout), 1000 * min(tup), 100.0 * len(comp) / (n_all * 2), 100.0 * comp1 / (n_all * 2), 1000 * tdec, mlcodec.THREADS, 1000 * (tdec + min(tup)), okc, time.time() - t0))
    del glv, d, lv; torch.cuda.empty_cache()
    try: os.remove(path)
    except OSError: pass
    return share

FAMILIES = [("HuggingFaceTB/SmolLM2-360M", ["HuggingFaceTB/SmolLM2-360M-Instruct", "ShadyAdham0/smol-sft-test", "adiitya0929/SmolLM2-360M-WikiSQL-baseline", "trantam31/smollm2-360m-e2-pilot-lr1e-5",
                                           "trantam31/smollm2-360m-e2-pilot-lr5e-5", "trantam31/smollm2-360m-e2-pilot-lr1e-4", "saheedniyi/YarnGPT2", "unsloth/SmolLM2-360M"]),
            ("Qwen/Qwen2.5-0.5B", ["Qwen/Qwen2.5-0.5B-Instruct", "numind/NuExtract-1.5-tiny", "Qwen/Qwen2.5-Coder-0.5B"]),
            ("Qwen/Qwen2.5-1.5B", ["Qwen/Qwen2.5-1.5B-Instruct"])]
if len(sys.argv) > 1: FAMILIES = FAMILIES[:int(sys.argv[1])]
if os.environ.get("CARD_SMOKE"):                        # a self-check without downloads: synthetic base and versions that use every rung
    _r = np.random.default_rng(4); _base = {"t%d" % i: _r.integers(0, 65536, sz).astype(np.uint16) for i, sz in enumerate((70001, 5, 1 << 20, 333333, 4097))}
    def _ver(kind):
        out = {}
        for i, (k, b) in enumerate(_base.items()):
            o = ordn(b).astype(np.int32); g = np.random.default_rng(i)
            if kind == "light": o += (g.random(b.size) < 0.2) * g.choice(np.array([-2, -1, 1, 2]), b.size)
            elif kind == "heavy": o += np.rint(g.standard_normal(b.size) * 60).astype(np.int32)
            elif kind == "mixed": o += np.where(g.random(b.size) < 0.5, 0, np.rint(g.standard_normal(b.size) * (1, 3, 30, 300, 3000)[i]).astype(np.int32))
            if kind != "same" and i == 1: o = ordn(b).astype(np.int32)            # one tensor left identical
            out[k] = ordn((o & 0xFFFF).astype(np.uint16))
        if kind == "mixed": out["extra"] = np.zeros(1000, np.uint16); out["t4"] = np.zeros(10, np.uint16)   # a new tensor and a resized one
        return out
    def load(repo): return (_base if repo == "base" else _ver(repo)), "BF16", "/nonexistent"
    FAMILIES = [("base", ["light", "heavy", "mixed", "same"])]; OUT = os.environ["CARD_SMOKE"]
tot_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
say("card: %s, %.1f GB; torch %s; mlcodec %s; CPU threads %d; RAM %.0f GB" % (torch.cuda.get_device_name(0), tot_gb, torch.__version__, mlcodec.__version__, os.cpu_count(), (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9) if hasattr(os, "sysconf") else 0))
x = torch.zeros(1 << 24, dtype=torch.int16, device=dev)
for _ in range(20): x.add_(1)
sync(); del x
for base_repo, fts in FAMILIES:
    try:
        base, kinds, _ = load(base_repo); base_cat = np.concatenate(list(base.values())); gb = torch.from_numpy(base_cat.view(np.int16)).to(dev)
        say("\n######## base %s (%s): %.0f M values, %.2f GB as bfloat16 ########" % (base_repo, kinds, base_cat.size / 1e6, base_cat.size * 2 / 1e9))
    except Exception as e:
        say("base %s FAILED: %r" % (base_repo, e)); continue
    shares = []
    for repo in fts:
        try: shares.append((repo, one(base, base_cat, gb, repo, tot_gb)))
        except Exception as e:
            say("  %s FAILED: %r" % (repo, e)); torch.cuda.empty_cache()
    full = base_cat.size * 2 / 1e9; room = tot_gb * 0.95 - full
    real = [s for _, s in shares if 0 < s < 0.99]
    if real:
        say("  == beside the base on this %.1f GB card (weights only, 5%% kept free): full copies %d; versions like the lightest here (%.1f%%) %d; like the median (%.1f%%) %d; like the heaviest (%.1f%%) %d" % (
            tot_gb, int(room / full), 100 * min(real), int(room / (full * min(real))), 100 * float(np.median(real)), int(room / (full * float(np.median(real)))), 100 * max(real), int(room / (full * max(real)))))
    del gb, base, base_cat; torch.cuda.empty_cache()
say("ALL DONE")
