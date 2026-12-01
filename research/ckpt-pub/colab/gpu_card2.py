"""Many versions of one LARGE model on one card (lean on host memory and card memory; sharded checkpoints).
Same method as gpu_card.py: the base stays on the card, a version is a ladder of fixed-width streams of steps with the
exceptions taken in order, tensors identical to the base take nothing, the card rebuilds the version with plain tensor
arithmetic. Every version is rebuilt on the card, compared bit for bit tensor by tensor, and taken away again.
usage: gpu_card2.py <base repo> <how many fine-tunes to look for> [explicit fine-tune repos ...]
Results are appended to /content/card2_results.txt line by line."""
import itertools, json, os, struct, sys, time
import numpy as np, torch
if os.name == "nt": sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec
OUT = os.environ.get("CARD_OUT", "/content/card2_results.txt")
def say(s=""):
    print(s, flush=True); open(OUT, "a").write(s + "\n")
dev = torch.device("cuda"); NP_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
def shard_names(repo):
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    return sorted((s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors") and "/" not in s.rfilename and (s.rfilename.startswith("model") or s.rfilename == "pytorch_model.safetensors"))
def load(repo):
    """float tensors of every weight shard as bfloat16 bit patterns: {name: uint16 array}. bfloat16 files stay on disk (memory-mapped)."""
    from huggingface_hub import hf_hub_download
    out = {}; kinds = set(); paths = []
    for fn, _ in shard_names(repo):
        path = hf_hub_download(repo, fn); paths.append(path)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        mm = np.memmap(path, np.uint8, "r")
        for k in sorted((k for k in h if k != "__metadata__" and h[k]["dtype"] in NP_DT), key=lambda k: h[k]["data_offsets"][0]):
            a, b = h[k]["data_offsets"]; x = np.frombuffer(mm[8 + n + a:8 + n + b], NP_DT[h[k]["dtype"]]); kinds.add(h[k]["dtype"])
            if h[k]["dtype"] == "F16": x = x.astype(np.float32)
            if x.dtype == np.float32:
                u = x.view(np.uint32).astype(np.uint64); x = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
            out[k] = x
    return out, "+".join(sorted(kinds)), paths
def ordn(u): return (u ^ np.where(u >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.uint16)
def sync(): torch.cuda.synchronize()
STEP = 1 << 24
def ord_(v): v.bitwise_xor_(torch.bitwise_and(torch.bitwise_right_shift(v, 15), 0x7FFF))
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
    n, c0, g1, g7, g127 = counts; above = {1: c0, 2: g1, 4: g7, 8: g127}; left = n; total = 0.0
    for w in ws:
        total += left * w / 8
        if w == 16: break
        left = above[w]
    return total
AR8 = None
def unpack(s, w, lo, hi):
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
    w, s, n = levels[0]; inner = inner_steps(levels) if len(levels) > 1 else None; off = 0; q = 0
    for a, b in segs:
        for i in range(a, b, STEP):
            hi = min(b, i + STEP); L = hi - i; x, m = unpack(s, w, q, q + L); q += L
            if m is not None and inner is not None:
                k = int(m.sum())
                if k: x.masked_scatter_(m, inner[off:off + k]); off += k
            v = work[i:hi]; ord_(v); v.add_(x, alpha=sign); ord_(v)
def same_on_card(gb, tensors):
    """is the card tensor equal to these host tensors (name order of the base), compared piece by piece?"""
    pos = 0
    for x in tensors:
        for i in range(0, x.size, STEP << 1):
            c = torch.from_numpy(np.ascontiguousarray(x[i:i + (STEP << 1)]).view(np.int16)).to(dev)
            if not torch.equal(gb[pos + i:pos + i + c.numel()], c): return False
        pos += x.size
    return True

def one(base, gb, repo):
    t0 = time.time(); ver, kinds, paths = load(repo); n_all = sum(b.size for b in base.values())
    segs = []; dparts = []; pos = 0; same_vals = 0; target = []; c0b = c1b = 0; tdec = 0.0; okc = True
    tot = np.zeros(5, np.int64); oncard = 0                    # counts over the WHOLE model; the card test uses the tensors that fit (ONCARD)
    for k, b in base.items():
        v = ver.get(k)
        if v is not None and v.size == b.size:
            if k in ONCARD: target.append(v)
            if v.tobytes() == b.tobytes(): same_vals += b.size
            else:
                dd = (ordn(v).astype(np.int32) - ordn(b).astype(np.int32)).astype(np.int16)
                tot += (dd.size, int((dd != 0).sum()), int(far_of(dd, 2).sum()), int(far_of(dd, 4).sum()), int(far_of(dd, 8).sum()))
                if k in ONCARD: segs.append((pos, pos + b.size)); dparts.append(dd); oncard += b.size
                del dd
                bb = np.ascontiguousarray(b).view(np.float16); vv = np.ascontiguousarray(v).view(np.float16)       # mlcodec in RAM, for scale: sizes of both profiles, decode time of the fast one
                c = mlcodec.compress(vv, bb, level=0); c0b += len(c); c1b += len(mlcodec.compress(vv, bb, level=1))
                t = time.perf_counter(); o = mlcodec.decompress(c, np.dtype(np.float16), vv.shape, ref=bb); tdec += time.perf_counter() - t
                okc = okc and np.asarray(o).view(np.uint16).tobytes() == v.tobytes(); del o, c
        elif k in ONCARD: target.append(b)
        if k in ONCARD: pos += b.size
    new_vals = sum(v.size for k, v in ver.items() if k not in base or base[k].size != v.size)
    missing = sum(b.size for k, b in base.items() if k not in ver or ver[k].size != b.size)
    say("  %s (stored as %s): tensors identical to the base %.1f%% of the values; new or resized tensors %.1f M values (kept as full tensors, not in the test)%s" % (
        repo, kinds, 100.0 * same_vals / n_all, new_vals / 1e6, "; base tensors without a partner %.1f M" % (missing / 1e6) if missing else ""))
    share = 0.0
    if tot[0]:
        counts = tuple(int(x) for x in tot); n = counts[0]
        cands = {ws: cost(counts, ws) for ws in LADDERS}; ws = min(cands, key=cands.get); full = (n_all + new_vals) * 2.0
        say("      changed tensors hold %.0f M values: unchanged %.1f%%, one step %.1f%%, 2-7 steps %.1f%%, 8-127 %.1f%%, more %.2f%%" % (
            n / 1e6, 100 - 100.0 * counts[1] / n, 100.0 * (counts[1] - counts[2]) / n, 100.0 * (counts[2] - counts[3]) / n, 100.0 * (counts[3] - counts[4]) / n, 100.0 * counts[4] / n))
        nbytes = cands[ws]; share = (nbytes + new_vals * 2.0) / full
        part = "" if len(ONCARD) == len(base) else " [card test on the first %.0f%% of the values, the part that fits; switch times scaled to the whole model]" % (100.0 * len_on / n_all)
        if not dparts:
            say("      ladder %s = %.1f%% of a full copy (%.0f MB); no changed tensor in the part on the card" % ("-".join(map(str, ws)), 100 * share, nbytes / 1e6)); return share
        d = np.concatenate(dparts); del dparts; lv = pack(d, ws); del d; scale = n / max(1, oncard)
        glv = [(w, torch.from_numpy(s).to(dev), c) for w, s, c in lv]; del lv; sync()
        torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
        apply(gb, segs, glv, 1); sync(); work = torch.cuda.max_memory_allocated() - m0
        ok1 = same_on_card(gb, target); apply(gb, segs, glv, -1); ok2 = same_on_card(gb, [b for k, b in base.items() if k in ONCARD])
        tin = []; tout = []
        for _ in range(3):
            sync(); t = time.perf_counter(); apply(gb, segs, glv, 1); sync(); tin.append(time.perf_counter() - t)
            sync(); t = time.perf_counter(); apply(gb, segs, glv, -1); sync(); tout.append(time.perf_counter() - t)
        del glv; torch.cuda.empty_cache()
        # what a plain server does: the full version in pinned RAM, uploaded; measured on a piece and scaled to the whole model
        piece = min(len_on, 1 << 29); pin = torch.empty(piece, dtype=torch.int16).pin_memory(); spare = torch.empty(piece, dtype=torch.int16, device=dev); tup = []
        for _ in range(4):
            sync(); t = time.perf_counter(); spare.copy_(pin); sync(); tup.append(time.perf_counter() - t)
        del pin, spare; torch.cuda.empty_cache(); up = min(tup) * n_all / piece
        tin = [t * scale for t in tin]; tout = [t * scale for t in tout]
        say("      on the card: ladder %s = %.1f%% of a full copy (%.0f MB); version exact: %s, base restored: %s; working memory on the card during a switch %.0f MB%s" % ("-".join(map(str, ws)), 100 * share, nbytes / 1e6, ok1, ok2, work / 1e6, part))
        say("      switch to this version: on the card %.0f ms (back %.0f ms) | full copy uploaded from pinned memory %.0f ms (%.1f GB/s) | mlcodec in RAM (fast %.1f%%, compact %.1f%%): CPU decode %.0f ms on %d threads + upload = %.0f ms, exact %s   [%.0f s]" % (
            1000 * min(tin), 1000 * min(tout), 1000 * up, n_all * 2 / 1e9 / up, 100.0 * c0b / (n_all * 2), 100.0 * c1b / (n_all * 2), 1000 * tdec, mlcodec.THREADS, 1000 * (tdec + up), okc, time.time() - t0))
    else: say("      nothing to store: the version is the base (0% of a full copy)")
    del ver, target
    for p in paths:
        try: os.remove(os.path.realpath(p))
        except OSError: pass
    return share

def find_finetunes(base_repo, want, base_bytes):
    """fine-tunes of base_repo listed on the hub, most downloaded first, whose weight shards have the size of a 16-bit copy"""
    from huggingface_hub import HfApi
    api = HfApi(); out = []
    for m in api.list_models(filter="base_model:finetune:" + base_repo, sort="downloads", limit=60):
        if len(out) >= want: break
        try: sz = sum(s for _, s in shard_names(m.id))
        except Exception: continue
        if 0.97 * base_bytes < sz < 1.03 * base_bytes: out.append(m.id)
        else: say("  (skipped %s: weight files %.1f GB against %.1f GB)" % (m.id, sz / 1e9, base_bytes / 1e9))
    return out

if __name__ == "__main__" and not os.environ.get("CARD_IMPORT"):
    base_repo = sys.argv[1]; want = int(sys.argv[2]); fts = list(sys.argv[3:])
    tot_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    say("card: %s, %.1f GB; torch %s; mlcodec %s; CPU threads %d" % (torch.cuda.get_device_name(0), tot_gb, torch.__version__, mlcodec.__version__, os.cpu_count()))
    x = torch.zeros(1 << 24, dtype=torch.int16, device=dev)
    for _ in range(20): x.add_(1)
    sync(); del x
    base, kinds, _ = load(base_repo); n_all = sum(b.size for b in base.values())
    budget = float(os.environ.get("CARD_BASE_GB", tot_gb * 0.45)) * 1e9; acc = 0; ONCARD = set()
    for k, b in base.items():                                  # the base tensors that stay on the card: a prefix that leaves room for a version and the work
        if acc + b.size * 2 > budget: break
        ONCARD.add(k); acc += b.size * 2
    len_on = acc // 2; gb = torch.empty(len_on, dtype=torch.int16, device=dev); pos = 0
    for k, b in base.items():
        if k not in ONCARD: continue
        for i in range(0, b.size, STEP << 1):
            c = torch.from_numpy(np.ascontiguousarray(b[i:i + (STEP << 1)]).view(np.int16)).to(dev); gb[pos + i:pos + i + c.numel()] = c
        pos += b.size
    say("\n######## base %s (%s): %.0f M values, %.2f GB as bfloat16, %d tensors; on the card %.2f GB (%d tensors) ########" % (base_repo, kinds, n_all / 1e6, n_all * 2 / 1e9, len(base), len_on * 2 / 1e9, len(ONCARD)))
    if want: fts += [r for r in find_finetunes(base_repo, want, sum(s for _, s in shard_names(base_repo))) if r not in fts]
    skip = [x for x in os.environ.get("CARD_SKIP", "").split(",") if x]; fts = [r for r in fts if r not in skip]
    if skip: say("  (already measured in an earlier run, skipped: %s)" % ", ".join(skip))
    shares = []
    for repo in fts:
        try: shares.append(one(base, gb, repo))
        except Exception as e:
            import traceback; say("  %s FAILED: %r\n%s" % (repo, e, traceback.format_exc()[-600:])); torch.cuda.empty_cache()
    full = n_all * 2 / 1e9; room = tot_gb * 0.95 - full; real = [s for s in shares if 0 < s < 0.99]
    if real:
        say("  == beside the base on this %.1f GB card (weights only, 5%% kept free): full copies %d; versions like the lightest here (%.1f%%) %d; like the median (%.1f%%) %d; like the heaviest (%.1f%%) %d" % (
            tot_gb, int(room / full), 100 * min(real), int(room / (full * min(real))), 100 * float(np.median(real)), int(room / (full * float(np.median(real)))), 100 * max(real), int(room / (full * max(real)))))
    say("ALL DONE")
