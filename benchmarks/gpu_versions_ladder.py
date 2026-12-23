"""Many versions of one model on one card, second form. The base stays on the card; a version is a LADDER of fixed-width
streams of steps (ordered-integer differences to the base): every value has a short code; a value that does not fit takes
the next entry of the next, wider stream, IN ORDER, so no positions are stored. The card rebuilds the version with plain
tensor arithmetic (unpack, fill in order, add): no entropy decoder. Checked bit for bit, both directions.
Ladders tried: 2-4-8-16 bits (2-bit codes: 0, +1, -1, 'look in the next stream'), 4-8-16, 8-16, 16.
usage: gpu_versions2.py base.safetensors version.safetensors [label]"""
import json, struct, sys, time
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import mlcodec
dev = torch.device("cuda"); NP_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
def load_bits(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    mm = np.memmap(path, np.uint8, "r"); parts = []
    for k in sorted((k for k in h if k != "__metadata__" and h[k]["dtype"] in NP_DT), key=lambda k: h[k]["data_offsets"][0]):
        a, b = h[k]["data_offsets"]; x = np.frombuffer(mm[8 + n + a:8 + n + b], NP_DT[h[k]["dtype"]])
        if h[k]["dtype"] == "F16": x = x.astype(np.float32)
        if x.dtype == np.float32:
            u = x.view(np.uint32).astype(np.uint64); x = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        parts.append(np.ascontiguousarray(x))
    return np.concatenate(parts)
def ordn(u): return (u ^ np.where(u >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.uint16)
def sync(): torch.cuda.synchronize()
CH = 1 << 24
def ord_(x):
    for i in range(0, x.numel(), CH):
        v = x[i:i + CH]; v.bitwise_xor_(torch.bitwise_and(torch.bitwise_right_shift(v, 15), 0x7FFF))

# ---- the ladder: packing on the CPU (done once, when a version is stored) ----
def pack_level(d, width):
    """d: int16 steps for this level. Returns (stream bytes as numpy, steps that did not fit, in order)."""
    if width == 16: return d.astype(np.int16), d[:0]
    if width == 8:
        far = (d > 127) | (d < -127); b = d.astype(np.int8); b[far] = -128; return b, d[far]
    if width == 4:
        far = (d > 7) | (d < -7); c = (np.clip(d, -7, 7) + 7).astype(np.uint8); c[far] = 15
        if c.size & 1: c = np.append(c, np.uint8(7))
        return (c[0::2] | (c[1::2] << 4)).astype(np.uint8), d[far]
    far = (d > 1) | (d < -1); c = np.zeros(d.size, np.uint8); c[d == 1] = 1; c[d == -1] = 2; c[far] = 3          # width 2
    pad = (-c.size) % 4
    if pad: c = np.append(c, np.zeros(pad, np.uint8))
    return (c[0::4] | (c[1::4] << 2) | (c[2::4] << 4) | (c[3::4] << 6)).astype(np.uint8), d[far]
def pack(d, widths):
    levels = []; cur = d
    for w in widths:
        s, rest = pack_level(cur, w); levels.append((w, s, cur.size)); cur = rest
        if not cur.size and w != widths[-1]: break
    return levels
def cost(d, widths):
    n = d.size; a = np.abs(d.astype(np.int32)); left = n; total = 0
    for w in widths:
        total += left * w / 8
        left = int((a > {2: 1, 4: 7, 8: 127, 16: 1 << 30}[w]).sum()) if w != 16 else 0
        if not left: break
    return total
# ---- unpacking on the card ----
def unpack(s, w, count, lo, hi):
    """steps lo..hi of a level as an int16 card tensor, with a mask of the entries that continue in the next level"""
    if w == 16: return s[lo:hi].clone(), None
    if w == 8: x = s[lo:hi].to(torch.int16); m = x == -128; return x, m
    if w == 4:
        p = s[lo // 2:(hi + 1) // 2]; both = torch.stack((torch.bitwise_and(p, 15), torch.bitwise_right_shift(p, 4)), 1).reshape(-1)[lo & 1:(lo & 1) + hi - lo].to(torch.int16)
        m = both == 15; both.sub_(7); return both, m
    p = s[lo // 4:(hi + 3) // 4]; q = torch.stack((torch.bitwise_and(p, 3), torch.bitwise_and(torch.bitwise_right_shift(p, 2), 3), torch.bitwise_and(torch.bitwise_right_shift(p, 4), 3), torch.bitwise_right_shift(p, 6)), 1).reshape(-1)[lo & 3:(lo & 3) + hi - lo]
    m = q == 3; x = (q == 1).to(torch.int16) - (q == 2).to(torch.int16); return x, m
def steps(levels):
    """the full list of steps of the top level, rebuilt on the card (levels: list of (width, card tensor, count))"""
    prev = None                                          # the already rebuilt steps of the level below the current one
    for w, s, cnt in reversed(levels[1:]):
        x, m = unpack(s, w, cnt, 0, cnt)
        if m is not None and prev is not None: x.masked_scatter_(m, prev)
        prev = x
    return prev
def apply(work, levels, sign):
    """adds (or removes) a version's steps to the ordered integers in work, in place, chunk by chunk"""
    w, s, n = levels[0]; inner = steps(levels) if len(levels) > 1 else None; off = 0
    step = CH - (CH % 4)
    for i in range(0, n, step):
        hi = min(n, i + step); x, m = unpack(s, w, n, i, hi)
        if m is not None and inner is not None:
            k = int(m.sum()); x.masked_scatter_(m, inner[off:off + k]); off += k
        work[i:hi].add_(x, alpha=sign)

def report(label, base, ver):
    n = base.size; mb = n * 2 / 1e6
    d = (ordn(ver).astype(np.int32) - ordn(base).astype(np.int32)).astype(np.int16); a = np.abs(d.astype(np.int32))
    print("\n== %s: %.0f M values, %.0f MB as bfloat16" % (label, n / 1e6, mb))
    print("   steps: unchanged %.1f%%, one step %.1f%%, 2-7 steps %.1f%%, 8-127 steps %.1f%%, more %.2f%%" % (100 * np.mean(a == 0), 100 * np.mean(a == 1), 100 * np.mean((a > 1) & (a <= 7)), 100 * np.mean((a > 7) & (a <= 127)), 100 * np.mean(a > 127)))
    comp = len(mlcodec.compress(ver.view(np.float16), base.view(np.float16), level=1))
    cands = {name: cost(d, ws) for name, ws in (("2-4-8-16", (2, 4, 8, 16)), ("4-8-16", (4, 8, 16)), ("8-16", (8, 16)), ("16", (16,)))}
    best = min(cands, key=cands.get); ws = tuple(int(x) for x in best.split("-"))
    print("   ladder cost, %% of a full copy: " + ", ".join("%s %.1f%%" % (k, 100 * v / (n * 2)) for k, v in cands.items()) + "  -> %s;  for scale: mlcodec compact in RAM %.1f%%" % (best, 100 * comp / (n * 2)))
    lv = pack(d, ws); nbytes = sum(s.nbytes for _, s, _ in lv)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
    gb = torch.from_numpy(base.view(np.int16)).to(dev); glv = [(w, torch.from_numpy(s).to(dev), c) for w, s, c in lv]; sync(); m1 = torch.cuda.memory_allocated()
    truth = torch.from_numpy(ver.view(np.int16)).to(dev)
    def go(sign):
        ord_(gb); apply(gb, glv, sign); ord_(gb)
    go(1); ok1 = bool(torch.equal(gb, truth)); del truth; go(-1); b2 = torch.from_numpy(base.view(np.int16)).to(dev); ok2 = bool(torch.equal(gb, b2)); del b2
    tin = []; tout = []
    for _ in range(4):
        sync(); t = time.perf_counter(); go(1); sync(); tin.append(time.perf_counter() - t)
        sync(); t = time.perf_counter(); go(-1); sync(); tout.append(time.perf_counter() - t)
    print("   on the card: %.0f MB = %.1f%% of a full copy (streams: %s); switch %.0f ms, back %.0f ms; version exact: %s, base restored: %s" % (
        nbytes / 1e6, 100 * nbytes / (n * 2), ", ".join("%d-bit x %.1f M" % (w, c / 1e6) for w, _, c in lv), 1000 * min(tin), 1000 * min(tout), ok1, ok2))
    del gb, glv; torch.cuda.empty_cache()
    return nbytes / (n * 2)

print("card: %s, %.1f GB" % (torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9))
base = load_bits(sys.argv[1]); ver = load_bits(sys.argv[2]); label = sys.argv[3] if len(sys.argv) > 3 else "version"
x = torch.zeros(1 << 24, dtype=torch.int16, device=dev)
for _ in range(20): x.add_(1)
sync(); del x
r_real = report(label + " (real)", base, ver)
r = np.random.default_rng(1); o = ordn(base).astype(np.int32); k = r.random(base.size) < 0.2
o[k] += r.choice(np.array([-2, -1, 1, 2]), int(k.sum()), p=[0.1, 0.4, 0.4, 0.1]); syn = ordn(np.clip(o, 0, 65535).astype(np.uint16))
r_syn = report("SYNTHETIC light fine-tune: 20% of the values moved by 1-2 steps", base, syn)
full = base.size * 2 / 1e9; total = torch.cuda.get_device_properties(0).total_memory / 1e9
print("\nversions beside the base on this %.1f GB card (weights only): full copies %d; ladders of the real kind %d; of the light kind %d" % (total, int((total - full) / full), int((total - full) / (full * r_real)), int((total - full) / (full * r_syn))))
