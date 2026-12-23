"""Many versions of one model on one card. The base model stays on the card; every further version is kept on the card
as a small fixed-width residual (steps between the version and the base, in ordered-integer form), and is rebuilt by
one pass of plain tensor arithmetic, with no entropy decoding on the card. Everything is checked bit for bit.
Compared, for switching to another version:
  A  the version as a full file in RAM, uploaded to the card;
  B  the version as an mlcodec difference in RAM: decoded by the CPU against the base, then uploaded;
  C  the residual already on the card: one pass on the card.
usage: gpu_versions.py base.safetensors version.safetensors [label]"""
import json, struct, sys, time
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import mlcodec
assert torch.cuda.is_available(), "no CUDA device"
dev = torch.device("cuda"); NP_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
def load_bits(path):
    """all float tensors of a safetensors file as one array of bfloat16 bit patterns (float32 / float16 are cast, as a server would)"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    mm = np.memmap(path, np.uint8, "r"); parts = []; names = []
    for k in sorted((k for k in h if k != "__metadata__" and h[k]["dtype"] in NP_DT), key=lambda k: h[k]["data_offsets"][0]):
        a, b = h[k]["data_offsets"]; x = np.frombuffer(mm[8 + n + a:8 + n + b], NP_DT[h[k]["dtype"]])
        if h[k]["dtype"] == "F16": x = x.astype(np.float32)
        if x.dtype == np.float32:
            u = x.view(np.uint32).astype(np.uint64); x = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        parts.append(np.ascontiguousarray(x)); names.append((k, x.size))
    return np.concatenate(parts), names
def ordn(u): return (u ^ np.where(u >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.uint16)
def sync(): torch.cuda.synchronize()
def timed(f, reps=5):
    best = 1e9; out = None
    for _ in range(reps):
        sync(); t = time.perf_counter(); out = f(); sync(); best = min(best, time.perf_counter() - t)
    return best, out
CH = 1 << 24
def ord_(x):                                            # in place on an int16 card tensor: bit patterns <-> ordered integers (its own inverse)
    for i in range(0, x.numel(), CH):
        v = x[i:i + CH]; v.bitwise_xor_(torch.bitwise_and(torch.bitwise_right_shift(v, 15), 0x7FFF))

def pack(d):
    """residual (int16 numpy) -> (kind, card tensors, bytes on the card). kind 4: two values per byte, -7..7, 15 = listed apart;
    kind 8: one byte per value, -127..127, -128 = listed apart; kind 16: as it is."""
    n = d.size; best = None
    for kind, lim in ((4, 7), (8, 127)):
        far = np.flatnonzero((d > lim) | (d < -lim)); cost = (n + 1) // 2 * (1 if kind == 4 else 2) + far.size * 6
        if best is None or cost < best[3]: best = (kind, lim, far, cost)
    kind, lim, far, cost = best
    if cost >= n * 2 * 0.98: return 16, (torch.from_numpy(d.copy()).to(dev),), n * 2
    small = np.clip(d, -lim, lim).astype(np.int16)
    if kind == 4:
        c = (small + 7).astype(np.uint8); c[far] = 15
        if n & 1: c = np.append(c, np.uint8(7))
        body = (c[0::2] | (c[1::2] << 4)).astype(np.uint8)
    else:
        body = small.astype(np.int8); body[far] = -128
    return kind, (torch.from_numpy(body).to(dev), torch.from_numpy(far.astype(np.int64)).to(dev), torch.from_numpy(d[far].copy()).to(dev)), body.nbytes + far.size * 10

def apply(work, kind, parts, sign):
    """work: int16 card tensor holding ordered integers; adds (sign=1) or removes (sign=-1) a residual in place"""
    n = work.numel()
    if kind == 16:
        for i in range(0, n, CH): work[i:i + CH].add_(parts[0][i:i + CH], alpha=sign)
        return
    body, pos, val = parts
    if kind == 8:
        for i in range(0, n, CH):
            b = body[i:i + CH].to(torch.int16); b.masked_fill_(b == -128, 0); work[i:i + CH].add_(b, alpha=sign)
    else:
        half = CH // 2
        for i in range(0, body.numel(), half):
            p = body[i:i + half]; lo = torch.bitwise_and(p, 15).to(torch.int16); hi = torch.bitwise_right_shift(p, 4).to(torch.int16)
            both = torch.stack((lo, hi), 1).reshape(-1); both.masked_fill_(both == 15, 7); both.sub_(7)
            w = work[2 * i:2 * i + both.numel()]; w.add_(both[:w.numel()], alpha=sign)
    if pos.numel(): work.index_add_(0, pos, val, alpha=sign)

def report(label, base, ver):
    n = base.size; mb = n * 2 / 1e6
    d = (ordn(ver).astype(np.int32) - ordn(base).astype(np.int32)).astype(np.int16)        # wraps like the card arithmetic
    a = np.abs(d.astype(np.int32)); cnt = np.bincount(np.minimum(a, 255), minlength=256)
    print("\n== %s: %.0f M values, %.0f MB as bfloat16" % (label, n / 1e6, mb))
    print("   steps between version and base: unchanged %.1f%%, within 7 steps %.1f%%, within 127 steps %.2f%%" % (100 * cnt[0] / n, 100 * cnt[:8].sum() / n, 100 * cnt[:128].sum() / n))
    comp = bytes(mlcodec.compress(ver.view(np.float16), base.view(np.float16), level=1)); alone = len(mlcodec.compress(ver.view(np.float16), level=1))
    print("   in RAM with mlcodec (compact): alone %.1f%%, against the base %.1f%% = %.0f MB" % (100 * alone / (n * 2), 100 * len(comp) / (n * 2), len(comp) / 1e6))
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
    gb = torch.from_numpy(base.view(np.int16)).to(dev); gv = torch.from_numpy(ver.view(np.int16)).to(dev)       # gv: the truth, for checking only
    kind, parts, nbytes = pack(d); sync()
    print("   on the card: residual kept as %s = %.0f MB = %.1f%% of a full copy (a full copy is %.0f MB)" % ({4: "4 bits per value", 8: "8 bits per value", 16: "16 bits per value (no gain)"}[kind], nbytes / 1e6, 100 * nbytes / (n * 2), mb))
    # C: rebuild in place on the base, check, take it away again, check
    def switch_in():
        ord_(gb); apply(gb, kind, parts, 1); ord_(gb)
    def switch_out():
        ord_(gb); apply(gb, kind, parts, -1); ord_(gb)
    switch_in(); ok1 = bool(torch.equal(gb, gv)); switch_out(); base_gpu = torch.from_numpy(base.view(np.int16)).to(dev); ok2 = bool(torch.equal(gb, base_gpu)); del base_gpu
    tin = []; tout = []
    for _ in range(5):
        sync(); t = time.perf_counter(); switch_in(); sync(); tin.append(time.perf_counter() - t)
        sync(); t = time.perf_counter(); switch_out(); sync(); tout.append(time.perf_counter() - t)
    print("   C  residual on the card: switch to the version %.0f ms, back to the base %.0f ms (%.1f GB/s); version exact: %s, base restored exactly: %s" % (1000 * min(tin), 1000 * min(tout), mb / 1000 / min(tin), ok1, ok2))
    peak = torch.cuda.max_memory_allocated() - m0
    # A: full version in RAM, uploaded
    pin = torch.from_numpy(ver.view(np.int16).copy()).pin_memory()
    ta, _ = timed(lambda: pin.to(dev, non_blocking=False)); tp, _ = timed(lambda: torch.from_numpy(ver.view(np.int16)).to(dev))
    print("   A  full copy in RAM, uploaded: %.0f ms from pinned memory (%.1f GB/s), %.0f ms from ordinary memory" % (1000 * ta, mb / 1000 / ta, 1000 * tp))
    # B: mlcodec difference in RAM, CPU decode against the base, upload
    out = None
    def dec():
        return mlcodec.decompress(comp, np.dtype(np.float16), (n,), ref=base.view(np.float16))
    tb = 1e9
    for _ in range(3):
        t = time.perf_counter(); out = dec(); tb = min(tb, time.perf_counter() - t)
    okb = np.asarray(out).view(np.uint16).tobytes() == ver.tobytes()
    print("   B  mlcodec difference in RAM: CPU decode %.0f ms (%.1f GB/s, all threads) + upload %.0f ms = %.0f ms; exact: %s" % (1000 * tb, mb / 1000 / tb, 1000 * ta, 1000 * (tb + ta), okb))
    print("   peak extra memory on the card during the test (base + truth copy + residual + work): %.0f MB" % (peak / 1e6))
    del gb, gv, parts, pin; torch.cuda.empty_cache()
    return nbytes / (n * 2), len(comp) / (n * 2)

print("card: %s, %.1f GB; torch %s" % (torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9, torch.__version__))
base, _ = load_bits(sys.argv[1]); ver, _ = load_bits(sys.argv[2]); label = sys.argv[3] if len(sys.argv) > 3 else "version"
assert base.size == ver.size, "the two files do not hold the same number of float values"
x = torch.zeros(1 << 24, dtype=torch.int16, device=dev)
for _ in range(20): x.add_(1)                           # wake the card up
sync(); del x
r_real = report(label + " (real)", base, ver)
r = np.random.default_rng(1); syn = ordn(base).astype(np.int32); k = r.random(base.size) < 0.2
syn[k] += r.choice(np.array([-2, -1, 1, 2]), int(k.sum()), p=[0.1, 0.4, 0.4, 0.1]); syn = ordn(np.clip(syn, 0, 65535).astype(np.uint16))
r_syn = report("SYNTHETIC light fine-tune: 20% of the values moved by 1-2 steps", base, syn)
full = base.size * 2 / 1e9; total = torch.cuda.get_device_properties(0).total_memory / 1e9
print("\nhow many versions fit beside the base on this %.1f GB card (weights only, %.2f GB each): full copies %d; residuals of the real kind %d; of the light kind %d" % (
    total, full, int((total - full) / full), int((total - full) / (full * r_real[0])), int((total - full) / (full * r_syn[0]))))
