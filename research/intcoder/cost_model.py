"""Ideal code lengths of the planned integer coder (computed, no coder yet), against lzma / zstd / pcodec on the same values."""
import glob, lzma, os, sys
import numpy as np, zstandard
from pcodec import standalone, ChunkConfig

BLK = 1 << 18


def zig(a):
    a = a.astype(np.int64); return ((a << 1) ^ (a >> 63)).astype(np.uint64)


def blen(u):
    """bit length of uint64 values, exact"""
    u = np.asarray(u, np.uint64); out = np.zeros(u.shape, np.int64); x = u.copy()
    for s in (32, 16, 8, 4, 2, 1):
        m = x >= (np.uint64(1) << np.uint64(s)); out[m] += s; x[m] >>= np.uint64(s)
    return out + (x > 0)


def tokens(u):
    """-> token, raw bits"""
    nb = blen(u); n = np.maximum(nb - 1, 0); big = u >= 16
    sh = np.where(big, n - 2, 0).astype(np.uint64)
    tok = np.where(big, 16 + (n - 4) * 4 + ((u >> sh) & np.uint64(3)).astype(np.int64), u.astype(np.int64))
    return tok, np.where(big, n - 2, 0)


def ent_bits(sym, ctx=None, nctx=1):
    """sum of ideal code lengths with a 12-bit static table per context, plus the table itself (12 bits a used symbol + 2 bytes)"""
    tot = 0.0
    if ctx is None: ctx = np.zeros(sym.shape, np.int64)
    key = ctx.astype(np.int64) * 4096 + sym
    k, c = np.unique(key, return_counts=True); kc = k // 4096
    for cc in np.unique(kc):
        f = c[kc == cc].astype(np.float64); p = np.maximum(np.round(f / f.sum() * 4096), 1); p = p / p.sum()
        tot += float(-(f * np.log2(p)).sum()) + 12 * len(f) + 16
    return tot


def cost(u, stride=0):
    """bits for the whole stream: best per block of (direct | tokens) x (no context | left | left + upper)"""
    n = u.size; total = 0.0; picks = {}
    nbl = np.minimum(blen(u), 15)
    for a in range(0, n, BLK):
        v = u[a:a + BLK]; cand = {}
        tok, raw = tokens(v); rawb = float(raw.sum())
        left = np.concatenate([[0], nbl[a:a + len(v) - 1]])
        cand["tokens"] = ent_bits(tok) + rawb
        cand["tokens+left"] = ent_bits(tok, left) + rawb
        if stride and len(v) > stride:
            up = np.concatenate([np.zeros(stride, np.int64), nbl[a:a + len(v) - stride]]); c2 = np.minimum((left + up + 1) // 2, 15)
            cand["tokens+left+upper"] = ent_bits(tok, c2) + rawb
        if int(v.max()) < 256:
            s = v.astype(np.int64); cand["direct"] = ent_bits(s); cand["direct+left"] = ent_bits(s, left)
        k = min(cand, key=cand.get); total += cand[k] + 8; picks[k] = picks.get(k, 0) + 1
    return total, picks


def others(a):
    b = np.ascontiguousarray(a).tobytes()
    return {"lzma": 8 * len(lzma.compress(b, preset=6)), "zstd-19": 8 * len(zstandard.ZstdCompressor(level=19).compress(b)),
            "pcodec": 8 * len(standalone.simple_compress(np.ascontiguousarray(a), ChunkConfig(compression_level=8)))}


def synthetic():
    r = np.random.default_rng(5); N = 1_000_000; ids = r.zipf(1.1, N) % 151936
    sets = [("int64 token ids", ids.astype(np.int64)), ("int32 token ids", ids.astype(np.int32)), ("uint16 ids", (ids % 65536).astype(np.uint16)),
            ("int32 indices 0..255", r.integers(0, 256, N, dtype=np.int32)), ("0/1 mask in int32", r.integers(0, 2, N, dtype=np.int32)),
            ("int64 arange (position ids)", np.arange(N, dtype=np.int64)), ("bool lower triangle 1024x1024", np.tril(np.ones((1024, 1024), np.uint8)).ravel())]
    print("SYNTHETIC CHECKPOINT TENSORS, %% of raw (computed for ours)")
    for name, a in sets:
        raw = 8.0 * a.nbytes; u = a.astype(np.uint64); best = cost(u); d = zig(np.diff(a.astype(np.int64), prepend=0)); bd = cost(d)
        pick = ("as is", best) if best[0] <= bd[0] else ("difference", bd)
        if a.dtype == np.uint8:
            o = {"lzma": 8 * len(lzma.compress(a.tobytes(), preset=6)), "zstd-19": 8 * len(zstandard.ZstdCompressor(level=19).compress(a.tobytes()))}
        else: o = others(a)
        print("  %-30s ours %6.2f (%s, %s) | " % (name, 100 * pick[1][0] / raw, pick[0], max(pick[1][1], key=pick[1][1].get)) + " ".join("%s %6.2f" % (k, 100 * x / raw) for k, x in o.items()), flush=True)


def med_resid(n2, wrap):
    a = np.roll(n2, 1, axis=1); b = np.vstack([n2[:1] * 0, n2[:-1]]); c = np.roll(b, 1, axis=1)
    if not wrap: a[:, 0] = b[:, 0]; c[:, 0] = b[:, 0]          # first column: predicted from the value above
    p = np.where(c >= np.maximum(a, b), np.minimum(a, b), np.where(c <= np.minimum(a, b), np.maximum(a, b), a + b - c))
    p[0] = a[0]
    if not wrap: p[0, 0] = 0
    return n2 - p


def era5():
    import numcodecs
    sys.path.insert(0, "C:/tmp/mlcodec-pkg"); import mlcodec.rules as rules
    bl = numcodecs.Blosc(); print("ERA5 SURFACE FIELDS, bits per value")
    for f in sorted(glob.glob("C:/tmp/industry/era5/dl/*.1000000")):
        name = os.path.basename(f).rsplit(".", 1)[0]; v = np.frombuffer(bl.decode(open(f, "rb").read()), "<f4").reshape(721, 1440); N = v.size
        r = rules.detect(v)
        if r is None: print("  %-28s no rule" % name); continue
        n2 = r["n"].astype(np.int64).reshape(721, 1440); out = {"package today": 8 * len(rules.encode(v)) / N}
        for wrap in (True, False):
            res = med_resid(n2, wrap).ravel(); tag = "wrap (study)" if wrap else "causal"
            out["pcodec, " + tag] = 8 * len(standalone.simple_compress(res, ChunkConfig(compression_level=8))) / N
            if not wrap:
                u = zig(res); t0, p0 = cost(u); t2, p2 = cost(u, 1440)
                tok, raw = tokens(u); out["ours no context"] = (ent_bits(tok) + raw.sum()) / N; out["ours best contexts"] = t2 / N; pk = p2
        print("  %-28s " % name + " | ".join("%s %.3f" % kv for kv in out.items()) + " | picks %s" % pk, flush=True)


if __name__ == "__main__":
    synthetic(); era5()
