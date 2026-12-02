"""Where the remaining gap to lzma on real token ids comes from (2.97 bits a token against 2.21). Four measurements
on the local token file, each isolating one suspect."""
import ctypes, sys
import numpy as np
sys.path.insert(0, "C:/tmp/mlcodec-pkg"); import mlcodec.ints as ints
ids = np.load("C:/tmp/ckpt-pub/intcoder/tok_local.npy"); lib = ints._load(); n = ids.size


def parse(a):
    m = a.size; lit = np.empty(m, a.dtype); run = np.empty(m, np.uint32); ln = np.empty(m, np.uint32); ds = np.empty(m, np.uint32); nl = ctypes.c_size_t(0)
    nm = lib.fdli_lz_parse_opt(a.ctypes.data, m, 4, lit.ctypes.data, run.ctypes.data, ln.ctypes.data, ds.ctypes.data, ctypes.byref(nl))
    return lit[:nl.value].copy(), run[:nm].copy(), ln[:nm].copy(), ds[:nm].copy()


def H(x):
    _, c = np.unique(x, return_counts=True); p = c / c.sum(); return float(-(c * np.log2(p)).sum())


# 1. the window: pieces of 2^20 values against one piece
for piece in (1 << 20, 1 << 22):
    tot = 0; nlit = 0
    for c in range(0, n, piece):
        lit, run, ln, ds = parse(np.ascontiguousarray(ids[c:c + piece])); nlit += lit.size
        tot += sum(len(ints._one(x, s, 0)) for x, s in ((lit, 1), (run, 0), (ln, 0), (ds, 0)))
    print("1. window %8d values: %.3f bits a token, %d literals" % (piece, 8 * tot / n, nlit), flush=True)

lit, run, ln, ds = parse(np.ascontiguousarray(ids)); pos = []; p = 0                        # one piece: positions of the literals
for k in range(run.size):
    pos.extend(range(p, p + int(run[k]))); p += int(run[k]) + int(ln[k]) + 3
pos.extend(range(p, n)); pos = np.array(pos); assert pos.size == lit.size and np.array_equal(ids[pos], lit)
print("   literal stream: %d literals, coded by the package %.3f bits each; order-0 entropy of the literals %.3f bits each" % (lit.size, 8 * len(ints._one(lit, 1, 0)) / lit.size, H(lit) / lit.size))
# 2. local statistics: order-0 entropy of the literals in windows (what an adaptive coder approaches), with 12 bits a table entry
for W in (4096, 16384, 65536, 262144):
    tot = sum(H(lit[a:a + W]) + 12 * len(np.unique(lit[a:a + W])) for a in range(0, lit.size, W))
    print("2. literals in static windows of %6d: %.3f bits a literal including the tables (%.3f without)" % (W, tot / lit.size, sum(H(lit[a:a + W]) for a in range(0, lit.size, W)) / lit.size))
# 3. a cache of recent tokens: how many literals were seen among the last K distinct tokens, and at what rank
for K in (64, 1024, 16384):
    last = {}; hits = 0; bits = 0.0; ranks = []
    order = {}
    for i in range(n):
        t = int(ids[i]); last[t] = i
    last = {}; seen_pos = np.full(int(ids.max()) + 1, -1, np.int64); isl = np.zeros(n, bool); isl[pos] = True; recent = np.empty(lit.size, np.int64); j = 0
    for i in range(n):
        t = ids[i]
        if isl[i]: recent[j] = i - seen_pos[t] if seen_pos[t] >= 0 else -1; j += 1
        seen_pos[t] = i
    hit = (recent > 0) & (recent <= K); gap = recent[hit]
    cost = hit.sum() * 1.0 + np.log2(gap).sum() * 1.0 + 2 * hit.sum()                           # flag + about log2(gap) + 2 bits
    miss = (~hit).sum(); cost += miss * (1.0 + H(lit[~hit]) / max(miss, 1))
    print("3. literal seen within the last %5d tokens: %.1f %% of the literals; coding those by their gap: %.3f bits a literal overall (now %.3f)" % (K, 100 * hit.mean(), cost / lit.size, 8 * len(ints._one(lit, 1, 0)) / lit.size))
# 4. the previous token as context for a literal (64 classes by token id modulo, and by frequency rank)
prevtok = ids[np.maximum(pos - 1, 0)]; rank = np.argsort(np.argsort(-np.bincount(ids, minlength=int(ids.max()) + 1)))
for name, ctx in (("previous token id mod 64", prevtok % 64), ("previous token frequency rank, 16 classes", np.minimum(np.log2(rank[prevtok] + 1).astype(int), 15)), ("previous token itself (an upper bound on what a context gives; tables not counted)", prevtok)):
    tot = sum(H(lit[ctx == c]) for c in np.unique(ctx)); tab = 12 * sum(len(np.unique(lit[ctx == c])) for c in np.unique(ctx))
    print("4. literal given %s: %.3f bits a literal without tables, %.3f with" % (name, tot / lit.size, (tot + tab) / lit.size))
print("   matches: %d, lengths %.2f bits each, distances %.2f bits each, runs %.2f bits each" % (ln.size, 8 * len(ints._one(ln, 0, 0)) / ln.size, 8 * len(ints._one(ds, 0, 0)) / ln.size, 8 * len(ints._one(run, 0, 0)) / ln.size))
print("   share of matches at the previous distance: %.1f %%; distance bit lengths: median %d" % (100 * (ds == 0).mean(), int(np.median(np.log2(np.maximum(ds, 1))))))
