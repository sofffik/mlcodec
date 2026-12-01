"""Are the codec's code lengths as good as they should be? Take one block, read the code-length table the codec wrote,
and compare its cost with the entropy and with an optimal (unlimited) Huffman code for the same symbol counts."""
import sys, struct, heapq
import numpy as np
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec
P = "C:/tmp/industry/checkpoints/data/pub/"; B = 1 << 20
t = np.fromfile(P + "t16.bin", "<u2"); r = np.fromfile(P + "r16.bin", "<u2")
def ordv(u):
    u = u.astype(np.int32); return np.where(u & 0x8000, -(u & 0x7FFF) - 1, u)
def huff_len(h):
    c = [(int(x), i) for i, x in enumerate(h) if x]; heap = list(c); heapq.heapify(heap); nid = 1 << 20; par = {}
    while len(heap) > 1:
        a = heapq.heappop(heap); b = heapq.heappop(heap); nid += 1; par[a[1]] = nid; par[b[1]] = nid; heapq.heappush(heap, (a[0] + b[0], nid))
    out = {}
    for x, i in c:
        d = 0; p = i
        while p in par: p = par[p]; d += 1
        out[i] = d
    return out
for blk in (0, 50):
    tb = t[blk * B:(blk + 1) * B]; rb = r[blk * B:(blk + 1) * B]
    c = mlcodec.compress(tb.view(np.float16), rb.view(np.float16), threads=1, level=0)
    off, ln = struct.unpack_from("<QI", c, 24); p = c[off:off + ln]; assert p[0] == 8, p[0]
    kt = np.frombuffer(p, np.uint8, 256, 1); kind = p[261]; lens = np.frombuffer(p, np.uint8, 256, 262).astype(np.int64); seg = struct.unpack_from("<4I", p, 262 + 256)
    e = (rb >> 7) & 0xFF; d = ordv(tb) - ordv(rb); z = ((d << 1) ^ (d >> 31)).astype(np.int64); q = np.minimum(z >> kt[e].astype(np.int64), 255)
    h = np.bincount(q, minlength=256).astype(np.int64); n = len(q); hp = h[h > 0].astype(np.float64)
    ent = float(-(hp * np.log2(hp / hp.sum())).sum()) / n; opt = huff_len(h); optbits = sum(h[i] * l for i, l in opt.items()) / n
    cbits = float((h * lens).sum()) / n; kraft = float(sum(2.0 ** -int(l) for l in lens if l)); used = int((h > 0).sum())
    print("block %d: %d symbols used; entropy %.4f bits; optimal Huffman %.4f (longest code %d); codec's table %.4f (longest %d, Kraft sum %.4f, symbols with a count but no code: %d); streams hold %.4f bits per value" % (
        blk, used, ent, optbits, max(opt.values()), cbits, int(lens.max()), kraft, int(((h > 0) & (lens == 0)).sum()), 8.0 * sum(seg) / n))
    top = np.argsort(-h)[:8]; print("   most frequent symbols (symbol: count share, optimal length, codec length):", ", ".join("%d: %.3f %d %d" % (s, h[s] / n, opt[s], lens[s]) for s in top))
