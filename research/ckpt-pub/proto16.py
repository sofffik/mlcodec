"""Size check of the planned 16-bit layout before writing it in C.
DELTA: z = zigzag(ord(t) - ord(r)); k = k[class of r]; quotient z >> k coded with ONE shared prefix table (limit 11 bits),
low k bits raw. Compared with the current fast profile's model (bit length coded per class + raw bits)."""
import sys, heapq
import numpy as np
T, R = sys.argv[1], sys.argv[2]; B = 1 << 20
t = np.fromfile(T, "<u2"); r = np.fromfile(R, "<u2")
def ordv(u):
    u = u.astype(np.int32); return np.where(u & 0x8000, -(u & 0x7FFF) - 1, u)
def huff_bits(h, limit=11):
    """cost in bits of a length-limited prefix code (plain Huffman, then a crude clamp penalty); h = counts"""
    c = [(int(x), i) for i, x in enumerate(h) if x]
    if len(c) < 2: return int(sum(h))
    heap = [(x, i, None, None) for x, i in c]; heapq.heapify(heap); nid = 1 << 20
    par = {}
    while len(heap) > 1:
        a = heapq.heappop(heap); b = heapq.heappop(heap); nid += 1; par[a[1]] = nid; par[b[1]] = nid; heapq.heappush(heap, (a[0] + b[0], nid, None, None))
    bits = 0
    for x, i in c:
        d = 0; p = i
        while p in par: p = par[p]; d += 1
        bits += x * min(max(d, 1), limit) + (x * 2 if d > limit else 0)
    return bits
def ent_bits(h):
    h = h[h > 0].astype(np.float64); return float(-(h * np.log2(h / h.sum())).sum())
tot = {"fast model (L per class, ideal coder)": 0.0, "rice, k per class from all values": 0.0, "rice, k per class from 1/16 sample": 0.0, "rice, one k per block": 0.0, "rice, k per class, per-class tables (ideal)": 0.0}
esc_n = 0; raw_bits_total = 0; q_bits_total = 0
for b0 in range(0, len(t), B):
    tb = t[b0:b0 + B]; rb = r[b0:b0 + B]; d = ordv(tb) - ordv(rb); z = ((d << 1) ^ (d >> 31)).astype(np.int64); e = ((rb >> 7) & 0xFF).astype(np.int64); n = len(z)
    L = np.where(z > 0, np.floor(np.log2(np.maximum(z, 1))) + 1, 0).astype(np.int64)
    # current fast model: entropy of L given class + (L-1) raw bits
    hl = np.bincount(e * 18 + L, minlength=256 * 18).reshape(256, 18); cost = np.maximum(L - 1, 0).sum()
    for c in range(256):
        if hl[c].sum(): cost += ent_bits(hl[c])
    tot["fast model (L per class, ideal coder)"] += cost
    def rice(kcls, per_class_tables=False):
        k = kcls[e]; q = np.minimum(z >> k, 255); esc = int((q == 255).sum())
        bits = int(k.sum()) + 32 * esc + 256 * 8
        if per_class_tables:
            hq = np.bincount(e * 256 + q, minlength=65536).reshape(256, 256); bits += sum(ent_bits(hq[c]) for c in range(256) if hq[c].sum())
        else: bits += huff_bits(np.bincount(q, minlength=256))
        return bits, esc, int(k.sum())
    def kfrom(Ls, es, glob):
        k = np.full(256, glob, np.int64); s = np.bincount(es, weights=Ls, minlength=256); c = np.bincount(es, minlength=256)
        ok = c >= 8; k[ok] = np.maximum(0, np.rint(s[ok] / c[ok]).astype(np.int64) - SHIFT); return k
    best = None
    for SHIFT in (1, 2):
        glob = max(0, int(round(L.mean())) - SHIFT)
        a = rice(kfrom(L, e, glob)); s16 = rice(kfrom(L[::16], e[::16], max(0, int(round(L[::16].mean())) - SHIFT))); g = rice(np.full(256, glob, np.int64)); pc = rice(kfrom(L, e, glob), True)
        cur = (a, s16, g, pc, SHIFT)
        if best is None or s16[0] < best[1][0]: best = cur
    a, s16, g, pc, SHIFT = best
    tot["rice, k per class from all values"] += a[0]; tot["rice, k per class from 1/16 sample"] += s16[0]; tot["rice, one k per block"] += g[0]; tot["rice, k per class, per-class tables (ideal)"] += pc[0]
    esc_n += s16[1]; raw_bits_total += s16[2]; q_bits_total += s16[0] - s16[2]
N = len(t)
for k_, v in tot.items(): print("%-46s %.2f%% of raw (%.3f bits per value)" % (k_, 100 * v / (16.0 * N), v / N))
print("sampled-k variant: raw bits %.2f per value, quotient code %.2f bits per value, escapes %.4f%%" % (raw_bits_total / N, q_bits_total / N, 100.0 * esc_n / N))
# SINGLE: exponent field (bits 7..14) with one table + 8 raw bits
tot_s = 0
for b0 in range(0, len(t), B):
    tb = t[b0:b0 + B]; tot_s += huff_bits(np.bincount((tb >> 7) & 0xFF, minlength=256)) + 8 * len(tb)
print("single, exponent byte coded + raw byte:            %.2f%% of raw; code %.2f bits per value" % (100 * tot_s / (16.0 * N), tot_s / N - 8))
