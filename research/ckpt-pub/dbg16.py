"""Why is the C delta block larger than the prototype predicted? Break one block down."""
import sys, struct
import numpy as np
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec
P = "C:/tmp/industry/checkpoints/data/pub/"; B = 1 << 20
t = np.fromfile(P + "t16.bin", "<u2"); r = np.fromfile(P + "r16.bin", "<u2")
def ordv(u):
    u = u.astype(np.int32); return np.where(u & 0x8000, -(u & 0x7FFF) - 1, u)
for blk in (0, 20, 50):
    tb = t[blk * B:(blk + 1) * B]; rb = r[blk * B:(blk + 1) * B]
    c = mlcodec.compress(tb.view(np.float16), rb.view(np.float16), threads=1, level=0)
    off, ln = struct.unpack_from("<QI", c, 24); p = c[off:off + ln]; mode = p[0]
    line = "block %d: coded %d bytes = %.3f bits per value, mode %d" % (blk, ln, 8.0 * ln / len(tb), mode)
    if mode == 8:
        kt = np.frombuffer(p, np.uint8, 256, 1); ne = struct.unpack_from("<I", p, 257)[0]; kind = p[261]
        seg = struct.unpack_from("<4I", p, 262 + 256) if kind == 0 else (0, 0, 0, 0); codes = sum(seg)
        rl = struct.unpack_from("<I", p, 262 + 256 + 16 + codes)[0]
        e = (rb >> 7) & 0xFF; d = ordv(tb) - ordv(rb); z = ((d << 1) ^ (d >> 31)).astype(np.int64); L = np.where(z > 0, np.floor(np.log2(np.maximum(z, 1))) + 1, 0)
        k = kt[e].astype(np.int64); q = z >> k
        line += "; codes %.3f bits/value, raw %.3f, escapes %d; mean k %.2f, mean bit length of z %.2f; share of quotients 0/1/2/3+: %.2f %.2f %.2f %.2f; distinct k values %s" % (
            8.0 * codes / len(tb), 8.0 * rl / len(tb), ne, k.mean(), L.mean(), (q == 0).mean(), (q == 1).mean(), (q == 2).mean(), (q >= 3).mean(), sorted(set(kt[np.unique(e)].tolist())))
        # what other shifts would cost (entropy of the quotient + raw bits), k = round(mean L per class) - shift, from all values
        s = np.bincount(e, weights=L, minlength=256); cnt = np.bincount(e, minlength=256)
        for shift in (0, 1, 2, 3):
            kk = np.zeros(256, np.int64); ok = cnt > 0; kk[ok] = np.maximum(0, np.rint(s[ok] / cnt[ok]).astype(np.int64) - shift); kv = kk[e]; qq = np.minimum(z >> kv, 255)
            h = np.bincount(qq, minlength=256).astype(np.float64); h = h[h > 0]; ent = float(-(h * np.log2(h / h.sum())).sum())
            line += "\n      shift %d: raw %.3f + quotient entropy %.3f = %.3f bits/value" % (shift, kv.mean(), ent / len(tb), kv.mean() + ent / len(tb))
    print(line)
