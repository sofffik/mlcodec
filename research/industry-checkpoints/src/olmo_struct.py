"""Is the 1000-step change of a real 7B model's fp32 weights 'noise', or does it have structure a coder could use?
One matrix (layer 10 attention output projection, 4096x4096) from three consecutive public checkpoints (246k, 247k, 248k)."""
import sys, numpy as np
P = "C:/tmp/industry/checkpoints/data/olmo7b/" + sys.argv[1].replace(".", "_"); shp = tuple(int(x) for x in sys.argv[2].split("x"))
W = {s: np.fromfile(P + ".%d.f32" % s, "<f4").reshape(shp) for s in (246000, 247000, 248000)}
def ordi(x):
    v = np.ascontiguousarray(x).view(np.int32).astype(np.int64); return np.where(v < 0, -(v & 0x7FFFFFFF) - 1, v)
w = W[248000]; d2 = W[248000].astype(np.float64) - W[247000]; d1 = W[247000].astype(np.float64) - W[246000]; N = w.size
ulp = np.spacing(np.abs(W[247000]).astype(np.float32)).astype(np.float64); do = ordi(W[248000]) - ordi(W[247000])
print("weights: std %.4g | change over 1000 steps: std %.4g = %.1f%% of the weight std | change in float steps: median |d| %d = 2^%.1f" % (w.std(), d2.std(), 100 * d2.std() / w.std(), np.median(np.abs(do)), np.log2(np.median(np.abs(do)) + 1)))
tz = np.zeros(N, int); b = np.ascontiguousarray(w).view(np.uint32).ravel()
for k in range(1, 12): tz += ((b & ((1 << k) - 1)) == 0)
print("lowest bits of the weights: share with 0 / 1 / 2 / 3+ trailing zero bits: %s (pure noise would be 0.5 / 0.25 / 0.125 / 0.125)" % np.round(np.bincount(np.minimum(tz, 3), minlength=4) / N, 4).tolist())
def gain(rho2): return -0.5 * np.log2(max(1 - rho2, 1e-12))
# (a) previous change as predictor
r = float(np.corrcoef(d1.ravel(), d2.ravel())[0, 1]); print("(a) correlation of this change with the previous change: %+.4f -> saves %.3f bits per weight" % (r, gain(r * r)))
# (b) low-rank structure of the change
s = np.linalg.svd(d2, compute_uv=False); e = np.cumsum(s ** 2) / np.sum(s ** 2)
for k in (1, 8, 32, 128, 512):
    side = k * (shp[0] + shp[1]) * 16 / N       # 16 bits per stored factor entry
    print("(b) top %4d directions hold %5.2f%% of the change energy -> saves %.3f bits, costs %.3f bits of side info per weight" % (k, 100 * e[k - 1], gain(e[k - 1]), side))
# (c) change relative to its own typical size per row/column (proxy for the optimizer's per-weight scale)
a = np.abs(d1) + 1e-30; rs = np.sqrt((d1 ** 2).mean(1, keepdims=True)); cs = np.sqrt((d1 ** 2).mean(0, keepdims=True)); sc = rs * cs / np.sqrt((d1 ** 2).mean())
g = d2 / sc; s2 = np.linalg.svd(g, compute_uv=False); e2 = np.cumsum(s2 ** 2) / np.sum(s2 ** 2)
print("(c) after dividing by a row x column scale from the previous change: top 8 / 32 / 128 directions hold %.2f%% / %.2f%% / %.2f%%" % (100 * e2[7], 100 * e2[31], 100 * e2[127]))
print("    how much the row x column scale itself explains of the size of the change: variance of log|d2| explained %.1f%%" % (100 * np.corrcoef(np.log(np.abs(d2) + 1e-12).ravel(), np.log(sc * np.ones_like(d2)).ravel())[0, 1] ** 2))
# (d) is the size of the change predictable per weight? (helps choose the code, like the exponent context does)
print("(d) correlation of |change| with |previous change| %.3f, with |weight| %.3f" % (np.corrcoef(np.abs(d1).ravel(), np.abs(d2).ravel())[0, 1], np.corrcoef(np.abs(w).ravel().astype(np.float64), np.abs(d2).ravel())[0, 1]))
# (e) what a perfect model of the SIZE would give: entropy of the change at its own local scale
lg = np.log2(np.abs(do) + 1.0); print("(e) bits to write the change raw: mean log2|d| + 1 sign = %.2f; coder today on this kind of data: about 24.5" % (lg.mean() + 1))
