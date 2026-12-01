"""Relative-change statistics and entropy budget for one (reference, target) pair. Estimates only (static entropies)."""
import sys, numpy as np, json
sys.path.insert(0, r'C:\tmp\industry\checkpoints\src')
from ckio import *
def budget(ref, tgt, label=''):
    """returns dict of per-weight bit costs (estimates) for target given pred=ref (both float arrays, same dtype)"""
    W = 32 if tgt.dtype == np.float32 else 16; MB = 23 if W == 32 else 10
    d = ordi(tgt) - ordi(ref); ad = np.abs(d); b = bitlen(ad).astype(np.int64); n = len(d)
    E = expfield(ref).astype(np.int64)
    tail = float(np.maximum(b - 1, 0).mean())
    sgn = (d < 0).astype(np.int64)
    Hsb = ent(np.bincount(b * 2 + sgn))                       # FM-Delta style: joint (sign, bit length), order 0
    Hb_E = cond_ent(E, b)                                     # ULPack style: bit length given reference exponent
    nz = b > 0
    Hs = cond_ent(b[nz], sgn[nz], 2) * nz.mean()
    r1 = np.where(b >= 2, (ad >> np.maximum(b - 2, 0)) & 1, 0); m1 = b >= 2
    Hr1 = cond_ent((E * 64 + b)[m1], r1[m1], 2) * m1.mean()
    r2 = np.where(b >= 3, (ad >> np.maximum(b - 3, 0)) & 1, 0); m2 = b >= 3
    Hr2 = cond_ent(((E * 64 + b) * 2 + r1)[m2], r2[m2], 2) * m2.mean()
    tail2 = float(np.maximum(b - 3, 0).mean())
    return dict(n=n, same=float((d == 0).mean()), fm=Hsb + tail, ul=Hb_E + Hs + Hr1 + Hr2 + tail2, Hb=ent(np.bincount(b)), Hb_E=Hb_E,
                tail=tail, meanb=float(b.mean()), flips=float((np.signbit(ref) != np.signbit(tgt)).mean()))
def relstats(ref, tgt):
    a = tgt.astype(np.float64); r = ref.astype(np.float64); dl = np.abs(a - r)
    nz = (dl > 0) & (a != 0)
    lr = np.log2(dl[nz] / np.abs(a[nz]))
    ulp = np.spacing(np.abs(tgt)).astype(np.float64)
    bound = np.where(dl > 0, np.maximum(np.log2(np.maximum(dl, 1e-300) / ulp), 0) + 2.05, 0.0)
    q = np.percentile(lr, [10, 50, 90]) if len(lr) else [0, 0, 0]
    return dict(same=float((dl == 0).mean()), relq10=float(q[0]), relq50=float(q[1]), relq90=float(q[2]), bound=float(bound.mean()),
                rms_delta=float(np.sqrt((dl ** 2).mean())), rms_w=float(np.sqrt((a ** 2).mean())))
def single_cost(x):
    """estimate of single-file cost: H(sign+exponent) + mantissa bits (random)"""
    W = 32 if x.dtype == np.float32 else 16; MB = 23 if W == 32 else 10
    top = (x.view(np.uint32) >> 23) if W == 32 else (x.view(np.uint16) >> 10)
    return ent(np.bincount(top.astype(np.int64))) + MB
def scaled(ref, tgt):
    """least-squares a: tgt ~ a*ref ; prediction rounded to the float type (decoder repeats it)"""
    r = ref.astype(np.float64); t = tgt.astype(np.float64)
    a = float((r * t).sum() / max((r * r).sum(), 1e-300))
    a = float(np.float32(a))
    return (r * a).astype(tgt.dtype), a
if __name__ == '__main__':
    s0, s1 = sys.argv[1], sys.argv[2]
    ref = py_load(s0); tgt = py_load(s1); T = py_tensors()
    rows = []
    print(f'pair {s0} -> {s1}')
    print(f'{"tensor":44s} {"n":>9s} {"same%":>6s} {"log2rel q10/50/90":>20s} {"bound":>6s} {"single":>6s} {"FMest":>6s} {"ULest":>6s} {"a":>9s} {"UL(a*ref)":>9s} {"flip%":>6s}')
    agg = {}
    for name, off, shape in T:
        n = int(np.prod(shape)); r = ref[off:off + n]; t = tgt[off:off + n]
        rs = relstats(r, t); bd = budget(r, t); sc = single_cost(t); p, a = scaled(r, t); bs = budget(p, t)
        g = group_of(name); A = agg.setdefault(g, dict(n=0, bound=0, single=0, fm=0, ul=0, uls=0, same=0))
        for k, v in (('bound', rs['bound']), ('single', sc), ('fm', bd['fm']), ('ul', bd['ul']), ('uls', bs['ul']), ('same', rs['same'])): A[k] += v * n
        A['n'] += n
        if n >= 16384:
            print(f'{name[11:55]:44s} {n:9d} {100*rs["same"]:6.2f} {rs["relq10"]:6.1f}/{rs["relq50"]:5.1f}/{rs["relq90"]:5.1f} {rs["bound"]:6.2f} {sc:6.2f} {bd["fm"]:6.2f} {bd["ul"]:6.2f} {a:9.6f} {bs["ul"]:9.2f} {100*bd["flips"]:6.2f}')
    tot = dict(n=0, bound=0, single=0, fm=0, ul=0, uls=0, same=0)
    for g, A in agg.items():
        for k in tot: tot[k] += A[k]
    agg['ALL'] = tot
    for g, A in agg.items():
        n = A['n']; print(f'GROUP {g:10s} n={n:9d} same={100*A["same"]/n:5.2f}% bound={A["bound"]/n:6.2f} single={A["single"]/n:6.2f} FMest={A["fm"]/n:6.2f} ULest={A["ul"]/n:6.2f} UL(a*ref)={A["uls"]/n:6.2f}')
    json.dump(agg, open(rf'C:\tmp\industry\checkpoints\out\analyze_{s0}_{s1}.json', 'w'))
