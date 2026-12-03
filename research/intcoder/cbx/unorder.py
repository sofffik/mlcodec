"""unsloth IQ3_S: in the blocks where only the block scale d differs from the re-quantiser by one fp16 step, which way of
adding up the refit sums gives the stored d? (rows, signs and multipliers are the file's; only the arithmetic varies)"""
import re, sys
import numpy as np
from mlcodec import _ggufq as C
f = np.float32
src = open("C:/tmp/mlcodec-pkg/src_c/ggufq_tables.h").read(); m = re.search(r"GQ_IQ3S_GRID\[512\]\[4\]\s*=\s*\{(.*?)\};", src, re.S)
GRID = np.array([int(v) for v in re.findall(r"\d+", m.group(1))], np.float32).reshape(512, 4)          # the levels 2l+1
IM = np.load("C:/tmp/iqdata/imatrix_un.npz"); z = np.load("C:/tmp/iqdata/IQ3_S.npz"); X = []; Q = []; B = []
for k in range(len(z["names"])):
    name = str(z["names"][k]); cols = int(IM[name].size); nb = len(z["b%d" % k]); X.append(z["x%d" % k][:nb]); B.append(z["b%d" % k]); Q.append(IM[name].astype(f)[np.arange(nb * 256) % cols].reshape(nb, 256))
x = np.concatenate(X); act = np.concatenate(B); q = np.concatenate(Q); p = C.requant("IQ3_S", x, q, None, 0, 0)
onlyd = np.flatnonzero((p[:, :2] != act[:, :2]).any(1) & (p[:, 2:] == act[:, 2:]).all(1)); exact = np.flatnonzero((p == act).all(1))[:3000]

def seq(a):                      # one float32 accumulator, element after element
    s = f(0)
    for v in a: s = f(s + v)
    return s
def lanes(a, n):                 # n accumulators (a vector register), then added pairwise
    acc = np.zeros(n, f)
    for i in range(0, len(a), n): acc = (acc + a[i:i + n]).astype(f)
    while len(acc) > 1: acc = (acc[:len(acc) // 2] + acc[len(acc) // 2:]).astype(f)
    return acc[0]
def lanes_adj(a, n):             # n accumulators, then neighbours added (hadd)
    acc = np.zeros(n, f)
    for i in range(0, len(a), n): acc = (acc + a[i:i + n]).astype(f)
    while len(acc) > 1: acc = (acc[0::2] + acc[1::2]).astype(f)
    return acc[0]
SUMS = {"one accumulator": seq, "8 lanes, halves": lambda a: lanes(a, 8), "8 lanes, neighbours": lambda a: lanes_adj(a, 8), "4 lanes, halves": lambda a: lanes(a, 4), "4 lanes, neighbours": lambda a: lanes_adj(a, 4),
        "16 lanes, halves": lambda a: lanes(a, 16), "double": lambda a: f(np.sum(a.astype(np.float64)))}

def f2h(v): return int(np.array([v], f).astype(np.float16).view(np.uint16)[0])
def dcode(bi, sumfn, sigfn):
    xb = x[bi]; blk = act[bi]; sigma2 = f(f(2) * sigfn((xb * xb).astype(f)) / f(256)); qs = blk[2:66].astype(int); qh = blk[66:74]; best = f(0)
    for ib in range(8):
        xs = np.abs(xb[32 * ib:32 * ib + 32]).astype(f); w = (q[bi, 32 * ib:32 * ib + 32] * np.sqrt((sigma2 + xs * xs).astype(f))).astype(f)
        rows = qs[8 * ib:8 * ib + 8] | (((int(qh[ib]) >> np.arange(8)) & 1) << 8); g = GRID[rows].reshape(-1)
        sqx = sumfn(((w * xs).astype(f) * g).astype(f)); sq2 = sumfn(((w * g).astype(f) * g).astype(f))
        if sq2 > 0: best = max(best, f(sqx / sq2))
    return f2h(f(f(best / f(31)) * f(1.033)))
want = act[:, :2].copy().view(np.uint16)[:, 0].astype(int)
print("ORD blocks where only d differs: %d; control blocks that are exact: %d" % (len(onlyd), len(exact)), flush=True)
for sname, sfn in SUMS.items():
    for gname, gfn in (("sigma2 the same way", sfn), ("sigma2 one accumulator", seq)):
        a = sum(dcode(bi, sfn, gfn) == want[bi] for bi in onlyd); c = sum(dcode(bi, sfn, gfn) == want[bi] for bi in exact[:400])
        print("ORD sums: %-20s %-22s -> stored d reproduced in %3d of %d only-d blocks | kept in %3d of 400 exact blocks" % (sname, gname, a, len(onlyd), c), flush=True)
