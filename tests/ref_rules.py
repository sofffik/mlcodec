"""The Python prototypes the C library (src_c/fdlr.c) is tested against, kept as they were in the study.

From the study's scripts (research/labs/industry in the labs archive), with the file reading and the coder calls
removed and nothing else changed in the arithmetic:
  auto_step            sao/src/sao2.py        the plain form value = n * step (a catalogue angle)
  affine               era5/src/era1.py       the offset form value = float32(R + n * s), one correction per level
  grid, windows, count_col, fcount_col, cut16_q, q_to_float, carry
                       telemetry2/src/metrics2.py   the decimal grid and the monitoring-rate recovery
count_col and fcount_col return their arrays (the study's versions returned them inside a list with a text note).
Not part of the package: tests only.
"""
import numpy as np

MS = [1, 2, 4, 5, 10, 20, 40, 100, 200, 1000, 2000, 10000, 20000, 100000, 200000, 1000000]
BK = 4096


def ordi(x):
    b = np.ascontiguousarray(x)
    b = b.view(np.int64) if b.dtype == np.float64 else b.view(np.int32).astype(np.int64)
    m = 0x7FFFFFFFFFFFFFFF if np.ascontiguousarray(x).dtype == np.float64 else 0x7FFFFFFF
    return np.where(b < 0, -(b & m) - 1, b)


def unordi(o):
    return np.where(o < 0, (-(o + 1)) | np.int64(-2 ** 63), o).astype(np.int64).view(np.float64)


def same(a, b):
    return bool((a.view(np.int64) == b.view(np.int64)).all())


# ---------------------------------------------------------------- sao2.py
def auto_step(v):
    x = np.ascontiguousarray(v).astype(np.float64); ax = np.sort(np.abs(x)); s = np.unique(ax); d = np.diff(s); d = np.sort(d[d > 1e-11 * s.max()])[:200]; best = None
    for q in np.unique(d[:40]):
        for k in range(1, 9):
            st = q / k; m = 64.0; ok = True
            while True:                                           # refine the step on small values first, then on ever larger ones
                sub = ax[ax <= st * m]; n = np.rint(sub / st)
                if (n != 0).any(): st = float(sub @ n / (n @ n))
                if len(sub) == len(ax): break
                m *= 4
                if m > 2.0 ** 44: ok = False; break
            if not ok: continue
            n = np.rint(x / st); fr = np.abs(x / st - n)
            if fr.max() < 0.02 and (best is None or st > best[0]): best = (st, n.astype(np.int64))
        if best is not None: break
    return best


# ---------------------------------------------------------------- era1.py
def affine(v):
    """v = float32(R + n*s) + d float steps, n whole, found from the data alone -> (R, s, n, d per level) or None"""
    x = v.astype(np.float64).ravel(); u = np.unique(x); g = np.diff(u); gs = np.sort(g[g > 1e-9 * max(np.abs(u).max(), 1e-300)])
    if len(gs) < 10: return None
    anchor = u[len(u) // 2]; y = x - anchor; ay = np.abs(y)
    for k in (1, 2, 3, 4):
        st = float(np.median(gs[:50])) / k; kk = np.rint(g / st); use = (kk >= 1) & (kk <= 16)
        if use.sum() < 10: continue
        st = float(g[use] @ kk[use] / (kk[use] @ kk[use])); m = 64.0; ok = True
        while True:
            sel = ay <= st * m; n = np.rint(y[sel] / st)
            if (n != 0).any(): st = float(y[sel] @ n / (n @ n))
            if sel.all(): break
            m *= 2
            if m > 2.0 ** 40: ok = False; break
        if not ok: continue
        n = np.rint(y / st)
        if np.abs(y / st - n).max() > 0.25: continue
        A = np.vstack([n, np.ones_like(n)]).T; (s2, R2), *_ = np.linalg.lstsq(A, x, rcond=None); n = np.rint((x - R2) / s2); R2 = R2 + n.min() * s2; n = n - n.min()
        if n.max() >= 2 ** 24: continue
        n = n.astype(np.int64); pred = (R2 + n * s2).astype(np.float32); d = ordi(v.ravel()) - ordi(pred)
        dtab = np.zeros(int(n.max()) + 1, np.int64); dtab[n] = d                    # one correction per level
        if not (dtab[n] == d).all(): continue
        return float(R2), float(s2), n.astype(np.int64), dtab
    return None


def med_resid(n2):
    """LOCO-I / JPEG-LS median predictor residuals on a 2-D whole-number field, in the decodable form (no wrap of the
    first column: era1.py took the left neighbour of column 0 from the END of the same row, which a decoder does not
    have yet; first row = the value to the left, first column = the value above)"""
    n2 = np.asarray(n2, np.int64); r = np.empty_like(n2)
    r[0, 0] = n2[0, 0]; r[0, 1:] = n2[0, 1:] - n2[0, :-1]; r[1:, 0] = n2[1:, 0] - n2[:-1, 0]
    a, b, c = n2[1:, :-1], n2[:-1, 1:], n2[:-1, :-1]
    r[1:, 1:] = n2[1:, 1:] - np.where(c >= np.maximum(a, b), np.minimum(a, b), np.where(c <= np.minimum(a, b), np.maximum(a, b), a + b - c))
    return r


# ---------------------------------------------------------------- metrics2.py
def grid(v):
    for M in MS:
        n = np.rint(v * M)
        if np.abs(n).max() >= 2 ** 52: break
        if same(n / M, v):
            n = n.astype(np.int64); g = int(np.gcd.reduce(np.abs(n[n != 0]))) if (n != 0).any() else 1; return n // g, M, g
    return None


def cut16_q(g):
    """decimal expansion of g cut after 16 decimals, as a whole number of 1e-16 steps"""
    t = np.char.mod('%.25f', g); return np.array([int(x[:-9].replace('.', '')) for x in t.tolist()], dtype=np.int64)


def q_to_float(q):
    return np.array([float("%de-16" % x) for x in q.tolist()], dtype=np.float64)


def windows(cols):
    """per-row scrape window in ms: the T near 20000 (or the base found) that makes the counter columns whole"""
    def sh(b): return float(np.mean([np.mean(np.abs(v * b / 1000 - np.rint(v * b / 1000)) < 1e-6 * np.maximum(1, np.abs(v * b / 1000))) for v in cols]))
    cand = (1000, 5000, 10000, 15000, 20000, 30000, 60000); top = max(sh(b) for b in cand); base = min(b for b in cand if sh(b) > top - 0.01)
    ints = [v for v in cols if np.mean(np.abs(v * base / 1000 - np.rint(v * base / 1000)) < 1e-6 * np.maximum(1, np.abs(v * base / 1000))) > 0.9]
    if not ints: return None, base
    def err(T): return sum(np.minimum(np.abs(v * T / 1000 - np.rint(v * T / 1000)) / np.maximum(1, np.abs(v * T / 1000)), 1e-3) for v in ints)
    best = np.full(len(cols[0]), base, np.int64); e0 = err(base); bad = e0 > 1e-6 * len(ints)
    if bad.any():
        idx = np.where(bad)[0]; sub = [v[idx] for v in ints]; be = e0[idx].copy(); bt = best[idx].copy()
        for T in range(base - base // 100, base + base // 100 + 1):
            e = sum(np.minimum(np.abs(v * T / 1000 - np.rint(v * T / 1000)) / np.maximum(1, np.abs(v * T / 1000)), 1e-3) for v in sub); u = e < be - 1e-12; bt[u] = T; be[u] = e[u]
        best[idx] = bt
    return best, base


def carry(a, esc):
    if esc.any():
        good = np.where(~esc)[0]; idx = np.where(esc)[0]; pos = np.searchsorted(good, idx) - 1; a[idx] = np.where(pos >= 0, a[good[np.maximum(pos, 0)]], 0)
    return a


def count_col(v, T):
    """-> (n, d, esc) or None; T: the windows as float64"""
    x = v * T / 1000; n = np.rint(x); near = np.abs(x - n) < 1e-6 * np.maximum(1, np.abs(n))
    if np.mean(near) < 0.97: return None
    n = np.where(np.abs(n) < 2 ** 31, n, 0); d = ordi(v) - ordi(n * 1000 / T); esc = (np.abs(d) >= 2 ** 12) | ~near
    if esc.mean() > 0.03: return None
    n = carry(n.astype(np.int64), esc); d = carry(d, esc); d[esc] = 0
    assert same(unordi(ordi(n * 1000 / T) + d)[~esc], v[~esc])
    return n, d, esc


def fcount_col(v, T):
    """-> (n, J, dq, Kb, Dd, esc) or None"""
    if v.min() < 0 or v.max() >= 90: return None
    x = v * T / 1000; N = len(v); m = np.zeros(N, np.int64); Kb = []
    for s in range(0, N, BK):
        xs = x[s:s + BK]; K = 45
        for k in range(0, 46):
            slack = 1e-16 * 20 * 2.0 ** k
            if slack > 0.05: break
            y = np.ldexp(xs, k)
            if np.mean(np.abs(y - np.rint(y)) < 0.02 + slack) >= 0.97: K = k; break
        Kb.append(K); m[s:s + BK] = np.rint(np.ldexp(xs, K)).astype(np.int64)
    Ks = np.repeat(np.array(Kb), BK)[:N]
    g = np.ldexp(m.astype(np.float64), -Ks) * 1000 / T; q = np.rint(v * 1e16).astype(np.int64)
    okq = q_to_float(q).view(np.int64) == v.view(np.int64); dq = q - cut16_q(g)
    best = None
    for Dd in (100, 1000, 10, 10000, 1000000):
        c = np.ldexp(1.0, Ks) / Dd; n = np.rint(m / c); J = m - np.rint(n * c).astype(np.int64); a = float(np.mean(np.abs(J) > 2))
        if best is None or a < best[0] - 0.02: best = (a, Dd, n, J)
    a, Dd, n, J = best
    esc = ~okq | (np.abs(dq) >= 2 ** 12) | (np.abs(J) >= 2 ** 12) | (np.abs(n) >= 2 ** 31)
    if esc.mean() > 0.03: return None
    n = carry(np.where(esc, 0, n).astype(np.int64), esc); J = carry(J, esc); dq = carry(dq, esc); dq[esc] = 0
    c = np.ldexp(1.0, Ks) / Dd; m2 = np.rint(n * c).astype(np.int64) + J; g2 = np.ldexp(m2.astype(np.float64), -Ks) * 1000 / T      # decoder side
    assert same(q_to_float(cut16_q(g2) + dq)[~esc], v[~esc])
    return n, J, dq, np.array(Kb, np.uint8), Dd, esc
