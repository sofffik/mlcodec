"""Sofi's idea: weights move between checkpoints with structure ("motion vectors"; neurons as graph nodes moving together).
Estimates (energy-based upper bounds, NOT coded bytes): how many bits per weight a structured motion model could save.
gain(bits/weight) = 0.5*log2(E_before/E_after) - side_info_bits/n. Deltas are float differences of fp32 master weights."""
import sys, numpy as np
sys.path.insert(0, 'C:/tmp/industry/checkpoints/src')
from ckio import *
T = py_tensors()
W = {s: py_load(s).astype(np.float64) for s in (138000, 141000, 142000, 143000)}
def mats(step):
    return {n: W[step][o:o + int(np.prod(s))].reshape(s) for n, o, s in T}
def report(s0, s1, sprev=None):
    A, B = mats(s0), mats(s1); P = mats(sprev) if sprev else None
    print(f'\n=== motion structure of the change {s0} -> {s1}' + (f' (previous change {sprev} -> {s0})' if sprev else ''))
    print(f'{"tensor":34s} {"shape":>12s} | energy share of top-r shared directions      | NET bits/weight saved (r best) | per-row scale | per-col scale | global scale | continues prev motion: corr, bits')
    tot = {}
    for name, o, s in T:
        D = B[name] - A[name]; m, n = D.shape; N = m * n; E = (D * D).sum()
        # global scale a: B ~ a*A
        a = (A[name] * B[name]).sum() / (A[name] ** 2).sum(); Eg = ((B[name] - a * A[name]) ** 2).sum()
        g_glob = 0.5 * np.log2(E / Eg) - 32 / N
        # per-row scale (each neuron's weight vector rescaled), per-col
        ar = (A[name] * B[name]).sum(1) / (A[name] ** 2).sum(1); Er = ((B[name] - ar[:, None] * A[name]) ** 2).sum()
        ac = (A[name] * B[name]).sum(0) / (A[name] ** 2).sum(0); Ec = ((B[name] - A[name] * ac[None, :]) ** 2).sum()
        g_row = 0.5 * np.log2(E / Er) - 16 * m / N; g_col = 0.5 * np.log2(E / Ec) - 16 * n / N
        # low rank ("shared directions"): SVD of the change (after global scale removed)
        R = B[name] - a * A[name]
        sv = np.linalg.svd(R if m <= 60000 else R, compute_uv=False); e = sv ** 2; ce = np.cumsum(e) / e.sum()
        best = (-9, 0); shares = []
        for r in (1, 2, 4, 8, 16, 32):
            if r >= min(m, n): continue
            g = 0.5 * np.log2(1 / (1 - ce[r - 1])) - 16 * r * (m + n) / N + g_glob     # factors at 16 bits per entry
            shares.append(f'{r}:{100 * ce[r - 1]:4.1f}%')
            if g > best[0]: best = (g, r)
        # temporal: does the previous change predict this one?
        if P is not None:
            D0 = A[name] - P[name]; rho = (D0 * D).sum() / np.sqrt((D0 * D0).sum() * E); g_t = -0.5 * np.log2(1 - rho * rho)
        else: rho = g_t = float('nan')
        print(f'{name[11:45]:34s} {str(s):>12s} | {" ".join(shares):45s} | {best[0]:+6.3f} (r={best[1]:2d})              | {g_row:+7.3f}       | {g_col:+7.3f}       | {g_glob:+7.3f}      | {rho:+.3f}  {g_t:.3f}')
        for k, v in (('lowrank', best[0]), ('row', g_row), ('col', g_col), ('glob', g_glob), ('time', g_t)): tot[k] = tot.get(k, 0) + v * N
    NN = sum(int(np.prod(s)) for _, _, s in T)
    print('ALL tensors, weighted: ' + '  '.join(f'{k} {v / NN:+.3f} b/w' for k, v in tot.items()) + '   (current coded cost ~22.25 b/w, single-file 26.6)')
report(142000, 143000, 141000)
report(138000, 143000)
