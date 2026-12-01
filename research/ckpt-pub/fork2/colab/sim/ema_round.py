import numpy as np
rng = np.random.default_rng(0); N, T, b2 = 200_000, 600, 0.95
def rnd(v, mant_bits, stochastic):
    e = np.floor(np.log2(v)); cell = 2.0 ** (e - mant_bits); r = v / cell
    return (np.floor(r + rng.random(v.shape)) if stochastic else np.round(r)) * cell
for mb in (0, 2, 3, 4, 6):
    for st in (True, False):
        vt = np.ones(N); vh = np.ones(N)
        for t in range(T):
            g2 = rng.standard_normal(N) ** 2
            vt = b2 * vt + (1 - b2) * g2; vh = rnd(b2 * vh + (1 - b2) * g2, mb, st)
        q = vh / vt; u = np.sqrt(vt / vh)
        print("mantissa %d bits, %-10s v_stored/v_true: median %.3f  5-95%% [%.2f, %.2f] | update factor 1/sqrt: mean %.3f, std %.3f" % (
            mb, "stochastic" if st else "nearest", np.median(q), *np.percentile(q, [5, 95]), u.mean(), u.std()))
