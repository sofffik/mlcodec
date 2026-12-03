"""The few blocks honest fixtures still miss (K types, IQ4, static Q3_K): near-ties of a tiny input change, as unsloth's?
Uses load() and exact_blocks() of verifier_fixture.py. For each fixture: the best class without noise; then the matrix
(or, with no matrix, the float) times (1 + eps N(0,1)), 8 seeds; a missed block counts as reproduced when some noisy
run gives the file's bytes under any class. Control: 20 blocks with one bit flipped.
usage: knoise.py fixture ..."""
import sys
import numpy as np
src = open(__file__.replace("knoise.py", "verifier_fixture.py"), encoding="utf-8").read(); exec(src[:src.index("rng = np.random")])
for fx in sys.argv[1:]:
    ty, x, act, q, R = load(fx); res = exact_blocks(ty, x, act, q, R); lab, ok = max(res, key=lambda a: int(a[1].sum())); miss = np.flatnonzero(~ok)
    rng = np.random.default_rng(5); tb = rng.choice(np.flatnonzero(ok), 20, replace=False); tam = act.copy()
    for b in tb: tam[b, rng.integers(2, act.shape[1])] ^= np.uint8(1 << int(rng.integers(8)))
    print("KN %-8s %-6s %d blocks, %d missed, best class %s" % (fx, ty, len(ok), len(miss), lab), flush=True)
    if not len(miss): continue
    for what in (("matrix", "float") if q is not None else ("float",)):
        for eps in (1e-6, 1e-5, 1e-4):
            got = np.zeros(len(ok), bool); hit = np.zeros(len(ok), bool); tamok = np.zeros(len(ok), bool)
            for s in range(8):
                r = np.random.default_rng(100 + s)
                xs, qs = x, q
                if what == "matrix": qs = np.ascontiguousarray((q * (1 + eps * r.standard_normal(q.shape[1])[None, :] if False else q * (1 + eps * r.standard_normal(q.shape)))).astype(np.float32))
                else: xs = np.ascontiguousarray((x * (1 + eps * r.standard_normal(x.shape))).astype(np.float32))
                for l2, o2 in exact_blocks(ty, xs, act, qs, R): got |= o2
                for l2, o2 in exact_blocks(ty, xs, tam, qs, R): tamok |= o2
            print("KN    %-6s eps %.0e: missed blocks reproduced %d of %d | tampered blocks accepted %d of 20"
                  % (what, eps, int(got[miss].sum()), len(miss), int(tamok[tb].sum())), flush=True)
