"""What a VERIFIER would say on honest files (real blocks in C:/tmp/iqdata) and on tampered ones.
For every fixture: the share of blocks that are an exact derivation of the float weights (law AND codes re-computed,
nothing taken from the file but the tensor's type), under ONE build class for the whole fixture.
Then a tamper test: one bit flipped in 5 blocks - the report must name exactly those blocks.
usage: verifier_fixture.py            (PYTHONPATH = the package root)"""
import os, sys, time
import numpy as np
from mlcodec import _ggufq as C, gguf_repo as G

D = "C:/tmp/iqdata/"
IMX = {"M": "imatrix_coder05", "K": "imatrix_coder05", "B": "imatrix_bart15", "G": "imatrix_gd", "U": "imatrix_un", "S": None}
WHO = {"M": "mradermacher i1 2024", "K": "mradermacher i1 2024", "B": "bartowski 2024", "G": "bartowski 2026", "U": "unsloth", "S": "mradermacher static"}


def load(fx):
    z = np.load(D + fx + ".npz"); ty = str(z["ty"]) if "ty" in z.files else fx.split("_", 1)[1]; fam = fx[0]
    IM = np.load(D + IMX[fam] + ".npz") if IMX.get(fam) else None; bs, wpb = C.info(ty)[:2]; X = []; B = []; Q = []; R = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(z["cols"][k]); b = z["b%d" % k]; xx = z["x%d" % k].reshape(-1).astype(np.float32); nb = min(len(b), (xx.size // cols) * cols // wpb)      # whole rows only (the row's sigma is needed)
        if IM is not None and name not in IM.files: return None
        X.append(xx[:nb * wpb].reshape(nb, wpb)); B.append(np.ascontiguousarray(b[:nb]).reshape(nb, bs)); R.append((cols, xx, nb))
        if IM is not None: Q.append(IM[name].astype(np.float32)[np.arange(nb * wpb) % cols].reshape(nb, wpb))
    return ty, np.ascontiguousarray(np.concatenate(X)), np.ascontiguousarray(np.concatenate(B)), (np.ascontiguousarray(np.concatenate(Q)) if Q else None), R


def exact_blocks(ty, x, act, q, R):
    """-> list of (class label, bool array: block is an exact derivation)"""
    out = []; fails = []
    if ty in C.CBX:
        for fz, gz in C.CBX_TRY:
            for h in (0, 1):
                if q is None and ty not in C.CBX_STATIC: continue
                p = C.requant(ty, G._h16(x) if h else x, q, None, fz, gz); out.append(("requant fz=%x gz=%x%s" % (fz, gz, " via fp16" if h else ""), (p == act).all(1)))
        return out
    nl = C.nlaw(ty); lawact = C.lawget(ty, act) if nl else None; cands = [("plain", lambda: C.lawpred(ty, x, None, keep=True))]
    if ty in C.FZ_PLAIN: cands += [("plain fused %x" % fz, (lambda fz=fz: C.lawpred_fz(ty, x, None, fz=fz))) for fz in C.FZ_TRY if fz]
    if q is not None and ty in G.IMXLAW: cands += [("matrix fz=%x" % fz, (lambda fz=fz: C.lawpred_w(ty, x, q, None, fz=fz))) for fz in C.FZ_TRY]
    if q is not None and ty in C.W32:
        def w32(fz):
            sig = np.concatenate([C.rowsig(xx[:(xx.size // cols) * cols].reshape(-1, cols), fz)[(np.arange(nb, dtype=np.int64) * 32) // cols] for cols, xx, nb in R])
            return sig
        cands += [("matrix32 fz=%x" % fz, (lambda fz=fz: C.lawpred_w32(ty, x, q, w32(fz), None, fz))) for fz in C.FZ_TRY]
    for lab, f in cands:
        if nl:
            try: pr = f()[0]
            except ValueError as e: fails.append("%s: %s" % (lab, e)); continue
            lawok = (pr == lawact).all(1)
        else: lawok = np.ones(len(x), bool)
        codes = [("", C.encode(ty, act, x)[0])] + [(" cq%d" % i, C.encode(ty, act, x, None, cq=c)[0]) for i, c in enumerate(C.CQ_TRY if ty in C.CQ_TYPES else ())]
        if lab.startswith("matrix32"):
            fz = int(lab.split("=")[1], 16); codes.append((" w32", C.encode_w32(ty, act, x, q, w32(fz), None, fz)[0]))
        for cl, r in codes: out.append((lab + cl, lawok & (r == 0).all(1)))
    if fails and not any(o[1].all() for o in out): print("   classes that could not be computed:", "; ".join(fails))
    return out


rng = np.random.default_rng(20261203)
names = sorted(f[:-4] for f in os.listdir(D) if f.endswith(".npz") and f[0] in IMX and f[1] == "_" and (len(sys.argv) < 2 or f[:-4] in sys.argv[1:]))
for fx in names:
    L = load(fx)
    if L is None: print("VF %-10s skipped: its tensors are not in the matrix file" % fx); continue
    ty, x, act, q, R = L; t0 = time.perf_counter(); res = exact_blocks(ty, x, act, q, R); dt = time.perf_counter() - t0
    if not res: print("VF %-10s no derivation built for this type" % fx); continue
    lab, ok = max(res, key=lambda a: int(a[1].sum())); n = len(ok); bad = int(n - ok.sum())
    print("VF %-10s %-22s %-8s %6d blocks: exact derivation %7.3f %% (%d blocks not reproduced) | class: %s | all classes tried in %.1f s"
          % (fx, WHO[fx[0]], ty, n, 100.0 * ok.mean(), bad, lab, dt), flush=True)
    # tamper test: flip one bit in 5 blocks that were exact; the verdict must change for exactly those blocks
    if ok.sum() < 100 or fx[0] not in "MKBG": continue
    good = np.flatnonzero(ok); pick = np.sort(rng.choice(good, 5, replace=False)); t = act.copy()
    for b in pick: t[b, rng.integers(2, t.shape[1])] ^= np.uint8(1 << rng.integers(8))      # not the first two bytes: a code or a scale bit
    res = dict(exact_blocks(ty, x, t, q, R)); ok2 = res[lab]; named = np.flatnonzero(ok & ~ok2)
    print("VT %-10s %-8s one bit flipped in blocks %s -> blocks that lost the verdict %s : %s"
          % (fx, ty, pick.tolist(), named.tolist(), "exactly those" if named.tolist() == pick.tolist() else "MISMATCH"), flush=True)
