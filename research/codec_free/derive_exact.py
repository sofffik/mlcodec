"""Which blocks of a quantised tensor are an EXACT derivation of given float weights - the law and the codes
re-computed, nothing taken from the file but the tensor's type - for every build class the package knows.
A result's build key is (fused-site mask, or None = any build; read through fp16).
Used by census_job.py (samples of Hub files)."""
import numpy as np
from mlcodec import _ggufq as C, gguf_repo as G


def exact_blocks(ty, x, act, q, R, threads=None, fzs=None):
    """ty: quant type; x float32 (n, weights a block); act uint8 (n, block bytes); q float32 like x (the importance of
    each weight's column) or None; R: [(row length, the float values of whole rows, blocks)] for the row sigma of the
    32-weight types. fzs: only these fused-site masks (None = all). -> [(label, build key (fused-site mask, read through fp16), bool array: block exact)]"""
    out = []; xh = G._h16(x); reads = [(0, x)] + ([(1, xh)] if not np.array_equal(xh.view(np.uint32), x.view(np.uint32)) else [])
    if ty in C.CBX:
        for fz, gz in C.CBX_TRY:
            if fzs is not None and fz not in fzs: continue
            for h, xs in reads:
                for qq in ([q] if q is not None else []) + ([None] if ty in C.CBX_STATIC else []):
                    p = C.requant(ty, xs, qq, threads, fz, gz)
                    out.append(("%s fz=%x gz=%x%s" % ("requant matrix" if qq is not None else "requant plain", fz, gz, " via fp16" if h else ""), (fz, h), (p == act).all(1)))
        return out
    if not C.supported(ty): return out
    nl = C.nlaw(ty); lawact = C.lawget(ty, act) if nl else None
    for h, xs in reads:
        tag = " via fp16" if h else ""
        cands = [("plain", 0, lambda xs=xs: C.lawpred(ty, xs, threads, keep=True))]
        if ty in C.FZ_PLAIN: cands += [("plain fused fz=%x" % fz, fz, (lambda fz=fz, xs=xs: C.lawpred_fz(ty, xs, threads, fz=fz))) for fz in C.FZ_TRY if fz and (fzs is None or fz in fzs)]
        if q is not None and ty in G.IMXLAW: cands += [("matrix fz=%x" % fz, fz, (lambda fz=fz, xs=xs: C.lawpred_w(ty, xs, q, threads, fz=fz))) for fz in C.FZ_TRY if fzs is None or fz in fzs]
        w32 = None
        if q is not None and ty in C.W32 and R:
            def w32(fz, h=h):
                return np.concatenate([C.rowsig((G._h16(xx) if h else xx)[:(xx.size // cols) * cols].reshape(-1, cols), fz)[(np.arange(nb, dtype=np.int64) * 32) // cols] for cols, xx, nb in R])
            cands += [("matrix32 fz=%x" % fz, fz, (lambda fz=fz, xs=xs, w32=w32: C.lawpred_w32(ty, xs, q, w32(fz), threads, fz))) for fz in C.FZ_TRY if fzs is None or fz in fzs]
        for lab, fz, f in cands:
            if nl:
                try: pr = f()[0]
                except ValueError: continue
                lawok = (pr == lawact).all(1)
            else: lawok = np.ones(len(xs), bool)
            codes = [("", C.encode(ty, act, xs, threads)[0])] + [(" cq%d" % i, C.encode(ty, act, xs, threads, cq=c)[0]) for i, c in enumerate(C.CQ_TRY if ty in C.CQ_TYPES else ())]
            if lab.startswith("matrix32"): codes.append((" w32", C.encode_w32(ty, act, xs, q, w32(fz), threads, fz)[0]))
            key = None if (lab == "plain" and ty not in C.FZ_PLAIN) else fz          # None: the port has one form of this search, whatever the build
            for cl, r in codes: out.append((lab + cl + tag, (key, h), lawok & (r == 0).all(1)))
    return out


def tie_pass(ty, x, act, q, R, key, ok, eps=1e-6, seeds=8, ntamper=5, rng=None):
    """Blocks NOT exact that are the quantiser's output for the weights changed by at most eps (relative, fixed seeds),
    under the build `key` found for the tensor. The same test on `ntamper` exact blocks with one bit flipped is the
    control. -> (bool array: block derived up to a tie, tampered blocks accepted, tampered blocks tried)"""
    fz = key[0]; fzs = [0] if fz is None else [fz]; rng = rng or np.random.default_rng(1)
    good = np.flatnonzero(ok); tb = rng.choice(good, min(ntamper, len(good)), replace=False) if len(good) else np.zeros(0, np.int64)
    tam = act.copy()
    for b in tb: tam[b, rng.integers(2, act.shape[1])] ^= np.uint8(1 << int(rng.integers(8)))
    tie = np.zeros(len(ok), bool); tacc = np.zeros(len(ok), bool)
    for s in range(seeds):
        r = np.random.default_rng(1000 + s); xs = np.ascontiguousarray((x * (1 + eps * r.standard_normal(x.shape))).astype(np.float32))
        Rs = [(cols, xs.reshape(-1), nb) for cols, xx, nb in R] if R else R
        for lab, k2, o2 in exact_blocks(ty, xs, act, q, Rs, fzs=fzs): tie |= o2
        if len(tb):
            for lab, k2, o2 in exact_blocks(ty, xs, tam, q, Rs, fzs=fzs): tacc |= o2
    return tie & ~ok, int(tacc[tb].sum()), len(tb)
