"""PREDICTION_imxlaw.md: the K-type law of importance-matrix quants predicted three ways (today's no-matrix search; the
matrix path with equal weights; the matrix path with the repository's own matrix). usage: imxlaw_probe.py <fixture.npz> <imatrix.npz>"""
import sys
import numpy as np, zstandard
from mlcodec import _ggufq as C, gguf_repo as G
z = np.load(sys.argv[1]); IM = np.load(sys.argv[2]); ty = str(z["ty"]); nl = C.nlaw(ty); nh = C.nhead(ty); bs = G.BLOCK[ty][0]; zc = zstandard.ZstdCompressor(level=3)
tot = {}
for k in range(len(z["names"])):
    name = str(z["names"][k]); blk = np.ascontiguousarray(z["b%d" % k]); x = np.ascontiguousarray(z["x%d" % k]); n = len(blk); cols = int(z["cols"][k])
    im = IM[name].astype(np.float32); assert len(im) == cols, (len(im), cols)
    qw = np.ascontiguousarray(im[np.arange(n * 256) % cols].reshape(n, 256))
    act = C.lawget(ty, blk); out = []
    for label, (pr, sm) in (("today", C.lawpred(ty, x, keep=True)), ("matrix path, equal weights", C.lawpred_w(ty, x, None)), ("matrix path, repository's matrix", C.lawpred_w(ty, x, qw))):
        raw = float((pr == act).all(1).mean())                                           # whole law as the quantiser wrote it, nothing conditioned
        pf = G._lawfull(C, ty, x, pr.copy(), act[:, :nh], nh, nl, None, sm); dl = act.astype(np.int32) - pf.astype(np.int32)
        zl = ((dl << 1) ^ (dl >> 31)).astype(np.uint32); wide = int(zl.max()) > 255
        if int(zl.max()) < 65536:
            arr = np.ascontiguousarray((zl.astype(np.uint16) if wide else zl.astype(np.uint8)).T).reshape(-1); size = len(G._res_pack(zc, arr, 4, both=True)[0])
        else: size = n * nl * 2
        out.append((label, raw, float((dl[:, :nh] == 0).all(1).mean()), float((dl[:, nh:] == 0).mean()), float((np.abs(dl[:, nh:]) <= 1).mean()), 100.0 * size / (n * bs)))
        t = tot.setdefault(label, [0.0, 0.0, 0.0, 0.0, 0]); t[0] += raw; t[1] += out[-1][2]; t[2] += out[-1][3]; t[3] += out[-1][5]; t[4] += 1
    print("%s %-20s %d columns | " % (ty, name[:20], cols) + " | ".join("%s: whole law of a block exact %.1f %%, d exact %.1f %%, scale integers exact %.1f %% (within 1: %.1f %%), law costs %.2f %% of the tensor" % o for o in out), flush=True)
for label, t in tot.items(): print("IMXLAW %s %-34s whole law exact %5.1f %% | d exact %5.1f %% | scale integers exact %5.1f %% | law %.2f %% of the tensor" % (ty, label, 100 * t[0] / t[4], 100 * t[1] / t[4], 100 * t[2] / t[4], t[3] / t[4]))
