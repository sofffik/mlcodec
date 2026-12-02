"""How much of the K-type law does a CHEAP prediction recover, against the quantiser's full scale search?
Real tensors fetched by range requests: the float tensor and the same tensor in a K-quant file of the same repository.
Per block of 256 weights the law is: d, dmin (two halves) and per sub-block a 6-bit scale and a 6-bit min (Q4_K / Q5_K),
or d and 16 signed 8-bit scales (Q6_K). Costs are order-0 entropies of the residuals, in bits a weight.
usage: cheaplaw_probe.py <gguf repo> <float file> <quant file> [tensor name part]"""
import os, sys, time
import numpy as np
os.environ.setdefault("WORK", os.path.join(os.environ.get("TEMP", "/tmp"), "cheaplaw_work"))
import xscore_job as X
from mlcodec import gguf_repo as G, _ggufq as GQ


def H(a):
    """order-0 entropy of an integer array, bits a value"""
    _, c = np.unique(np.asarray(a).reshape(-1), return_counts=True); p = c / c.sum(); return float(-(p * np.log2(p)).sum())


def near_int(x): return np.rint(x).astype(np.int64)


def main():
    repo, ff, qf = sys.argv[1:4]; want = sys.argv[4] if len(sys.argv) > 4 else "ffn_down"; only = sys.argv[5] if len(sys.argv) > 5 else None; files = dict(X.ggufs(repo)[0])
    F = X.Remote(repo, ff, files[ff]); Q = X.Remote(repo, qf, files[qf]); ft = {(t[0], t[2]): t for t in F.tl}
    done = 0
    for t in sorted(Q.tl, key=lambda t: -t[4]):
        name, ty, n, off, nb = t[:5]
        if ty not in ("Q4_K", "Q5_K", "Q6_K") or (only and ty != only) or want not in name or (name, n) not in ft: continue
        r = ft[(name, n)]; bs, wpb, nc = GQ.info(ty); nblk = min(nb // bs, 16384); isz = 4 if r[1] == "F32" else 2
        Q.need(off, off + nblk * bs); F.need(r[3], r[3] + nblk * wpb * isz)
        import mmap
        with open(Q.path, "rb") as f1, open(F.path, "rb") as f2:
            qm = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ); fm = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
            blk = np.frombuffer(qm, np.uint8, nblk * bs, off).reshape(nblk, bs).copy(); x = G._ref_values(fm, r, 0, nblk * wpb).reshape(nblk, wpb).copy(); qm.close(); fm.close()
        act = GQ.lawget(ty, blk).astype(np.int64); nl = act.shape[1]; nh = GQ.nhead(ty)
        t0 = time.perf_counter(); pr, sm = GQ.lawpred(ty, x, keep=True); ts = time.perf_counter() - t0
        full = pr.astype(np.int64).copy(); m = (act[:, :nh] != full[:, :nh]).any(1)
        if m.any():
            v = np.concatenate([act[m, :nh], full[m, nh:]], 1).astype(np.uint16); full[m, nh:] = GQ.lawcond_sm(ty, np.ascontiguousarray(sm[m]), v)[:, nh:]
        dh = np.array([np.frombuffer(np.uint16(act[:, k]).tobytes(), np.float16).astype(np.float64) for k in range(nh)]).T      # the file's own d (and dmin)
        t0 = time.perf_counter()
        if ty in ("Q4_K", "Q5_K"):
            nmax = 15 if ty == "Q4_K" else 31; xs = x.reshape(nblk, 8, 32).astype(np.float64); mn = np.minimum(xs.min(2), 0.0); mx = xs.max(2)
            sc0 = (mx - mn) / nmax; mi0 = -mn                                              # the search's starting point: no search
            with np.errstate(all="ignore"):
                ps = np.clip(near_int(np.nan_to_num(sc0 / dh[:, :1])), 0, 63); pm = np.clip(near_int(np.nan_to_num(mi0 / dh[:, 1:2])), 0, 63)
            cheap = np.concatenate([ps, pm], 1); body = act[:, 2:18]; nsub = 16
        else:
            xs = x.reshape(nblk, 16, 16).astype(np.float64); k = np.abs(xs).argmax(2); mxs = np.take_along_axis(xs, k[:, :, None], 2)[:, :, 0]
            with np.errstate(all="ignore"): cheap = np.clip(near_int(np.nan_to_num(mxs / -32.0 / dh[:, :1])), -128, 127) + 128
            body = act[:, 1:17]; nsub = 16
        tc = time.perf_counter() - t0
        # a per-column constant correction (the search shrinks the scale by a typical factor): learnable, costs nothing to decode
        res_cheap = body - cheap; res_full = body - full[:, nh:nh + nsub]
        cols = body.shape[1]; hdr_bits = 16.0 * nh                                           # the head stored raw, an upper bound
        raw_bits = {"Q4_K": 12 * 8, "Q5_K": 12 * 8, "Q6_K": 8 * 16}[ty]
        e_stored = sum(H(body[:, c]) for c in range(cols)); e_cheap = sum(H(res_cheap[:, c]) for c in range(cols)); e_full = sum(H(res_full[:, c]) for c in range(cols))
        e_head_full = sum(H(act[:, c] - full[:, c]) for c in range(nh)); bpw = 8.0 * bs / wpb
        print("%-26s %s %6d blocks | body of the law, bits a block: raw %d, stored as it is %.1f, after the CHEAP prediction %.1f, after the full search %.1f | exact fields: cheap %.1f %%, search %.1f %%"
              % (name[:26], ty, nblk, raw_bits, e_stored, e_cheap, e_full, 100.0 * (res_cheap == 0).mean(), 100.0 * (res_full == 0).mean()))
        print("      as %% of the file (%.2f bits a weight): stored %.2f %%, cheap %.2f %%, search %.2f %% (+ head: raw %.2f %%, after the search %.2f %%) | time for these blocks: search %.0f ms (4 threads), cheap %.0f ms (numpy, one thread)"
              % (bpw, 100 * e_stored / 256 / bpw, 100 * e_cheap / 256 / bpw, 100 * e_full / 256 / bpw, 100 * hdr_bits / 256 / bpw, 100 * e_head_full / 256 / bpw, 1e3 * ts, 1e3 * tc), flush=True)
        done += 1
        if done >= 3: break
    print("CHEAPLAW %s: traffic %.0f MB" % (qf, (F.bytes + Q.bytes) / 1e6)); F.close(); Q.close()


if __name__ == "__main__":
    main()
