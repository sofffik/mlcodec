"""For each captured step t: how many bytes per parameter does it cost to store the full training state (weights, Adam m,
Adam v; all fp32) so that it restores BIT FOR BIT, given the state at step t-1?
  alone        no reference
  delta        against the state at t-1 (what mlcodec does today)
  replay+grad  store the bf16 gradient; replay AdamW on the CPU (deterministic, torch foreach=False); store only the
               correction between the replay and the GPU's real state (coded against the replay)
  replay+m     store m against m(t-1); derive the gradient from m; replay v and w; store their corrections
Every coded tensor is decoded and compared bit for bit.  usage: analyze.py <capture dir> <mlcodec dir>"""
import os, sys, json, time
import numpy as np, torch
D = sys.argv[1]; sys.path.insert(0, sys.argv[2]); import mlcodec
meta = json.load(open(os.path.join(D, "meta.json"))); n = meta["n_params"]; hp = meta["hp"]; b1, b2 = hp["betas"]
steps = sorted(int(f[2:-4]) for f in os.listdir(D) if f.startswith("g_"))
def ld(k, s): return np.load(os.path.join(D, "%s_%d.npy" % (k, s)))
def c(a, ref=None):                                          # compressed size, after checking the round trip
    if a.dtype == np.int16:                                  # bf16 bit patterns: hand them over as a bfloat16 tensor
        x = torch.from_numpy(a.copy()).view(torch.bfloat16); b = mlcodec.compress(x, level=1, threads=4)
        d = mlcodec.decompress(b, "bfloat16", a.shape, threads=4); d = d.view(torch.int16).numpy() if torch.is_tensor(d) else np.asarray(d).view(np.int16)
    else:
        b = mlcodec.compress(a, ref=ref, level=1, threads=4); d = np.asarray(mlcodec.decompress(b, str(a.dtype), a.shape, ref=ref, threads=4))
    assert np.array_equal(d.view(np.uint8), a.view(np.uint8)), "round trip failed"; return len(b)
def replay(w, m, v, g, step):                                # torch's own single-tensor AdamW on the CPU, fp32
    p = torch.from_numpy(w.copy()).requires_grad_(); opt = torch.optim.AdamW([p], foreach=False, fused=False, **hp)
    opt.state[p] = {"step": torch.tensor(float(step)), "exp_avg": torch.from_numpy(m.copy()), "exp_avg_sq": torch.from_numpy(v.copy())}
    p.grad = g; opt.step(); s = opt.state[p]
    return p.detach().numpy(), s["exp_avg"].numpy(), s["exp_avg_sq"].numpy()
def ulps(a, b):
    ia, ib = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia); ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib); d = np.abs(ia - ib)
    return "%.2f%% exact, %.2f%% within 1 ulp, max %d ulp" % (100 * (d == 0).mean(), 100 * (d <= 1).mean(), d.max())
print("%s, %.1f M parameters, mlcodec %s (compact)" % (meta["gpu"], n / 1e6, mlcodec.__version__), flush=True)
for t in steps:
    w0, m0, v0 = ld("w", t - 1), ld("m", t - 1), ld("v", t - 1); w1, m1, v1 = ld("w", t), ld("m", t), ld("v", t)
    gb = ld("g", t); g = torch.from_numpy(gb.copy()).view(torch.bfloat16).float(); s0 = json.load(open(os.path.join(D, "s_%d.json" % (t - 1))))["step"]
    t0 = time.time(); rw, rm, rv = replay(w0, m0, v0, g, s0); tr = time.time() - t0
    gm = torch.from_numpy(((m1 - np.float32(b1) * m0) / np.float32(1 - b1)).astype(np.float32))      # gradient read back from m
    qw, _, qv = replay(w0, m0, v0, gm, s0)
    A = [c(x) for x in (w1, m1, v1)]; Dl = [c(x, r) for x, r in ((w1, w0), (m1, m0), (v1, v0))]
    G = c(gb); R = [c(x, r) for x, r in ((w1, rw), (m1, rm), (v1, rv))]; Q = [c(m1, m0), c(w1, qw), c(v1, qv)]
    bp = lambda xs: sum(xs) / n
    print("step %d -> %d (replay on CPU %.1f s):" % (t - 1, t, tr))
    print("   alone        %5.2f bytes/param  (w %.2f, m %.2f, v %.2f)" % (bp(A), A[0] / n, A[1] / n, A[2] / n))
    print("   delta        %5.2f bytes/param  (w %.2f, m %.2f, v %.2f)" % (bp(Dl), Dl[0] / n, Dl[1] / n, Dl[2] / n))
    print("   replay+grad  %5.2f bytes/param  (gradient %.2f + corrections w %.3f, m %.3f, v %.3f) | replay vs GPU: w %s; m %s; v %s" % (
        bp([G] + R), G / n, R[0] / n, R[1] / n, R[2] / n, ulps(rw, w1), ulps(rm, m1), ulps(rv, v1)))
    print("   replay+m     %5.2f bytes/param  (m %.2f + corrections w %.3f, v %.3f) | replay vs GPU: w %s; v %s" % (bp(Q), Q[0] / n, Q[1] / n, Q[2] / n, ulps(qw, w1), ulps(qv, v1)), flush=True)
    del w0, m0, v0, w1, m1, v1, rw, rm, rv, qw, qv
print("full fp32 state, uncompressed: 12.00 bytes/param. DONE")
