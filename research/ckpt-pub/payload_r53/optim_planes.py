"""Part C of the Adam experiment: where ZipNN is ahead on fine-tuned weights taken alone. Appended to test_optim2.py by exec."""
print("\nC. byte planes of the arrays taken alone (entropy in bits of 8; 8.00 = nothing to gain)")
def H(x):
    c = np.bincount(x, minlength=256); p = c[c > 0] / x.size; return float(-(p * np.log2(p)).sum())
def planes(name, a, mask=None):
    u = a.view(np.uint32)
    if mask is not None: u = u[mask]
    if u.size < 1000: return
    b0 = (u & 0xFF).astype(np.uint8); b1 = ((u >> 8) & 0xFF).astype(np.uint8); hi = np.ascontiguousarray((u >> 16).astype(np.uint16))
    hp = 100.0 * len(mlcodec.compress(hi.view(np.float16), level=0)) / hi.nbytes
    cur = 100.0 * len(mlcodec.compress(np.ascontiguousarray(u).view(np.float32), level=0)) / (u.size * 4)
    est = (16 * hp / 100 + H(b1) + H(b0)) / 32 * 100
    # second estimate: the middle byte coded knowing the low bits of the high half (bits 16..19)
    ctx = ((u >> 16) & 0xF).astype(np.int64); hc = 0.0
    for c in range(16):
        k = ctx == c
        if k.any(): hc += H(b1[k]) * k.sum()
    hc /= u.size
    print("   %-34s %5.1f M values: now %6.2f%%; high half through the 16-bit coder %6.2f%% of its 16 bits; middle byte %.2f bits (%.2f knowing 4 bits above it), low byte %.2f bits -> estimate %6.2f%%" % (
        name, u.size / 1e6, cur, hp, H(b1), hc, H(b0), est), flush=True)
st = S[T]["optimizer"]["state"]
touched = np.concatenate([st[i]["exp_avg_sq"].numpy().ravel() for i in sorted(st)]).view(np.uint32) != 0
planes("weights, all", w)
planes("weights, never touched by training", w, ~touched)
planes("weights, touched", w, touched)
planes("first moments, non-zero", m, m.view(np.uint32) != 0)
planes("second moments, non-zero", v, v.view(np.uint32) != 0)
u = w.view(np.uint32)[~touched]
if u.size > 1000:
    f = w[~touched].astype(np.float64); back = f / (1 - LR * WD) ** T; h16 = back.astype(np.float16).astype(np.float64)
    print("   never-touched weights: undoing %d steps of weight decay lands within 1e-6 (relative) of a 16-bit number for %.1f%% of them" % (T, 100 * np.mean(np.abs(back - h16) <= 1e-6 * np.abs(h16) + 1e-30)))
