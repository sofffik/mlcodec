"""Which upstream tensors make up the GGUF tensors that pair with no single one (ccore Qwen3.5-4B: converter-concatenated
q/k/v, linear-attention projections)? For each unpaired Q8_0 tensor: same-layer upstream tensors with the same row
length; every subset of 2-4 whose rows add up, in every order; exactness of the Q8_0 codes (ggml's own unrounded-scale
path) on 8 rows spread over the whole tensor. Runner only (range requests)."""
import itertools, mmap, re, numpy as np
import lowrank as L
from mlcodec import _ggufq as C
Q = L.remote("ccore/Qwen3.5-4B-3D-Coder", "Qwen3.5-4B-3D-Coder-Q8_0.gguf"); T = {t[0]: t for t in Q.tl}
st, S = L.st_of("ccore/Qwen3.5-4B-3D-Coder")
shape = {k: (ct[2] // ct[5], ct[5]) for k, (p, ct) in S.items() if len(ct) > 5 and ct[5]}
bycount = {}
for k, (p, ct) in S.items(): bycount.setdefault(ct[2], []).append(k)
un = [t for t in Q.tl if t[1] == "Q8_0" and t[2] not in bycount]
print("CP Q8_0 tensors %d, with no upstream tensor of the same element count %d; kinds: %s" % (sum(t[1] == "Q8_0" for t in Q.tl), len(un),
      sorted({re.sub(r"blk\.\d+\.", "blk.N.", t[0]) for t in un})), flush=True)
done = set()
for t in un:
    kind = re.sub(r"blk\.\d+\.", "blk.N.", t[0])
    if kind in done: continue
    done.add(kind); num = re.findall(r"blk\.(\d+)\.", t[0]); c = t[5]; rows = t[2] // c
    cands = [k for k in S if num and re.search(r"layers\.%s\." % num[0], k) and k in shape and shape[k][1] == c]
    print("CP %-34s %d x %d | same-layer upstream tensors with row length %d: %s" % (t[0], rows, c, c, [(k.split("layers.%s." % num[0])[-1], shape[k][0]) for k in cands]), flush=True)
    found = None
    for r in (2, 3, 4):
        for sub in itertools.combinations(cands, r):
            if sum(shape[k][0] for k in sub) != rows: continue
            for perm in itertools.permutations(sub):
                cum = np.cumsum([0] + [shape[k][0] for k in perm]); ok = tot = 0
                for ri in np.linspace(0, rows - 1, 8).astype(int):
                    j = int(np.searchsorted(cum, ri, side="right") - 1); k = perm[j]; p, ct = S[k]; lr = ri - cum[j]
                    a, b = L.X.span(t, ri * c, (ri + 1) * c); Q.need(a, b)
                    with open(Q.path, "rb") as f:
                        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); act = np.frombuffer(m, np.uint8, c // 32 * 34, t[3] + ri * c // 32 * 34).reshape(-1, 34).copy(); m.close()
                    x = L.vals(None, ct, lr * c, (lr + 1) * c, st, p).astype(np.float32).reshape(-1, 32)
                    e = (C.encode("Q8_0", act, x, None, cq=C.CQ_TRY[0])[0] == 0).all(1); ok += int(e.sum()); tot += e.size
                if ok / tot > 0.99: found = (perm, ok / tot); break
            if found: break
        if found: break
    print("CP   -> %s" % ("rows = " + " + ".join(k.split(".")[-2] for k in found[0]) + " (%.4f of sampled blocks exact)" % found[1] if found else "no subset of 2-4 in any order reproduces the rows (a transform, not a plain concatenation)"), flush=True)
st.close(); Q.close()
