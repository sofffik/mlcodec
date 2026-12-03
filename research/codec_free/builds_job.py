"""Builds of llama-quantize by other compilers: which fused-site mask reproduces each build's files?
Quant files made on GitHub runners (gcc, Apple clang arm64 / x86_64, MSVC) from one F16 file, with and without one
matrix (.github/workflows/builds.yml). For each file and type: up to 4 tensors, whole rows from the middle
(about 2^17 weights); exact share under the masks the package knows; if under 99.9 %, a greedy search over the
fused sites from two starts (no fusion, FZ_GCC) - as research/intcoder/cbx/unsearch.py did for the gcc builds.
usage: builds_job.py <f16 gguf> <matrix file> <dir with <build>/*.gguf> ..."""
import collections, mmap, os, re, sys, time
import numpy as np
from mlcodec import gguf_repo as G, _ggufq as C, imatrix as IMX
from derive_exact import exact_blocks

F16, IMF = sys.argv[1], sys.argv[2]; IMV = IMX.parse(open(IMF, "rb").read())
REF = {t[0]: t for t in G._tensors(F16)}; fr = open(F16, "rb"); RM = mmap.mmap(fr.fileno(), 0, access=mmap.ACCESS_READ)


def samples(path, matrix):
    """{type: [(x, act, q, R)]} for up to 4 tensors a type"""
    by = collections.defaultdict(list)
    for t in G._tensors(path):
        name, ty, n, off, nb, ne0 = t[:6]
        if ty in G.FLOAT or ty not in G.BLOCK or not (ty in C.CBX or C.supported(ty)) or name not in REF or ne0 <= 0 or n % ne0: continue
        by[ty].append(t)
    out = {}
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for ty, ts in by.items():
            bs, wpb = G.BLOCK[ty][0], G.BLOCK[ty][1]; got = []
            for t in sorted(ts, key=lambda t: -t[4])[::max(1, len(ts) // 4)][:4]:
                name, _, n, off, nb, ne0 = t[:6]; rows = n // ne0; nr = max(1, min(rows, (1 << 17) // ne0)); r0 = (rows - nr) // 2; w0, w1 = r0 * ne0, (r0 + nr) * ne0
                if ne0 % wpb: continue
                i0, m = w0 // wpb, (w1 - w0) // wpb
                act = np.frombuffer(mm, np.uint8, m * bs, off + i0 * bs).reshape(m, bs).copy(); xx = G._ref_values(RM, REF[name], w0, w1).astype(np.float32).copy()
                qv = IMV.get(name) if matrix else None
                q = np.ascontiguousarray(np.tile(qv.astype(np.float32), nr).reshape(-1, wpb)) if qv is not None and qv.size == ne0 else None
                got.append((xx.reshape(-1, wpb), act, q, [(ne0, xx, m)]))
            if got: out[ty] = got
        mm.close()
    return out


def score(ty, S, fz=None, gz=None):
    """blocks exact over the samples: under the package's masks (fz None) or under exactly this mask"""
    keep = (C.FZ_TRY, C.CBX_TRY)
    if fz is not None: C.FZ_TRY = (0, fz) if fz else (0,); C.CBX_TRY = ((fz, gz),)
    try:
        tot = ex = 0; lab = collections.Counter()
        for x, act, q, R in S:
            res = exact_blocks(ty, x, act, q, R)
            if not res: continue
            l, k, ok = max(res, key=lambda r: int(r[2].sum())); tot += len(ok); ex += int(ok.sum()); lab[l] += 1
        return ex, tot, lab.most_common(1)[0][0] if lab else "-"
    finally: C.FZ_TRY, C.CBX_TRY = keep


def search(ty, S):
    cbx = ty in C.CBX; fbits = (0, 1) + (tuple(range(19, 33)) if ty == "IQ2_XXS" else ()) if cbx else tuple(range(64)); gbits = tuple(range(13)) if cbx else ()
    best = None
    for fz, gz in ((0, 0), (C.FZ_GCC, C.GZ_ALL)):
        cur = score(ty, S, fz, gz)[0]
        for _ in range(3):
            ch = False
            for kind, b in [("f", b) for b in fbits] + [("g", b) for b in gbits]:
                f2, g2 = (fz ^ (1 << b), gz) if kind == "f" else (fz, gz ^ (1 << b)); v = score(ty, S, f2, g2)[0]
                if v > cur: fz, gz, cur, ch = f2, g2, v, True
            if not ch: break
        if best is None or cur > best[0]: best = (cur, fz, gz)
    return best


for d in sys.argv[3:]:
    build = os.path.basename(d.rstrip("/")); info = open(os.path.join(d, "compiler.txt"), errors="replace").read().strip().replace("\n", " | ")[:200] if os.path.exists(os.path.join(d, "compiler.txt")) else "?"
    print("BJ build %s: %s" % (build, info), flush=True)
    for fn in sorted(f for f in os.listdir(d) if f.endswith(".gguf")):
        matrix = "-mx" in fn; t0 = time.time(); S = samples(os.path.join(d, fn), matrix)
        for ty, ss in sorted(S.items()):
            ex, tot, lab = score(ty, ss); line = "BJ %-8s %-22s %-8s %2d tensors %6d blocks | known masks: %8.3f %% exact (%s)" % (build, fn, ty, len(ss), tot, 100.0 * ex / max(tot, 1), lab)
            if ex < 0.999 * tot:
                b = search(ty, ss); line += " | searched: %8.3f %% exact, fz %x gz %x" % (100.0 * b[0] / max(tot, 1), b[1], b[2])
            print(line + " | %.0f s" % (time.time() - t0), flush=True)
