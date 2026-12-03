"""PROTOTYPE: piecewise-constant ("equality-first") lossless coder for level-indexed depth images (numba).
Real coder: adaptive multi-symbol range coder (LZMA-style carry handling), encode -> bytes -> decode -> compare.
Model (same as depth_pwc_estimate.py v2):
  A  validity bit, context = 10 causal mask neighbours
  B  valid pixel: equal to W / equal to N (not W) / other; context = run since last step in row, step position in the row
     above, sign of last step, hole flags, and the equality pattern N==NW, N==NE, W==NW, NN==N
  C  other: k = idx - W in [-15, 15], escape -> 16-bit raw; context = sign of last step, |N-W| class, NE-N class
W/N/NW/NE/NN are taken from the left-filled image, so holes never act as values. Statistics persist across frames.
Counts: init 16, +32 per symbol, halve when a context total exceeds 2^16."""
import numpy as np
from numba import njit

TOP = np.uint64(1 << 24)
M32 = np.uint64(0xFFFFFFFF)


@njit(cache=True)
def _qrun(r):
    if r <= 2: return r
    if r <= 4: return 3
    if r <= 8: return 4
    if r <= 16: return 5
    return 6


@njit(cache=True)
def _run(frames, H, W, enc, buf, nbuf):
    nf = frames.shape[0]
    # models
    cA = np.full((1024, 2), 16, np.int64); tA = np.full(1024, 32, np.int64)
    NB = 7 * 6 * 3 * 4 * 16
    cB = np.full((NB, 3), 16, np.int64); tB = np.full(NB, 48, np.int64)
    NC = 60
    cC = np.full((NC, 32), 16, np.int64); tC = np.full(NC, 512, np.int64)
    # range coder state
    low = np.uint64(0); rng = np.uint64(0xFFFFFFFF); cache = np.int64(0); csize = np.int64(1); pos = np.int64(0)
    code = np.uint64(0)
    if not enc:
        for i in range(5):
            code = ((code << np.uint64(8)) | np.uint64(buf[pos])) & M32; pos += 1
    sym = np.int64(0); vbit = np.int64(0); bsym = np.int64(0); kraw = np.int64(0)
    wref = np.int64(0); nref = np.int64(0); s3 = 0; ne = np.int64(0); cb = 0; cc = 0; tot2 = np.int64(0)
    cnt = cA[0]; tot = np.int64(1)
    for f in range(nf):
        img = frames[f]
        fill = np.zeros((H, W), np.int64)
        for y in range(H):
            run = 0; lastsign = 0; last = 0
            for x in range(W):
                # ---------------- A: mask bit
                ctx = 0; k = 0
                for (dy, dx) in ((0, -1), (0, -2), (0, -3), (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2), (-2, -1), (-2, 0)):
                    yy = y + dy; xx = x + dx
                    b = 0
                    if yy >= 0 and xx >= 0 and xx < W:
                        b = 1 if img[yy, xx] > 0 else 0
                    ctx |= b << k
                    k += 1
                for stream in range(3):
                    # choose model row + symbol (encoder) ; generic code/decode below
                    if stream == 0:
                        cnt = cA[ctx]; tot = tA[ctx]
                        if enc: sym = 1 if img[y, x] > 0 else 0
                    elif stream == 1:
                        if img[y, x] == 0 and enc: break
                        if not enc and vbit == 0: break
                        wref = fill[y, x - 1] if x > 0 else (fill[y - 1, x] if y > 0 else 1)
                        nref = fill[y - 1, x] if y > 0 else wref
                        stepabove = 3
                        if y > 0:
                            sl = x > 0 and fill[y - 1, x] != fill[y - 1, x - 1]
                            sr = x + 1 < W and fill[y - 1, x + 1] != fill[y - 1, x]
                            stepabove = 2 if (sl and sr) else (0 if sl else (1 if sr else 3))
                        holes = (1 if (x > 0 and img[y, x - 1] == 0) else 0) + 2 * (1 if (y > 0 and img[y - 1, x] == 0) else 0)
                        s3 = 0 if lastsign == 0 else (1 if lastsign > 0 else 2)
                        cb = ((_qrun(run) * 6 + (stepabove if holes == 0 else 4 + (holes >> 1))) * 3 + s3) * 4 + holes
                        nw = fill[y - 1, x - 1] if (y > 0 and x > 0) else nref
                        ne = fill[y - 1, x + 1] if (y > 0 and x + 1 < W) else nref
                        nn = fill[y - 2, x] if y > 1 else nref
                        eq = (1 if nref == nw else 0) + 2 * (1 if nref == ne else 0) + 4 * (1 if wref == nw else 0) + 8 * (1 if nn == nref else 0)
                        cb = (cb * 16 + eq) % NB
                        cnt = cB[cb]; tot = tB[cb]
                        if enc:
                            cur = img[y, x]
                            sym = 0 if cur == wref else (1 if cur == nref else 2)
                    else:
                        if bsym != 2: break
                        dn = abs(nref - wref)
                        cc = s3 * 4 + (0 if dn == 0 else (1 if dn == 1 else (2 if dn <= 3 else 3)))
                        dd = ne - nref
                        cc = cc * 5 + (0 if dd == 0 else (1 if dd == 1 else (2 if dd == -1 else (3 if dd > 1 else 4))))
                        cnt = cC[cc]; tot = tC[cc]
                        if enc:
                            kk = img[y, x] - wref
                            sym = kk + 15 if (kk >= -15 and kk <= 15) else 31
                    # ---------------- range code one symbol from (cnt, tot)
                    r = rng // np.uint64(tot)
                    if enc:
                        cum = 0
                        for s in range(sym): cum += cnt[s]
                        low += r * np.uint64(cum); rng = r * np.uint64(cnt[sym])
                    else:
                        v = code // r
                        if v >= np.uint64(tot): v = np.uint64(tot - 1)
                        cum = 0; s = 0
                        while cum + cnt[s] <= np.int64(v):
                            cum += cnt[s]; s += 1
                        sym = s
                        code -= r * np.uint64(cum); rng = r * np.uint64(cnt[sym])
                    while rng < TOP:
                        if enc:
                            if (low & M32) < np.uint64(0xFF000000) or (low >> np.uint64(32)) != 0:
                                carry = np.int64(low >> np.uint64(32))
                                t2 = cache
                                while True:
                                    buf[pos] = np.uint8((t2 + carry) & 0xFF); pos += 1
                                    t2 = 0xFF
                                    csize -= 1
                                    if csize == 0: break
                                cache = np.int64((low >> np.uint64(24)) & np.uint64(0xFF))
                            csize += 1
                            low = (low & np.uint64(0x00FFFFFF)) << np.uint64(8)
                        else:
                            code = ((code << np.uint64(8)) | np.uint64(buf[pos] if pos < nbuf else 0)) & M32; pos += 1
                        rng = (rng << np.uint64(8)) & M32
                    # ---------------- model update
                    cnt[sym] += 32
                    if stream == 0: tA[ctx] += 32; tot2 = tA[ctx]
                    elif stream == 1: tB[cb] += 32; tot2 = tB[cb]
                    else: tC[cc] += 32; tot2 = tC[cc]
                    if tot2 > 65536:
                        t3 = 0
                        for s in range(len(cnt)):
                            cnt[s] = (cnt[s] + 1) >> 1; t3 += cnt[s]
                        if stream == 0: tA[ctx] = t3
                        elif stream == 1: tB[cb] = t3
                        else: tC[cc] = t3
                    if stream == 0:
                        vbit = sym
                    elif stream == 1:
                        bsym = sym
                        if not enc:
                            if sym == 0: img[y, x] = wref
                            elif sym == 1: img[y, x] = nref
                    else:
                        if sym == 31:   # escape: raw 16-bit k + 32768 as two uniform bytes
                            for byte in range(2):
                                r = rng // np.uint64(256)
                                if enc:
                                    bv = ((img[y, x] - wref + 32768) >> (8 * (1 - byte))) & 0xFF
                                    low += r * np.uint64(bv); rng = r
                                else:
                                    bv = np.int64(code // r)
                                    if bv > 255: bv = 255
                                    code -= r * np.uint64(bv); rng = r
                                    if byte == 0: kraw = bv << 8
                                    else: kraw |= bv
                                while rng < TOP:
                                    if enc:
                                        if (low & M32) < np.uint64(0xFF000000) or (low >> np.uint64(32)) != 0:
                                            carry = np.int64(low >> np.uint64(32))
                                            t2 = cache
                                            while True:
                                                buf[pos] = np.uint8((t2 + carry) & 0xFF); pos += 1
                                                t2 = 0xFF
                                                csize -= 1
                                                if csize == 0: break
                                            cache = np.int64((low >> np.uint64(24)) & np.uint64(0xFF))
                                        csize += 1
                                        low = (low & np.uint64(0x00FFFFFF)) << np.uint64(8)
                                    else:
                                        code = ((code << np.uint64(8)) | np.uint64(buf[pos] if pos < nbuf else 0)) & M32; pos += 1
                                    rng = (rng << np.uint64(8)) & M32
                            if not enc: img[y, x] = wref + kraw - 32768
                        elif not enc:
                            img[y, x] = wref + sym - 15
                    if stream == 0 and sym == 0:
                        if not enc: img[y, x] = 0
                        break
                # ---------------- causal state after the pixel
                if img[y, x] > 0:
                    if x > 0 or y > 0:
                        wr = fill[y, x - 1] if x > 0 else (fill[y - 1, x] if y > 0 else 1)
                        if img[y, x] != wr:
                            lastsign = 1 if img[y, x] > wr else -1; run = 0
                        else:
                            run += 1
                    last = img[y, x]
                fill[y, x] = last if last > 0 else (fill[y - 1, x] if y > 0 else 1)
    if enc:
        for i in range(5):
            if (low & M32) < np.uint64(0xFF000000) or (low >> np.uint64(32)) != 0:
                carry = np.int64(low >> np.uint64(32))
                t2 = cache
                while True:
                    buf[pos] = np.uint8((t2 + carry) & 0xFF); pos += 1
                    t2 = 0xFF
                    csize -= 1
                    if csize == 0: break
                cache = np.int64((low >> np.uint64(24)) & np.uint64(0xFF))
            csize += 1
            low = (low & np.uint64(0x00FFFFFF)) << np.uint64(8)
    return pos


def encode(idx):
    """idx: int64 [F][H][W] level indices, 0 = invalid. Returns bytes."""
    F, H, W = idx.shape
    buf = np.zeros(idx.size * 3 + 1024, np.uint8)
    n = _run(np.ascontiguousarray(idx, dtype=np.int64), H, W, True, buf, 0)
    return buf[:n].tobytes()


def decode(blob, F, H, W):
    out = np.zeros((F, H, W), np.int64)
    b = np.frombuffer(blob, np.uint8).copy()
    _run(out, H, W, False, b, len(b))
    return out
