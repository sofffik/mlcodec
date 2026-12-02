"""GGUF repo mode (v0): store every quant of one model against ONE reference file, byte-exact.

A GGUF quantiser repo holds the same weights many times (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, ...). This module keeps the
finest file as the reference (F16/BF16/F32 tensors coded with mlcodec; else a Q8_0 file) and stores every other file as
  - its non-tensor bytes (header, metadata, tokenizer, padding): zstd with the reference's header as a raw dictionary,
  - tensors byte-identical to one already stored (any file): a link,
  - Q8_0 / Q4_K / Q5_K / Q6_K tensors: the block law bytes (scales, mins) as they are + the integer codes as residuals
    against pred = clip(rint((ref - b) / a)), where a and b come from the file's OWN dequantisation of each block
    (dequantise it once with every code 0 and once with every code 1). The prediction is computed the same way when
    packing and unpacking, so the rebuild is exact whatever quantiser wrote the file; how often the residual is 0
    only decides the size.
  - anything else: zstd.
Every rebuilt file is checked against its sha256.

usage: python -m mlcodec.gguf_repo pack OUT.fdlg FILE.gguf [FILE.gguf ...]
       python -m mlcodec.gguf_repo unpack OUT.fdlg DIR [NAME ...]
Needs: numpy, gguf (reader + dequantisation), zstandard.
"""
import hashlib, io, json, os, struct, sys, time
import numpy as np

MAGIC = b"FDLGGUF1"
CHUNK = 1 << 15                                                    # blocks per chunk
# block bytes, weights per block, law byte slices, code byte slice, code range (ggml struct layouts)
BLOCK = {
    "Q8_0": (34, 32, [slice(0, 2)], slice(2, 34), (-128, 127)),
    "Q4_0": (18, 32, [slice(0, 2)], slice(2, 18), (0, 15)),
    "Q4_1": (20, 32, [slice(0, 4)], slice(4, 20), (0, 15)),
    "Q5_0": (22, 32, [slice(0, 2)], slice(2, 22), (0, 31)),
    "Q5_1": (24, 32, [slice(0, 4)], slice(4, 24), (0, 31)),
    "IQ4_NL": (18, 32, [slice(0, 2)], slice(2, 18), (0, 15)),
    "Q2_K": (84, 256, [slice(0, 16), slice(80, 84)], slice(16, 80), (0, 3)),
    "Q3_K": (110, 256, [slice(96, 110)], slice(0, 96), (0, 7)),
    "Q4_K": (144, 256, [slice(0, 16)], slice(16, 144), (0, 15)),
    "Q5_K": (176, 256, [slice(0, 16)], slice(16, 176), (0, 31)),
    "Q6_K": (210, 256, [slice(192, 210)], slice(0, 192), (0, 63)),
    "IQ4_XS": (136, 256, [slice(0, 8)], slice(8, 136), (0, 15)),
    "IQ3_S": (110, 256, [slice(0, 2), slice(106, 110)], slice(2, 106), (0, 511)),
}
# how fine a type's values are, used only to choose the reference: a file may be predicted from one of its own
# fineness or finer, never from a coarser one (bits per weight, with the float types above every quant)
FINE = {"F32": 6.0, "BF16": 5.2, "F16": 5.0, "Q8_0": 4.0, "Q6_K": 3.0, "Q5_K": 2.6, "Q5_0": 2.5, "Q5_1": 2.5,
        "Q4_K": 2.2, "IQ4_XS": 2.1, "Q4_0": 2.0, "Q4_1": 2.0, "IQ4_NL": 2.0, "Q3_K": 1.5, "IQ3_S": 1.4, "Q2_K": 1.0}
TABLE = {"IQ4_NL", "IQ4_XS"}                                       # non-linear codebook: predict the nearest code value
NCODE = {"IQ3_S": 320}                                             # integer codes per block when not one per weight
KV4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
MID4 = (KV4[1:] + KV4[:-1]) / np.float32(2)
# legacy repacked types (ggml ids 31-33, 36-38): base blocks of nr rows interleaved in chunks of bsi bytes
INTERLEAVED = {"Q4_0_4_4": ("Q4_0", 4, 4), "Q4_0_4_8": ("Q4_0", 4, 8), "Q4_0_8_8": ("Q4_0", 8, 8),
               "IQ4_NL_4_4": ("IQ4_NL", 4, 4), "IQ4_NL_4_8": ("IQ4_NL", 4, 8), "IQ4_NL_8_8": ("IQ4_NL", 8, 8)}
_GRID3 = []


def _grid3():
    if not _GRID3:
        from gguf import quants
        quants.IQ3_S.init_grid()
        g = np.asarray(quants.IQ3_S.grid, np.float32).reshape(512, 4)
        _GRID3.append(g)
    return _GRID3[0]


def _ilv_index(nr, bsi):
    i = np.arange(16 * nr)
    return (i % (nr * bsi)) // bsi, (i // (nr * bsi)) * bsi + i % bsi


def deinterleave(raw, ne0, nr, bsi, xor):
    """repacked bytes -> standard 18-byte blocks in weight order (rows x blocks per row)"""
    nbx = ne0 // 32; sb = raw.reshape(-1, nbx, 18 * nr); g = sb.shape[0]
    sid, soff = _ilv_index(nr, bsi)
    qs = np.empty((g, nbx, nr, 16), np.uint8); qs[:, :, sid, soff] = sb[:, :, 2 * nr:] ^ np.uint8(xor)
    out = np.empty((g, nr, nbx, 18), np.uint8)
    out[..., 0:2] = sb[:, :, :2 * nr].reshape(g, nbx, nr, 2).transpose(0, 2, 1, 3)
    out[..., 2:] = qs.transpose(0, 2, 1, 3)
    return out.reshape(-1, 18)


def interleave(blocks, ne0, nr, bsi, xor):
    nbx = ne0 // 32; b = blocks.reshape(-1, nr, nbx, 18).transpose(0, 2, 1, 3); g = b.shape[0]
    sid, soff = _ilv_index(nr, bsi)
    sb = np.empty((g, nbx, 18 * nr), np.uint8)
    sb[:, :, :2 * nr] = b[..., 0:2].reshape(g, nbx, 2 * nr)
    sb[:, :, 2 * nr:] = b[..., 2:][:, :, sid, soff] ^ np.uint8(xor)
    return sb.reshape(-1)
FLOAT = {"F16": np.float16, "F32": np.float32, "BF16": None}


def _zstd():
    import zstandard
    return zstandard


# ---------------------------------------------------------------- integer codes <-> code bytes (llama.cpp layouts)
def codes_of(cb, ty):
    """code bytes (blocks, code bytes per block) -> integer code per weight (blocks, weights per block), int16"""
    n = cb.shape[0]
    if ty == "Q8_0":
        return cb.view(np.int8).astype(np.int16)
    if ty == "IQ3_S":                                                # [256 sign bits, 64 grid indices of 9 bits]
        bits = np.arange(8, dtype=np.uint8)
        hb = ((cb[:, 64:72, None] >> bits) & 1).reshape(n, 64).astype(np.int16)
        sg = ((cb[:, 72:104, None] >> bits) & 1).reshape(n, 256).astype(np.int16)
        return np.concatenate([sg, cb[:, 0:64].astype(np.int16) | (hb << 8)], axis=1)
    if ty in ("Q4_0", "Q4_1", "IQ4_NL", "Q5_0", "Q5_1"):
        qs = cb[:, -16:]; q = np.empty((n, 32), np.int16)
        q[:, 0:16] = qs & 15; q[:, 16:32] = qs >> 4
        if ty in ("Q5_0", "Q5_1"):
            qh = np.ascontiguousarray(cb[:, 0:4]).view("<u4").reshape(n, 1)
            q += (((qh >> np.arange(32, dtype=np.uint32)) & 1) << 4).astype(np.int16)
        return q
    if ty == "IQ4_XS":
        q = np.empty((n, 256), np.int16)
        for ib in range(8):
            s = cb[:, 16 * ib:16 * ib + 16]; q[:, 32 * ib:32 * ib + 16] = s & 15; q[:, 32 * ib + 16:32 * ib + 32] = s >> 4
        return q
    if ty in ("Q2_K", "Q3_K"):
        qs = cb[:, 0:64] if ty == "Q2_K" else cb[:, 32:96]; q = np.empty((n, 256), np.int16)
        for h in range(2):
            for j in range(4):
                v = ((qs[:, h * 32:(h + 1) * 32] >> (2 * j)) & 3).astype(np.int16)
                if ty == "Q3_K": v += (((cb[:, 0:32] >> (4 * h + j)) & 1) << 2).astype(np.int16)
                q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32] = v
        return q
    if ty in ("Q4_K", "Q5_K"):
        qs = cb[:, 0:128] if ty == "Q4_K" else cb[:, 32:160]
        q = np.empty((n, 256), np.int16)
        for g in range(4):
            q[:, g * 64:g * 64 + 32] = qs[:, g * 32:(g + 1) * 32] & 15
            q[:, g * 64 + 32:(g + 1) * 64] = qs[:, g * 32:(g + 1) * 32] >> 4
        if ty == "Q5_K":
            qh = cb[:, 0:32]
            for g in range(8):
                q[:, g * 32:(g + 1) * 32] += (((qh >> g) & 1) << 4).astype(np.int16)
        return q
    if ty == "Q6_K":
        ql = cb[:, 0:128]; qh = cb[:, 128:192]; q = np.empty((n, 256), np.int16)
        for h in range(2):
            l = ql[:, h * 64:(h + 1) * 64]; g = qh[:, h * 32:(h + 1) * 32]
            for j in range(4):
                lo = (l[:, (j % 2) * 32:(j % 2) * 32 + 32] >> (4 * (j // 2))) & 15
                q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32] = lo.astype(np.int16) + (((g >> (2 * j)) & 3).astype(np.int16) << 4)
        return q
    raise KeyError(ty)


def code_bytes(q, ty):
    """inverse of codes_of"""
    n = q.shape[0]
    if ty == "Q8_0":
        return q.astype(np.int8).view(np.uint8)
    if ty == "IQ3_S":
        w = (np.uint32(1) << np.arange(8, dtype=np.uint32))
        sg = ((q[:, 0:256] & 1).astype(np.uint32).reshape(n, 32, 8) * w).sum(axis=2).astype(np.uint8)
        idx = q[:, 256:320]
        hb = (((idx >> 8) & 1).astype(np.uint32).reshape(n, 8, 8) * w).sum(axis=2).astype(np.uint8)
        return np.concatenate([(idx & 255).astype(np.uint8), hb, sg], axis=1)
    if ty in ("Q4_0", "Q4_1", "IQ4_NL", "Q5_0", "Q5_1"):
        qs = ((q[:, 0:16] & 15) | ((q[:, 16:32] & 15) << 4)).astype(np.uint8)
        if ty not in ("Q5_0", "Q5_1"):
            return qs
        qh = ((((q >> 4) & 1).astype(np.uint32)) << np.arange(32, dtype=np.uint32)).sum(axis=1, dtype=np.uint32)
        return np.concatenate([qh.astype("<u4").view(np.uint8).reshape(n, 4), qs], axis=1)
    if ty == "IQ4_XS":
        out = np.empty((n, 128), np.uint8)
        for ib in range(8):
            out[:, 16 * ib:16 * ib + 16] = (q[:, 32 * ib:32 * ib + 16] & 15) | ((q[:, 32 * ib + 16:32 * ib + 32] & 15) << 4)
        return out
    if ty in ("Q2_K", "Q3_K"):
        qs = np.zeros((n, 64), np.uint8); hm = np.zeros((n, 32), np.uint8)
        for h in range(2):
            for j in range(4):
                v = q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32]
                qs[:, h * 32:(h + 1) * 32] |= ((v & 3) << (2 * j)).astype(np.uint8)
                if ty == "Q3_K": hm |= (((v >> 2) & 1) << (4 * h + j)).astype(np.uint8)
        return qs if ty == "Q2_K" else np.concatenate([hm, qs], axis=1)
    if ty in ("Q4_K", "Q5_K"):
        qs = np.empty((n, 128), np.uint8)
        for g in range(4):
            qs[:, g * 32:(g + 1) * 32] = (q[:, g * 64:g * 64 + 32] & 15) | ((q[:, g * 64 + 32:(g + 1) * 64] & 15) << 4)
        if ty == "Q4_K":
            return qs
        qh = np.zeros((n, 32), np.uint8)
        for g in range(8):
            qh |= (((q[:, g * 32:(g + 1) * 32] >> 4) & 1) << g).astype(np.uint8)
        return np.concatenate([qh, qs], axis=1)
    if ty == "Q6_K":
        ql = np.zeros((n, 128), np.uint8); qh = np.zeros((n, 64), np.uint8)
        for h in range(2):
            for j in range(4):
                v = q[:, h * 128 + j * 32:h * 128 + (j + 1) * 32]
                ql[:, h * 64 + (j % 2) * 32:h * 64 + (j % 2) * 32 + 32] |= ((v & 15) << (4 * (j // 2))).astype(np.uint8)
                qh[:, h * 32:(h + 1) * 32] |= (((v >> 4) & 3) << (2 * j)).astype(np.uint8)
        return np.concatenate([ql, qh], axis=1)
    raise KeyError(ty)


# ---------------------------------------------------------------- the prediction (identical in pack and unpack)
def _lawfull(GQ, ty, ref, pr, head, nh, nl, threads):
    """The predicted law, with the scales of any block whose d (or dmin) was NOT predicted right re-derived against the
    d the file itself holds. Where d is right, llama.cpp's own arithmetic is reproduced exactly and nothing is gained
    by conditioning (measured: conditioning every block made Q6_K worse, 1.24 -> 1.86 % of the file, because d / its
    own fp16 rounding is not bit-identical to the quantiser's iscale); where d is wrong, every scale of the block moves
    and conditioning is what saves it. Both sides compute the same mask from `head`, which the stored difference
    carries, so the choice costs no bits."""
    if nh >= nl:
        return pr
    m = (head != pr[:, :nh]).any(axis=1)
    k = int(m.sum())
    if k:
        v = np.concatenate([head[m], pr[m, nh:]], axis=1)
        pr[m, nh:] = GQ.lawcond(ty, np.ascontiguousarray(ref[m]), v, threads)[:, nh:]
    return pr


def _dequant(blocks, ty):
    from gguf import quants
    from gguf.constants import GGMLQuantizationType as T
    return quants.dequantize(np.ascontiguousarray(blocks).reshape(-1), T[ty]).reshape(blocks.shape[0], -1).astype(np.float32)


def predict(law_blocks, ref, ty):
    """law_blocks: whole blocks whose code bytes are ignored; ref: float32 (blocks, weights). -> predicted codes int16"""
    bs, wpb, laws, cs, (lo, hi) = BLOCK[ty]
    n = law_blocks.shape[0]
    if ty == "IQ3_S":
        return _predict_iq3s(law_blocks, ref)
    if ty in TABLE:                                                  # value = step(w) * KV4[code]: nearest table entry
        z = law_blocks.copy(); z[:, cs] = code_bytes(np.zeros((n, wpb), np.int16), ty)
        o = law_blocks.copy(); o[:, cs] = code_bytes(np.ones((n, wpb), np.int16), ty)
        with np.errstate(all="ignore"):
            step = (_dequant(o, ty) - _dequant(z, ty)) / (KV4[1] - KV4[0])
            ok = np.isfinite(step) & (step != 0)
            t = np.where(ok, ref / np.where(ok, step, np.float32(1)), np.float32(0))
        p = np.searchsorted(MID4, np.nan_to_num(t, nan=0.0)).astype(np.int16)
        return np.where(ok, p, 0).astype(np.int16)
    z = law_blocks.copy(); z[:, cs] = code_bytes(np.zeros((n, wpb), np.int16), ty)
    o = law_blocks.copy(); o[:, cs] = code_bytes(np.ones((n, wpb), np.int16), ty)
    with np.errstate(all="ignore"):                                  # random law bytes may decode to inf / nan
        b = _dequant(z, ty); a = _dequant(o, ty) - b
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        p = np.rint((ref - b) / np.where(a != 0, a, np.float32(1)))
    p = np.nan_to_num(np.where(a != 0, p, 0), nan=0.0, posinf=hi, neginf=lo)
    return np.clip(p, lo, hi).astype(np.int16)


def _predict_iq3s(law_blocks, ref):
    """signs from the sign of the reference; grid index = nearest of the 512 grid points to |ref| / step under the
    stored scales. Elementwise float32 only (no BLAS), so the result is the same on every machine."""
    n = law_blocks.shape[0]; g = _grid3(); out = np.empty((n, 320), np.int16)
    with np.errstate(all="ignore"):
        d = np.ascontiguousarray(law_blocks[:, 0:2]).view(np.float16).astype(np.float32)
        sc = law_blocks[:, 106:110]
        s8 = np.stack([sc & 15, sc >> 4], axis=2).reshape(n, 8).astype(np.float32)
        db = d * (np.float32(1) + np.float32(2) * s8)
        ok = np.isfinite(db) & (db != 0)
        a = np.abs(ref).reshape(n, 8, 32) / np.where(ok, db, np.float32(1))[:, :, None]
        a = np.nan_to_num(np.where(ok[:, :, None], a, np.float32(0)), nan=0.0, posinf=0.0).reshape(n * 64, 4)
    out[:, 0:256] = (ref < 0).reshape(n, 256)
    idx = np.empty(n * 64, np.int16); step = 1 << 15
    for i in range(0, n * 64, step):
        av = a[i:i + step]; dist = np.zeros((av.shape[0], 512), np.float32)
        for j in range(4):
            df = av[:, j:j + 1] - g[None, :, j]; dist += df * df
        idx[i:i + step] = np.argmin(dist, axis=1)
    out[:, 256:320] = idx.reshape(n, 64)
    return out


def float_bits(ref32, ty):
    """the reference converted to the tensor's own float type, as raw bits (round to nearest even, deterministic)"""
    if ty == "F32":
        return ref32.view(np.uint32)
    if ty == "F16":
        with np.errstate(all="ignore"):
            return ref32.astype(np.float16).view(np.uint16)
    u = ref32.view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    return np.where(np.isnan(ref32), ((u >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16), r)


# ---------------------------------------------------------------- reading GGUF files
def _tensors(path):
    """[(name, type name, n elements, absolute data offset, n bytes)] in file order, or None for a file the strict
    parser rejects (it is then stored whole, as opaque bytes)"""
    import mmap
    from .gguf_parse import parse, Malformed
    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size == 0: return None
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            return parse(mm)["tensors"]
        except Malformed:
            return None
        finally:
            mm.close()


def _ref_values(mm, info, w0, w1):
    """float32 values of weights w0..w1 of a reference tensor"""
    name, ty, n, off, nb = info[:5]
    if ty == "F32":
        return np.frombuffer(mm, np.float32, w1 - w0, off + 4 * w0).copy()
    if ty == "F16":
        return np.frombuffer(mm, np.float16, w1 - w0, off + 2 * w0).astype(np.float32)
    if ty == "BF16":
        u = np.frombuffer(mm, np.uint16, w1 - w0, off + 2 * w0).astype(np.uint32) << 16
        return u.view(np.float32)
    from . import _ggufq as GQ
    if GQ.supported(ty):
        bs, wpb = GQ.info(ty)[:2]
        b0, b1 = w0 // wpb, -(-w1 // wpb)
        v = GQ.dequant(ty, np.frombuffer(mm, np.uint8, (b1 - b0) * bs, off + b0 * bs).reshape(-1, bs)).reshape(-1)
        return v[w0 - b0 * wpb:w1 - b0 * wpb]
    raise KeyError(ty)


def _score_ref(path):
    """how good a reference this file is ON ITS OWN: share of bytes in float tensors, then in Q8_0"""
    ts = _tensors(path)
    if not ts: return (False, 0, -1.0, -1.0)
    tot = sum(t[4] for t in ts) or 1
    fl = sum(t[4] for t in ts if t[1] in FLOAT) / tot; q8 = sum(t[4] for t in ts if t[1] == "Q8_0") / tot
    rank = max([{"F32": 3, "BF16": 2, "F16": 1}.get(t[1], 0) for t in ts if t[4] >= 0.1 * tot] or [0])
    return (fl >= 0.5, rank if fl >= 0.5 else 0, q8, fl)             # a float file first (F32 > BF16 > F16), then Q8_0


def _pick_ref(groups):
    """Which variant of the repo to keep as the reference: the one that can SERVE the most of the other files' bytes.

    Judging a candidate on its own content is not enough. A repo whose only float file is a vision projector
    (`mmproj-*-BF16.gguf`, a few hundred MB next to several GB of quantised weights) made that projector the
    reference, so almost no tensor of the real files had one and the whole repo was stored plain: measured
    2026-12-01 on ccore/Qwen3.5-4B-3D-Coder 94.1 %, HauhauCS/Gemma4-12B-QAT 95.3 %. A candidate is now scored by the
    share of every OTHER file's tensor bytes whose tensor it actually holds (same name, same element count, a type
    the reference path can read), and only then by how fine its own values are.

    The choice minimises an ESTIMATE of the container: the reference costs what coding it alone costs (a float file
    about 0.70 of its size, a quantised one about 0.95 under zstd), a file whose tensors the reference holds costs
    about 0.05 (float reference) or 0.13 (quantised reference, round 59b), and anything else about 0.95. A reference
    is credited only for files that are not FINER than itself: a fine quant predicted from a coarse one was never
    measured, and round 60b showed that even Q4_K from Q6_K is worse than from Q8_0.

    groups: variant name -> [paths]. -> the chosen variant name."""
    from . import _ggufq as GQ
    tl = {}                                                          # path -> tensor list
    for ps in groups.values():
        for p in ps: tl[p] = _tensors(p) or []
    have = {}; size = {}; fine = {}; isfloat = {}
    for v, ps in groups.items():
        h = {}; by = {}
        for p in ps:
            for (name, ty, n, off, nb, ne0) in tl[p]:
                by[ty] = by.get(ty, 0) + nb
                if ty in FLOAT or GQ.supported(ty): h.setdefault(name, n)
        dom = max(by, key=by.get) if by else "?"
        have[v] = h; size[v] = sum(by.values()); fine[v] = FINE.get(dom, 1.0); isfloat[v] = dom in FLOAT
    best = None
    for v in groups:
        cost = size[v] * (0.70 if isfloat[v] else 0.95)
        per = 0.05 if isfloat[v] else 0.13
        for w, ps in groups.items():
            if w == v: continue
            for p in ps:
                for (name, ty, n, off, nb, ne0) in tl[p]:
                    ok = have[v].get(name) == n and FINE.get(ty, 1.0) <= fine[v]
                    cost += nb * (per if ok else 0.95)
        score = (cost, -int(isfloat[v]), size[v])                    # cheapest, then a float reference, then smaller
        if best is None or score < best[0]: best = (score, v)
    return best[1]


def _variant(path):
    """one quant variant = all shards of it: 'M-Q4_K_M-00001-of-00003.gguf' -> 'M-Q4_K_M.gguf'"""
    import re
    return re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", os.path.basename(path), flags=re.I)


def _open_refs(paths):
    """name -> (shard index, tensor info) over every reference shard, plus their maps"""
    import mmap
    info = {}; mms = []; fhs = []
    for i, p in enumerate(paths):
        fh = open(p, "rb"); fhs.append(fh)
        mms.append(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) if os.path.getsize(p) else b"")
        for t in (_tensors(p) or []): info.setdefault(t[0], (i, t))
    return info, mms, fhs


def _close_refs(mms, fhs):
    for m in mms:
        if hasattr(m, "close"): m.close()
    for f in fhs: f.close()


def _header_dict(zs, mm, path):
    ts = _tensors(path)
    first = min(t[3] for t in ts) if ts else len(mm)
    return zs.ZstdCompressionDict(bytes(mm[:first]) or b"\0", dict_type=zs.DICT_TYPE_RAWCONTENT)


# ---------------------------------------------------------------- pack
class _Out:
    def __init__(self, f):
        self.f = f; self.pos = 0; self.blobs = []

    def put(self, data):
        data = bytes(data); self.f.write(data)
        self.blobs.append((self.pos, len(data))); self.pos += len(data)
        return len(self.blobs) - 1


def _sha(mm, off, n):
    h = hashlib.sha256(); step = 1 << 26
    for i in range(off, off + n, step):
        h.update(mm[i:min(off + n, i + step)])
    return h.hexdigest()


def pack(paths, out_path, threads=None, level=1, log=print):
    import mmap
    import mlcodec
    zs = _zstd(); threads = threads or os.cpu_count()
    paths = list(paths)
    groups = {}
    for p in paths: groups.setdefault(_variant(p), []).append(p)
    best = _pick_ref(groups)
    refs = sorted(groups[best])                                     # every shard of the variant that serves the most
    order = refs + [p for p in paths if p not in refs]; nref = len(refs)
    ref_info, rmms, rfs = _open_refs(refs)
    zdict = _header_dict(zs, rmms[0], refs[0])
    zc_plain = zs.ZstdCompressor(level=9, threads=-1); zc_dict = zs.ZstdCompressor(level=19, dict_data=zdict)
    seen = {}                                                       # sha256 of tensor bytes -> (file index, segment index)
    from . import _ggufq as GQ
    man = {"version": 4, "ref": [os.path.basename(p) for p in refs], "files": []}
    stats = []
    with open(out_path, "wb") as f:
        f.write(MAGIC); o = _Out(f); o.pos = len(MAGIC)
        for fi, p in enumerate(order):
            t0 = time.time()
            fh = open(p, "rb"); mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ); size = len(mm)
            segs = []; cost = {}; pos = 0; linked = [0]
            def gap(a, b):
                if b > a:
                    zc = zc_plain if fi < nref else zc_dict
                    k = o.put(zc.compress(bytes(mm[a:b]))); segs.append({"k": "z", "len": b - a, "b": k, "d": fi >= nref})
                    cost["other"] = cost.get("other", 0) + o.blobs[k][1]
            tl = _tensors(p)
            if tl is None:
                log("  %s: rejected by the strict GGUF parser, stored whole" % os.path.basename(p)); tl = []
            for (name, ty, n, off, nb, ne0) in tl:
                gap(pos, off); pos = off + nb
                h = _sha(mm, off, nb)
                if h in seen:
                    segs.append({"k": "link", "len": nb, "f": seen[h][0], "s": seen[h][1]}); linked[0] += nb; continue
                seen[h] = (fi, len(segs))
                if fi < nref and ty in FLOAT:
                    raw = np.frombuffer(mm, np.uint16 if ty != "F32" else np.float32, nb // (2 if ty != "F32" else 4), off)
                    arr = mlcodec.as_bf16(raw.view(np.int16)) if ty == "BF16" else (raw.view(np.float16) if ty == "F16" else raw)
                    k = o.put(mlcodec.compress(arr, threads=threads, level=level))
                    segs.append({"k": "mlc", "len": nb, "b": k, "dt": {"F16": "float16", "BF16": "bfloat16", "F32": "float32"}[ty], "n": nb // (4 if ty == "F32" else 2)})
                    cost["ref " + ty] = cost.get("ref " + ty, 0) + o.blobs[k][1]
                elif fi >= nref and ty in FLOAT and name in ref_info and ref_info[name][1][2] == n and (ref_info[name][1][1] in FLOAT or GQ.supported(ref_info[name][1][1])):
                    rinfo = ref_info[name]; isz = 4 if ty == "F32" else 2; ut = np.uint32 if ty == "F32" else np.uint16
                    xb = io.BytesIO(); zero = 0; step = 1 << 24
                    for w0 in range(0, n, step):
                        w1 = min(n, w0 + step)
                        act = np.frombuffer(mm, ut, w1 - w0, off + isz * w0)
                        x = act ^ float_bits(_ref_values(rmms[rinfo[0]], rinfo[1], w0, w1), ty)
                        zero += int((x == 0).sum()); xb.write(x.tobytes())
                    xz = zc_plain.compress(xb.getvalue()); xb = None
                    if zero < 0.5 * n:                                # conversion does not explain it: code the floats alone
                        raw = np.frombuffer(mm, np.uint16 if ty != "F32" else np.float32, nb // isz, off)
                        arr = mlcodec.as_bf16(raw.view(np.int16)) if ty == "BF16" else (raw.view(np.float16) if ty == "F16" else raw)
                        mz = mlcodec.compress(arr, threads=threads, level=level)
                        if len(mz) < len(xz):
                            k = o.put(mz)
                            segs.append({"k": "mlc", "len": nb, "b": k, "dt": {"F16": "float16", "BF16": "bfloat16", "F32": "float32"}[ty], "n": nb // isz})
                            cost["float " + ty] = cost.get("float " + ty, 0) + o.blobs[k][1]; continue
                    k = o.put(xz); segs.append({"k": "fx", "len": nb, "b": k, "ty": ty, "name": name})
                    cost["float %s vs ref" % ty] = cost.get("float %s vs ref" % ty, 0) + o.blobs[k][1]
                elif fi >= nref and ((ty in BLOCK and GQ.supported(ty)) or (ty in INTERLEAVED and ne0 % 32 == 0 and (n // ne0) % INTERLEAVED[ty][1] == 0)) and name in ref_info and ref_info[name][1][2] == n and (ref_info[name][1][1] in FLOAT or GQ.supported(ref_info[name][1][1])):
                    rinfo = ref_info[name]; ilv = None; src = None; bty = ty
                    if ty in INTERLEAVED:
                        bty, nr, bsi = INTERLEAVED[ty]; rawt = np.frombuffer(mm, np.uint8, nb, off)
                        best = None
                        for xr in (0x88, 0):                             # which XOR the repacker applied
                            sb = deinterleave(rawt[:min(nb, 18 * nr * (ne0 // 32) * 64)], ne0, nr, bsi, xr)
                            rv = _ref_values(rmms[rinfo[0]], rinfo[1], 0, sb.shape[0] * 32).reshape(-1, 32)
                            hit = GQ.encode(bty, sb, rv, threads)[1]
                            if best is None or hit > best[0]: best = (hit, xr)
                        ilv = [nr, bsi, best[1]]; src = deinterleave(rawt, ne0, nr, bsi, best[1])
                    bs, wpb, laws, cs, _ = BLOCK[bty]; nblk = nb // bs
                    law = io.BytesIO(); res = io.BytesIO(); hist = np.zeros(3, np.int64); wide = False
                    nl = GQ.nlaw(bty); nh = GQ.nhead(bty); lparts = []; lhist = np.zeros(3, np.int64); lmax = 0
                    for i0 in range(0, nblk, CHUNK):
                        i1 = min(nblk, i0 + CHUNK)
                        blk = src[i0:i1] if src is not None else np.frombuffer(mm, np.uint8, (i1 - i0) * bs, off + i0 * bs).reshape(-1, bs)
                        ref = _ref_values(rmms[rinfo[0]], rinfo[1], i0 * wpb, i1 * wpb).reshape(-1, wpb)
                        r = GQ.encode(bty, blk, ref, threads)[0].reshape(-1).astype(np.int32)
                        zz = ((r << 1) ^ (r >> 31)).astype(np.uint32)       # zigzag
                        wide |= bool(zz.max(initial=0) > 255)
                        res.write(zz.astype(np.uint16).tobytes())
                        for s in laws: law.write(np.ascontiguousarray(blk[:, s]).tobytes())
                        hist += [int((r == 0).sum()), int((np.abs(r) == 1).sum()), r.size]
                        if nl:                                          # the law too, against llama.cpp's own search
                            act = GQ.lawget(bty, blk)
                            pr = _lawfull(GQ, bty, ref, GQ.lawpred(bty, ref, threads), act[:, :nh], nh, nl, threads)
                            dl = act.astype(np.int32) - pr.astype(np.int32)
                            zl = ((dl << 1) ^ (dl >> 31)).astype(np.uint32)
                            lmax = max(lmax, int(zl.max(initial=0)))
                            lparts.append(zl.astype(np.uint16).T.copy())
                            lhist += [int((dl == 0).sum()), int((np.abs(dl) <= 1).sum()), dl.size]
                    rz = np.frombuffer(res.getvalue(), np.uint16)
                    rz = rz.astype(np.uint8) if not wide else rz
                    lz = zc_plain.compress(law.getvalue()); rzz = zc_plain.compress(rz.tobytes())
                    lawp = 0; lwide = False
                    if nl and lmax < 65536:                             # one column of the law after another
                        lr = np.concatenate(lparts, axis=1) if lparts else np.zeros((nl, 0), np.uint16)
                        lwide = lmax > 255
                        lrz = zc_plain.compress((lr if lwide else lr.astype(np.uint8)).tobytes())
                        if len(lrz) < len(lz): lz = lrz; lawp = 1
                        lr = None
                    lparts = []
                    if hist[0] < 0.5 * hist[2]:                         # prediction poor: keep plain zstd if smaller
                        pz = zc_plain.compress(bytes(mm[off:off + nb]))
                        if len(pz) < len(lz) + len(rzz):
                            k = o.put(pz); segs.append({"k": "z", "len": nb, "b": k})
                            cost["plain " + ty] = cost.get("plain " + ty, 0) + o.blobs[k][1]; continue
                    kl = o.put(lz); kr = o.put(rzz)
                    segs.append({"k": "q", "len": nb, "ty": bty, "name": name, "law": kl, "res": kr, "wide": wide, "ilv": ilv, "ne0": ne0,
                                 "lawp": lawp, "lwide": lwide})
                    cost[("law vs ref " if lawp else "law ") + ty] = cost.get(("law vs ref " if lawp else "law ") + ty, 0) + o.blobs[kl][1]
                    cost["codes " + ty] = cost.get("codes " + ty, 0) + o.blobs[kr][1]
                    cost.setdefault("_hist", np.zeros(3, np.int64)); cost["_hist"] += hist
                    if nl and lawp:
                        cost.setdefault("_lhist", np.zeros(3, np.int64)); cost["_lhist"] += lhist
                else:
                    k = o.put(zc_plain.compress(bytes(mm[off:off + nb])))
                    segs.append({"k": "z", "len": nb, "b": k})
                    cost["plain " + ty] = cost.get("plain " + ty, 0) + o.blobs[k][1]
            gap(pos, size)
            sha = _sha(mm, 0, size)
            raw = arr = blk = rawt = src = sb = act = x = None          # numpy views on the map must go before it closes
            mm.close(); fh.close()
            man["files"].append({"name": os.path.basename(p), "size": size, "sha256": sha, "segs": segs})
            hist = cost.pop("_hist", None); lhist = cost.pop("_lhist", None); stored = sum(v for v in cost.values())
            st = {"file": os.path.basename(p), "size": size, "stored": stored, "pct": 100.0 * stored / max(size, 1), "linked_pct": 100.0 * linked[0] / max(size, 1),
                  "sec": time.time() - t0, "parts": {k: 100.0 * v / max(size, 1) for k, v in sorted(cost.items())}}
            if hist is not None and hist[2]:
                st["residual_zero"] = hist[0] / hist[2]; st["residual_within1"] = (hist[0] + hist[1]) / hist[2]
            if lhist is not None and lhist[2]:
                st["law_zero"] = lhist[0] / lhist[2]; st["law_within1"] = lhist[1] / lhist[2]
            stats.append(st); log(_fmt(st))
        man["blobs"] = o.blobs
        mj = json.dumps(man).encode()
        f.write(mj); f.write(struct.pack("<Q", len(mj))); f.write(MAGIC)
    _close_refs(rmms, rfs)
    return {"files": stats, "total_in": sum(s["size"] for s in stats), "total_out": os.path.getsize(out_path)}


def _fmt(st):
    s = "  %-40s %9.1f MB -> %6.2f %% (%.0f s) | %.1f %% of the file linked" % (st["file"], st["size"] / 1e6, st["pct"], st["sec"], st["linked_pct"])
    if "residual_zero" in st:
        s += " | codes exact %.2f %%, within 1 %.2f %%" % (100 * st["residual_zero"], 100 * st["residual_within1"])
    if "law_zero" in st:
        s += " | law exact %.2f %%, within 1 %.2f %%" % (100 * st["law_zero"], 100 * st["law_within1"])
    return s + " | " + ", ".join("%s %.2f" % kv for kv in st["parts"].items())


# ---------------------------------------------------------------- unpack
def _manifest(f):
    f.seek(0, 2); end = f.tell(); f.seek(end - 16); n, magic = struct.unpack("<Q8s", f.read(16))
    if magic != MAGIC: raise ValueError("not an FDLGGUF1 container")
    f.seek(end - 16 - n); return json.loads(f.read(n))


def _validate(man, csize):
    """the container is untrusted too: every blob inside the file, every segment index and length consistent"""
    if man.get("version") != 4: raise ValueError("container: format version %r, this build reads 4" % man.get("version"))
    bl = man.get("blobs"); fs = man.get("files")
    if not isinstance(bl, list) or not isinstance(fs, list) or not fs: raise ValueError("container: bad manifest")
    for a, n in bl:
        if not (isinstance(a, int) and isinstance(n, int) and 0 <= a and 0 <= n and a + n <= csize): raise ValueError("container: blob out of range")
    names = set()
    for fi, x in enumerate(fs):
        nm = x["name"]
        if os.path.basename(nm) != nm or nm in ("", ".", "..") or nm in names: raise ValueError("container: bad file name %r" % nm)
        names.add(nm)
        if sum(sg["len"] for sg in x["segs"]) != x["size"]: raise ValueError("container: segments of %s do not add up" % nm)
        for sg in x["segs"]:
            if sg["len"] < 0: raise ValueError("container: negative length")
            for key in ("b", "law", "res"):
                if key in sg and not 0 <= sg[key] < len(bl): raise ValueError("container: blob index out of range")
            if sg["k"] == "link":
                if not 0 <= sg["f"] <= fi or not 0 <= sg["s"] < len(fs[sg["f"]]["segs"]) or fs[sg["f"]]["segs"][sg["s"]]["len"] != sg["len"] or (sg["f"] == fi and sg["s"] >= x["segs"].index(sg)):
                    raise ValueError("container: bad link")
            if sg["k"] == "q" and (sg["ty"] not in BLOCK or sg["len"] % BLOCK[sg["ty"]][0]): raise ValueError("container: bad quant segment")
            if sg.get("lawp"):
                from . import _ggufq as _GQ
                if not _GQ.nlaw(sg["ty"]): raise ValueError("container: %s has no predicted law" % sg["ty"])
            if sg["k"] == "q" and sg.get("ilv"):
                nr, bsi, xr = sg["ilv"]; ne0 = sg.get("ne0")
                if nr not in (4, 8) or bsi not in (4, 8) or xr not in (0, 0x88) or not isinstance(ne0, int) or ne0 <= 0 or ne0 % 32 or sg["len"] % (ne0 // 32 * 18 * nr):
                    raise ValueError("container: bad interleave parameters")
            if sg["k"] == "mlc" and sg["n"] * (4 if sg["dt"] == "float32" else 2) != sg["len"]: raise ValueError("container: bad float segment")
            if sg["k"] == "fx" and (sg.get("ty") not in FLOAT or sg["len"] % (4 if sg["ty"] == "F32" else 2)): raise ValueError("container: bad float residual segment")
    rl = man.get("ref")
    if not isinstance(rl, list) or not rl or rl != [x["name"] for x in fs[:len(rl)]]: raise ValueError("container: reference files are not first")


def unpack(container, out_dir, names=None, threads=None, log=print):
    import mmap
    import mlcodec
    zs = _zstd(); threads = threads or os.cpu_count()
    from . import _ggufq as GQ
    os.makedirs(out_dir, exist_ok=True)
    cf = open(container, "rb"); man = _manifest(cf); blobs = man["blobs"]
    def blob(k):
        a, n = blobs[k]; cf.seek(a); return cf.read(n)
    _validate(man, os.path.getsize(container))
    files = man["files"]; want = set(names) if names else {x["name"] for x in files}
    nref = len(man["ref"]); need = set(want) | set(man["ref"])
    for x in files:                                                  # files that links point into
        if x["name"] in want:
            for s in x["segs"]:
                if s["k"] == "link": need.add(files[s["f"]]["name"])
    zdict = None; ref_info = None; rmms = []; rfs = []
    done = []
    for fi, x in enumerate(files):
        if x["name"] not in need: continue
        t0 = time.time(); path = os.path.join(out_dir, x["name"])
        if fi >= nref and zdict is None:
            rp = [os.path.join(out_dir, nm) for nm in man["ref"]]
            ref_info, rmms, rfs = _open_refs(rp)
            zdict = _header_dict(zs, rmms[0], rp[0])
        zd_plain = zs.ZstdDecompressor(); zd_dict = zs.ZstdDecompressor(dict_data=zdict) if zdict else None
        offs = []
        with open(path, "wb") as f:
            for si, s in enumerate(x["segs"]):
                offs.append(f.tell())
                if s["k"] == "z":
                    zd = zd_dict if s.get("d") else zd_plain
                    f.write(zd.decompress(blob(s["b"]), max_output_size=s["len"]))
                elif s["k"] == "mlc":
                    a = mlcodec.decompress(blob(s["b"]), s["dt"], (s["n"],), threads=threads)
                    if hasattr(a, "numpy"):                          # torch tensor; bfloat16 has no numpy dtype
                        import torch
                        a = (a.view(torch.int16) if a.dtype == torch.bfloat16 else a).numpy()
                    else:
                        a = np.asarray(a)
                    f.write(a.view(np.uint8).tobytes())
                elif s["k"] == "fx":
                    ty = s["ty"]; isz = 4 if ty == "F32" else 2; ut = np.uint32 if ty == "F32" else np.uint16; n = s["len"] // isz
                    xr = np.frombuffer(zd_plain.decompress(blob(s["b"]), max_output_size=s["len"]), ut)
                    if xr.size != n: raise ValueError("container: float residual has the wrong length")
                    rinfo = ref_info[s["name"]]; step = 1 << 24
                    for w0 in range(0, n, step):
                        w1 = min(n, w0 + step)
                        f.write((xr[w0:w1] ^ float_bits(_ref_values(rmms[rinfo[0]], rinfo[1], w0, w1), ty)).tobytes())
                elif s["k"] == "link":
                    f.flush(); src = files[s["f"]]; sp = os.path.join(out_dir, src["name"])
                    so = sum(seg["len"] for seg in src["segs"][:s["s"]])
                    with open(sp, "rb") as g:
                        g.seek(so); left = s["len"]
                        while left:
                            c = g.read(min(left, 1 << 26)); f.write(c); left -= len(c)
                elif s["k"] == "q":
                    ty = s["ty"]; bs, wpb, laws, cs, _ = BLOCK[ty]; nblk = s["len"] // bs; nc = NCODE.get(ty, wpb)
                    nl = GQ.nlaw(ty) if s.get("lawp") else 0
                    nh = GQ.nhead(ty) if nl else 0
                    if nl:
                        lw = np.frombuffer(zd_plain.decompress(blob(s["law"]), max_output_size=nblk * nl * 2),
                                           np.uint16 if s.get("lwide") else np.uint8)
                        if lw.size != nblk * nl: raise ValueError("container: law residual has the wrong length")
                        lawb = lw.reshape(nl, nblk)
                    else:
                        lawb = np.frombuffer(zd_plain.decompress(blob(s["law"]), max_output_size=nblk * bs), np.uint8)
                    res = np.frombuffer(zd_plain.decompress(blob(s["res"]), max_output_size=nblk * nc * 2), np.uint16 if s["wide"] else np.uint8)
                    if res.size != nblk * nc: raise ValueError("container: residual stream has the wrong length")
                    ilv = s.get("ilv"); parts = []
                    lw = sum(sl.stop - sl.start for sl in laws); lp = 0
                    for i0 in range(0, nblk, CHUNK):
                        i1 = min(nblk, i0 + CHUNK); m = i1 - i0
                        blk = np.zeros((m, bs), np.uint8)
                        ref = _ref_values(rmms[ref_info[s["name"]][0]], ref_info[s["name"]][1], i0 * wpb, i1 * wpb).reshape(-1, wpb)
                        if nl:                                       # the law from llama.cpp's own search + the stored difference
                            zl = lawb[:, i0:i1].astype(np.int32).T
                            dl = (zl >> 1) ^ -(zl & 1)
                            pr = GQ.lawpred(ty, ref, threads)
                            head = ((pr[:, :nh].astype(np.int32) + dl[:, :nh]) & 0xFFFF).astype(np.uint16)
                            pr = _lawfull(GQ, ty, ref, pr, head, nh, nl, threads)
                            GQ.lawput(ty, blk, ((pr.astype(np.int32) + dl) & 0xFFFF).astype(np.uint16))
                        else:
                            for sl in laws:
                                w = sl.stop - sl.start
                                blk[:, sl] = lawb[lp:lp + m * w].reshape(m, w); lp += m * w
                        zz = res[i0 * nc:i1 * nc].astype(np.int32)
                        r = (zz >> 1) ^ -(zz & 1)
                        GQ.decode(ty, blk, ref, r.reshape(m, nc).astype(np.int16), threads)
                        if ilv: parts.append(blk)
                        else: f.write(blk.tobytes())
                    if ilv:
                        f.write(interleave(np.concatenate(parts), s["ne0"], ilv[0], ilv[1], ilv[2]).tobytes())
                else:
                    raise ValueError("unknown segment kind %r" % s["k"])
        h = hashlib.sha256()
        with open(path, "rb") as g:
            for c in iter(lambda: g.read(1 << 26), b""): h.update(c)
        ok = h.hexdigest() == x["sha256"]
        log("  %-40s rebuilt %s (%.0f s, %.0f MB/s)" % (x["name"], "EXACT" if ok else "MISMATCH", time.time() - t0, x["size"] / 1e6 / max(time.time() - t0, 1e-9)))
        if not ok: raise ValueError("rebuilt %s does not match its sha256" % x["name"])
        done.append(path)
    _close_refs(rmms, rfs)
    cf.close()
    return done


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "pack":
        r = pack(sys.argv[3:], sys.argv[2])
        print("total %.1f MB -> %.1f MB = %.2f %%" % (r["total_in"] / 1e6, r["total_out"] / 1e6, 100.0 * r["total_out"] / r["total_in"]))
    elif len(sys.argv) >= 4 and sys.argv[1] == "unpack":
        unpack(sys.argv[2], sys.argv[3], sys.argv[4:] or None)
    else:
        print(__doc__)
