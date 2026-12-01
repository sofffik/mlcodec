"""Full training checkpoints (weights + optimizer state + Python metadata).

    import mlcodec
    mlcodec.torch_save("step1000.fdls", {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": 1000,
    })
    ckpt = mlcodec.torch_load("step1000.fdls")
    # tensor leaves can be decoded straight onto a torch device when requested
    ckpt = mlcodec.torch_load("step1000.fdls", map_location="cuda:0")

    # later checkpoint, coded against the one still held in memory
    w = mlcodec.TorchCheckpointWriter()
    w.save("step1000.fdls", state)
    w.save("step1001.fdls", next_state)          # delta, no file read
    state = mlcodec.torch_load("step1001.fdls", prev=previous_state)

Only tensor leaves are coded. Every other Python value is stored as JSON metadata by
default, so loading an untrusted file cannot execute code. Pass allow_pickle=True only
for trusted checkpoints that need arbitrary Python objects.
The result is bitwise exact: decoded tensors have the same bytes as the originals.

File format FDLT2CKP (version 2): magic, JSON (or explicit pickle) metadata blob,
tensor payloads, JSON footer, footer length. No change to the fdl4 bitstream.
Copyright (c) 2026 Sofia Budman.
"""
import collections
import copy
import ctypes
import hashlib
import json
import os
import pickle
import struct
import tempfile
import weakref

import numpy as np

from concurrent.futures import ThreadPoolExecutor

from . import (Bf16Array, THREADS, _SMALL, _W, _as_numpy, _cast_ref, _check_blob, _lib,
               _check_payload_digest, _blob_digest, _contig, _decode_into,
               _decode_stream, _encode_into, _encode_stream, _from_numpy, _np_dtype, _read_exact, trim)

MAGIC = b"FDLT2CKP"
VERSION = 2
_PICKLE = 5


def _is_tensor(v):
    if isinstance(v, (np.ndarray, Bf16Array)) or hasattr(v, "_mlcodec_decode"):
        return True
    try:
        import torch
        return isinstance(v, torch.Tensor)
    except ImportError:
        return False


def _comp(c):
    if isinstance(c, str):
        return ["s", c]
    if isinstance(c, int):
        return ["i", c]
    raise TypeError("torch_checkpoint: dict keys must be str or int, got %r" % (c,))


def _uncomp(c):
    return c[1] if c[0] == "s" else int(c[1])


def _key(path):
    return json.dumps([_comp(c) for c in path], separators=(",", ":"))


def _walk(v, path, tensors, others):
    """Split an object into tensor leaves and everything else; keep its shape in a schema."""
    if _is_tensor(v):
        k = _key(path)
        if k in tensors or k in others:
            raise ValueError("torch_checkpoint: duplicate path %s" % k)
        tensors[k] = v
        return {"k": "t", "id": k}

    if isinstance(v, dict):
        children = []
        for key, val in v.items():
            if not isinstance(key, (str, int)):
                raise TypeError("torch_checkpoint: dict keys must be str or int, got %r" % (key,))
            children.append({"key": _comp(key), "node": _walk(val, path + (key,), tensors, others)})
        return {"k": "d", "c": children}

    if isinstance(v, (list, tuple)):
        kind = "l" if isinstance(v, list) else "p"
        return {"k": kind, "c": [_walk(x, path + (i,), tensors, others) for i, x in enumerate(v)]}

    if isinstance(v, np.generic):
        v = v.item()
    k = _key(path)
    if k in tensors or k in others:
        raise ValueError("torch_checkpoint: duplicate path %s" % k)
    others[k] = v
    return {"k": "o", "id": k}


def _flatten(obj):
    tensors, others = {}, {}
    schema = _walk(obj, (), tensors, others)
    return tensors, others, schema


def _digest(a):
    a = _contig(a)
    h = hashlib.blake2b(digest_size=16)
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _shared_key(a, dt):
    """Identity of the memory a tensor occupies, or None when it cannot be established cheaply.

    Two tensors of one checkpoint that share the same memory hold the same bytes - that is how tied weights (an output
    layer tied to the input embedding) appear in a live model. The test costs nothing and is exact: no hashing, and no
    earlier tensor has to be kept in memory to compare against. Tensors that merely happen to be equal while sitting
    in separate memory are NOT linked; finding those would mean a digest of every tensor at save time, which costs
    more than it saves.
    """
    try:
        if not a.flags["C_CONTIGUOUS"] or not a.nbytes:
            return None
        return (dt, tuple(a.shape), int(a.ctypes.data), int(a.nbytes))
    except Exception:
        return None


def _as_code_view(a):
    """An integer/bool tensor seen as whole 16- or 32-bit words, so the coder's own paths can take its bit patterns,
    or None when that is not possible.

    The coder reads 16- and 32-bit words; what the bits mean does not change the round trip (and a block that does not
    compress is stored as it is, never above raw + 1 byte). Measured on 4 M values, coded size against storing raw:
    int64 token ids 32.4 %, int32 token ids 64.0 %, uint16 ids 82.9 %, int32 indices 0..255 50.5 %, a 0/1 mask in
    int32 15.8 % - all exact. A generic coder still does better here (lzma 22.4 / 44.4 / 80.9 / 26.1 / 3.7 %), so an
    integer path of our own is the proper answer; this only stops a checkpoint's integer tensors from costing their
    full size. One-byte types stay raw: they have no whole-word view.
    """
    try:
        it = a.dtype.itemsize
        if a.nbytes == 0 or a.dtype.kind not in "iub":
            return None
        if it == 2:
            return a.view(np.int16), "float16"
        if it == 4:
            return a.view(np.int32), "float32"
        if it == 8:
            return a.reshape(-1).view(np.int32), "float32"        # two 32-bit words per value
        return None
    except Exception:
        return None


def _plan_tensor(obj, ref_obj, dup=None, key=None):
    """-> (footer entry, raw bytes or None, encode job or None)

    `dup` (a dict kept across the tensors of one file) links a tensor that shares its memory with an earlier one: it
    is then stored as a name instead of as data.
    """
    a, dt = _as_numpy(obj)
    shared = _shared_key(a, dt) if dup is not None and key is not None else None
    if shared is not None:
        if shared in dup:
            return {"dtype": dt, "shape": list(a.shape), "raw": int(a.nbytes),
                    "kind": "same", "src": dup[shared], "len": 0}, b"", None
        dup[shared] = key
    a = _contig(a)
    info = {"dtype": dt, "shape": list(a.shape), "raw": int(a.nbytes)}
    if dt not in _W:                                   # ints, bools, enums
        code = _as_code_view(a)                        # whole 16- or 32-bit words? then the coder can take the bit patterns
        if code is None:
            raw = a.tobytes()
            info.update(kind="raw", len=len(raw), digest=_blob_digest(raw))
            return info, raw, None
        view, cdt = code
        info.update(kind="fdl4", w=_W[cdt], ref=False, code_dtype=cdt, code_shape=list(view.shape))
        return info, None, (view, _W[cdt], None)
    ref = None
    if ref_obj is not None:
        r, rdt = _as_numpy(ref_obj)
        if rdt == dt and r.shape == a.shape:
            ref = _contig(r)
        elif rdt in _W and r.shape == a.shape:         # a reference of another float type: converted, and its type recorded
            ref = _contig(_cast_ref(_contig(r), rdt, dt))
            info["ref_cast"] = rdt
    # No separate digests: the fdl4 stream carries a checksum of every decoded block, which the decoder verifies.
    # It catches damaged payloads and a wrong reference alike, in the codec's own threads.
    info.update(kind="fdl4", w=_W[dt], ref=ref is not None)
    return info, None, (a, _W[dt], ref)


_REPLAY_MUL, _REPLAY_FMA = 256, 64        # most optimizer steps replayed one by one, per kind


def _group_of(p, g):
    """the param group of the earlier optimizer state p that holds the same parameters as group g, or None"""
    try:
        want = list(g.get("params", []) or [])
        for pg in p.get("param_groups", []) or []:
            if isinstance(pg, dict) and list(pg.get("params", []) or []) == want:
                return pg
    except Exception:
        pass
    return None


def _decay_plan(obj, prev):
    """An optimizer's running averages change in a known way where the gradient was zero: `exp_avg_sq` (RMSprop:
    `square_avg`) is multiplied by beta2 (alpha) every step, `exp_avg` moves towards zero by 1 - beta1 of itself.
    Looks for optimizer state dicts ({"state": {...}, "param_groups": [...]}) present in both obj and prev and returns
    {tensor key: [candidate predictions]}, each candidate a dict that goes into the footer as it is:
      {"kind": "mul32", "c": hex of the float32 factor, "steps": K}   K float32 multiplications, as the optimizer does them
      {"kind": "fma",   "c": hex of float32(1 - beta1), "steps": K}   K times x - c * x with one rounding (fused form)
      {"kind": "pow",   "c": hex of the float64 factor ** K}          one multiplication, for long gaps"""
    out = {}

    def num(x):
        try:
            return int(_as_numpy(x)[0].reshape(-1)[0]) if _is_tensor(x) else int(x)
        except Exception:
            return None

    def walk(v, p, path):
        if isinstance(v, dict):
            if (isinstance(v.get("state"), dict) and isinstance(v.get("param_groups"), (list, tuple))
                    and isinstance(p, dict) and isinstance(p.get("state"), dict)):
                for g in v["param_groups"]:
                    if not isinstance(g, dict):
                        continue
                    betas = g.get("betas") if isinstance(g.get("betas"), (list, tuple)) and len(g["betas"]) > 1 else (None, None)
                    bases = (("exp_avg_sq", betas[1], False), ("square_avg", g.get("alpha"), False), ("exp_avg", betas[0], True))
                    pg = _group_of(p, g)
                    for pid in g.get("params", []) or []:
                        st, pst = v["state"].get(pid), p["state"].get(pid)
                        if not isinstance(st, dict) or not isinstance(pst, dict):
                            continue
                        # the step count of each parameter, or of its group (DeepSpeed keeps it in param_groups)
                        sa = st["step"] if "step" in st else g.get("step")
                        sb = pst["step"] if "step" in pst else (pg.get("step") if isinstance(pg, dict) else None)
                        if sa is None or sb is None:
                            continue
                        a, b = num(sa), num(sb)
                        if a is None or b is None or not 0 < a - b <= 1000000:
                            continue
                        K = a - b
                        for name, base, first in bases:
                            if base is None or name not in st or name not in pst:
                                continue
                            try:
                                base = float(base)
                            except (TypeError, ValueError):
                                continue
                            if not 0.0 < base < 1.0:
                                continue
                            cands = []
                            if 0.0 < base ** K < 1.0:
                                cands.append({"kind": "pow", "c": (base ** K).hex()})
                            c32 = float(np.float32(base))
                            if K <= _REPLAY_MUL and 0.0 < c32 < 1.0:
                                cands.append({"kind": "mul32", "c": c32.hex(), "steps": K})
                            w32 = float(np.float32(1.0 - base))
                            if first and K <= _REPLAY_FMA and 0.0 < w32 < 1.0:
                                cands.append({"kind": "fma", "c": w32.hex(), "steps": K})
                            if cands:
                                out[_key(path + ("state", pid, name))] = cands
            for key, val in v.items():
                if isinstance(key, (str, int)):
                    walk(val, p.get(key) if isinstance(p, dict) else None, path + (key,))
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(x, p[i] if isinstance(p, (list, tuple)) and i < len(p) else None, path + (i,))

    walk(obj, prev, ())
    return out


def _step_gap(obj, prev):
    """How many optimizer steps lie between two checkpoints, when they say so: the most common positive difference of
    the per-parameter `step` entries of optimizer states, else of a top-level step counter. None when unknown."""
    gaps = {}

    def num(x):
        try:
            return int(_as_numpy(x)[0].reshape(-1)[0]) if _is_tensor(x) else int(x)
        except Exception:
            return None

    def add(a, b):
        a, b = num(a), num(b)
        if a is not None and b is not None and 0 < a - b <= 1000000:
            gaps[a - b] = gaps.get(a - b, 0) + 1

    def walk(v, p, depth):
        if isinstance(v, dict) and isinstance(p, dict):
            if isinstance(v.get("state"), dict) and isinstance(p.get("state"), dict):
                for pid, st in v["state"].items():
                    pst = p["state"].get(pid)
                    if isinstance(st, dict) and isinstance(pst, dict) and "step" in st and "step" in pst:
                        add(st["step"], pst["step"])
                if isinstance(v.get("param_groups"), (list, tuple)) and isinstance(p.get("param_groups"), (list, tuple)):
                    for g, pg in zip(v["param_groups"], p["param_groups"]):        # DeepSpeed: the step count of a group
                        if isinstance(g, dict) and isinstance(pg, dict) and "step" in g and "step" in pg:
                            add(g["step"], pg["step"])
            for key, val in v.items():
                if isinstance(val, (dict, list, tuple)) and depth < 4:
                    walk(val, p.get(key), depth + 1)
        elif isinstance(v, (list, tuple)) and isinstance(p, (list, tuple)):
            for i, x in enumerate(v[:8]):
                if i < len(p) and depth < 4:
                    walk(x, p[i], depth + 1)

    walk(obj, prev, 0)
    if not gaps and isinstance(obj, dict) and isinstance(prev, dict):
        for name in ("step", "global_step", "steps", "iteration", "iter", "num_updates", "update"):
            if name in obj and name in prev and not isinstance(obj[name], (dict, list, tuple)):
                add(obj[name], prev[name])
    return max(gaps, key=lambda g: (gaps[g], -g)) if gaps else None


_RULE_MIN = 65536                        # tensors smaller than this are not searched for a rule


def _find_rule(a, ref, gap):
    """Candidate predictions read off the data. Looks at a sample of the values that changed: when at least 5% of the
    sample was multiplied by (nearly) one number below 1, returns that number as a one-multiplication prediction and,
    for the step gap when it is known (else one step), the float32 multiplier and the fused-form weight that reproduce
    most sampled values bit for bit. Empty list when no such number stands out."""
    n = a.size
    if n < _RULE_MIN:
        return []
    step = max(1, n // 8192)
    av = np.ascontiguousarray(a.reshape(-1)[::step])
    rv = np.ascontiguousarray(ref.reshape(-1)[::step])
    au, ru = av.view(np.uint32), rv.view(np.uint32)
    ch = (au != ru) & ((ru & 0x7FFFFFFF) != 0) & ((au & 0x7FFFFFFF) != 0)
    need = max(64, av.size // 20)
    if int(ch.sum()) < need:
        return []
    with np.errstate(all="ignore"):
        q = av[ch].astype(np.float64) / rv[ch].astype(np.float64)
    q = q[np.isfinite(q) & (q > 0.0) & (q < 1.0)]
    if q.size < need:
        return []
    q.sort()
    k = gap if gap else 1
    width = max(1e-5, 1.5e-7 * k)        # K roundings spread the ratio by about K units in the last place
    hi = np.searchsorted(q, q * (1.0 + width), side="right")
    cnt = hi - np.arange(q.size)
    i = int(cnt.argmax())
    if int(cnt[i]) < need:
        return []
    r = float(np.median(q[i:hi[i]]))
    if not 0.0 < r < 1.0:
        return []
    extra = {}
    lo = float(min(av.min(), rv.min()))                # a floor: the smallest value is positive, shared by both checkpoints and common
    if 0.0 < lo < 3.0e38 and int((av == np.float32(lo)).sum()) >= need and int((rv == np.float32(lo)).sum()) >= need:
        extra = {"floor": lo.hex()}
    cands = [dict({"kind": "pow", "c": r.hex()}, **extra)]
    sa, sr = av[ch][:2048], rv[ch][:2048]
    sb = sa.view(np.uint32)

    def exact(cand):
        return int((_predict(sr, cand).view(np.uint32) == sb).sum())

    def around(x):
        x = np.float32(x)
        out = [x]
        lo = hi_ = x
        for _ in range(2):
            lo = np.nextafter(lo, np.float32(0.0)); hi_ = np.nextafter(hi_, np.float32(2.0))
            out += [lo, hi_]
        return [float(v) for v in out if 0.0 < float(v) < 1.0]

    root = r ** (1.0 / k)
    for kind, limit, centre in (("mul32", _REPLAY_MUL, root), ("fma", _REPLAY_FMA, 1.0 - root)):
        if k > limit:
            continue
        best, hits = None, 0
        for c in around(centre):
            cand = dict({"kind": kind, "c": c.hex(), "steps": k}, **extra)
            h = exact(cand)
            if h > hits:
                best, hits = cand, h
        if best is not None and hits * 20 >= sb.size:
            cands.append(best)
    return cands


def _check_pred(pred, tid="?"):
    """Validates a prediction record read from a file; returns (kind, c, steps)."""
    try:
        kind = pred["kind"]
        c = float.fromhex(pred["c"])
        steps = int(pred.get("steps", 1))
    except (TypeError, KeyError, ValueError, AttributeError) as e:
        raise ValueError("tensor %s has an unreadable prediction record" % tid) from e
    limit = {"pow": 1, "mul32": _REPLAY_MUL, "fma": _REPLAY_FMA}.get(kind) if isinstance(kind, str) else None
    if limit is None or not 0.0 < c < 1.0 or not 1 <= steps <= limit:
        raise ValueError("tensor %s has an invalid prediction record" % tid)
    if kind != "pow" and float(np.float32(c)) != c:    # the replayed constant is a float32 value
        raise ValueError("tensor %s has an invalid prediction record" % tid)
    if "floor" in pred:
        try:
            floor = float.fromhex(pred["floor"])
        except (TypeError, ValueError, AttributeError) as e:
            raise ValueError("tensor %s has an unreadable prediction record" % tid) from e
        if not 0.0 < floor < 3.0e38 or float(np.float32(floor)) != floor:
            raise ValueError("tensor %s has an invalid prediction record" % tid)
    return kind, c, steps


try:
    _lib.fdl4_predict.restype = ctypes.c_int
    _lib.fdl4_predict.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    _HAVE_PREDICT = True
except AttributeError:                                 # a library built before 0.2.12
    _HAVE_PREDICT = False
_PRED_KIND = {"pow": 0, "mul32": 1, "fma": 2}
_pred_pool = None


def _predict(ref, pred, threads=None):
    """The reference a prediction record stands for, computed by the C library on several threads. Same bits as
    _predict_np, the plain NumPy form kept as the definition and as the fallback."""
    global _pred_pool
    kind, c, steps = _check_pred(pred)
    r = np.ascontiguousarray(ref)
    if not _HAVE_PREDICT or r.dtype != np.float32:
        return _predict_np(ref, pred)
    flat = r.reshape(-1)
    n = flat.size
    out = np.empty(n, np.float32)
    floor = float.fromhex(pred["floor"]) if "floor" in pred else None
    src, dst, code = flat.ctypes.data, out.ctypes.data, _PRED_KIND[kind]

    def run(part):
        lo, hi = part
        if _lib.fdl4_predict(code, src + 4 * lo, dst + 4 * lo, hi - lo, c, steps, int(floor is not None), floor or 0.0):
            raise ValueError("prediction record rejected by the library")

    t = max(1, min(threads or THREADS, n >> 17))        # 512 KB of values per thread at least
    if t == 1:
        run((0, n))
    else:
        if _pred_pool is None:
            _pred_pool = ThreadPoolExecutor(max_workers=THREADS)
        cut = [n * i // t // 4096 * 4096 for i in range(t)] + [n]
        list(_pred_pool.map(run, zip(cut[:-1], cut[1:])))
    return out.reshape(ref.shape)


def _predict_np(ref, pred):
    """The reference a prediction record stands for. Only IEEE multiplications, subtractions and float64 -> float32
    roundings on values taken from the record, so every machine gets the same bits."""
    kind, c, steps = _check_pred(pred)
    r = np.ascontiguousarray(ref).reshape(-1)
    out = np.empty(r.size, np.float32)
    chunk = 1 << 16                                    # a chunk stays in the cache while its steps are replayed
    c32 = np.float32(c)
    for i in range(0, r.size, chunk):
        x = r[i:i + chunk]
        if kind == "pow":
            out[i:i + chunk] = (x.astype(np.float64) * c).astype(np.float32)
        elif kind == "mul32":
            o = out[i:i + chunk]
            np.multiply(x, c32, out=o)
            for _ in range(steps - 1):
                np.multiply(o, c32, out=o)
        else:
            y = x.astype(np.float64)
            for _ in range(steps):
                y -= c * y
                y = y.astype(np.float32).astype(np.float64)
            out[i:i + chunk] = y
    if kind == "fma":                                   # one NaN for all machines (x86 and ARM differ in the bits of inf - inf)
        bad = np.isnan(out)
        if bad.any():
            out.view(np.uint32)[bad] = 0x7FC00000
    if "floor" in pred:                                # the rule is max(decayed value, floor)
        np.maximum(out, np.float32(float.fromhex(pred["floor"])), out=out)
    return out.reshape(ref.shape)


def _choose_pred(a, ref, cands):
    """The candidate whose prediction is cheapest on a sample of `a`, or None when the plain reference is as good.
    A one-pass prediction is preferred unless replaying the steps is clearly better."""
    step = max(1, a.size // 32768)
    av = np.ascontiguousarray(a.reshape(-1)[::step])
    rv = np.ascontiguousarray(ref.reshape(-1)[::step])

    def ints(x):
        u = x.view(np.uint32).astype(np.int64)
        return np.where(u >> 31, -(u & 0x7FFFFFFF) - 1, u)

    ai = ints(av)

    def cost(x):
        return float(np.log2(np.abs(ai - ints(x)) + 1.0).sum())

    best, best_cost = None, 0.98 * cost(rv)
    for cand in cands:                                  # "pow" comes first
        c = cost(_predict(rv, cand))
        if c < (best_cost if best is None else 0.95 * best_cost):
            best, best_cost = cand, c
    return best


def torch_save(path, obj, prev=None, threads=None, level=0, fsync=False, allow_pickle=False, predict=True):
    """Save any checkpoint-like Python object. Returns (file bytes, raw tensor bytes).

    Metadata is JSON by default, so loading a file cannot execute code. Set
    allow_pickle=True only for checkpoints you trust.

    With prev=, a float32 tensor is coded against a prediction made from its earlier values whenever a sample says
    that is cheaper than the earlier values themselves. Predictions come from two places: the optimizer's own rule
    where the state is recognised (Adam/AdamW `exp_avg`, `exp_avg_sq`, RMSprop `square_avg`), and a rule read off the
    data for any tensor (weights under weight decay, momentum buffers, other optimizers and libraries): "most values
    that changed were multiplied by this number". The prediction used is recorded with the tensor, so loading needs
    nothing but the same earlier checkpoint. predict=False codes against the earlier values only.
    """
    threads = threads or THREADS
    tensors, others, schema = _flatten(obj)
    prev_tensors = _flatten(prev)[0] if prev is not None else {}
    decay = _decay_plan(obj, prev) if prev is not None and predict else {}
    gap = _step_gap(obj, prev) if prev is not None and predict else None
    if allow_pickle:
        codec = "pickle"
        try:
            other_blob = pickle.dumps(others, protocol=_PICKLE)
        except Exception as e:
            raise TypeError("torch_checkpoint: non-tensor values must be picklable: %s" % e) from e
    else:
        codec = "json"
        try:
            other_blob = json.dumps(others, separators=(",", ":"), allow_nan=False).encode()
        except (TypeError, ValueError) as e:
            raise TypeError("torch_checkpoint: use allow_pickle=True for non-JSON metadata: %s" % e) from e

    meta = {"version": VERSION, "schema": schema, "tensors": [],
            "metadata_codec": codec, "other_count": len(others),
            "others_off": None, "others_len": len(other_blob)}
    raw_total = 0
    with open(path, "wb") as f:
        f.write(MAGIC)
        meta["others_off"] = f.tell()
        f.write(other_blob)
        pending = collections.deque()                   # entries in tensor order: (key, footer entry, raw bytes or None)

        dup = {}                                        # memory already written in this file -> the name it was written under
        def jobs():
            # Lazily, one tensor at a time: a tensor on a GPU is brought to the CPU only when its turn comes, and a
            # predicted reference lives only while it is being used. Nothing of the checkpoint's size is held here.
            for k, val in tensors.items():
                m, raw, job = _plan_tensor(val, prev_tensors.get(k), dup, k)
                pending.append((k, m, raw))
                if job is None:
                    continue
                cands = list(decay.get(k) or ())
                if predict and job[2] is not None and m["dtype"] == "float32":
                    cands += [c for c in _find_rule(job[0], job[2], gap) if c not in cands]
                if cands and job[2] is not None and m["dtype"] == "float32":
                    pred = _choose_pred(job[0], job[2], cands)
                    if pred is not None:
                        m["pred"] = pred
                        job = (job[0], job[1], _predict(job[2], pred))
                yield job
        def put(blob):                                  # writes the entries that are stored as they are, then one coded payload
            nonlocal raw_total
            while pending:
                k, m, raw = pending.popleft()
                m["id"] = k
                m["off"] = f.tell()
                meta["tensors"].append(m)
                raw_total += m["raw"]
                if raw is not None:
                    f.write(raw)
                    continue
                if blob is None:
                    raise RuntimeError("mlcodec: a coded tensor has no payload")
                m["len"] = len(blob)
                f.write(blob)
                return
            if blob is not None:
                raise RuntimeError("mlcodec: a payload has no tensor")

        try:
            for blob in _encode_stream(jobs(), threads, level):
                put(blob)
            put(None)                                   # entries stored as they are after the last coded tensor
        finally:
            trim()
        foot = json.dumps(meta, separators=(",", ":")).encode()
        f.write(foot)
        f.write(struct.pack("<Q", len(foot)))
        f.flush()
        if fsync:
            os.fsync(f.fileno())
        size = f.tell()
    return size, raw_total


def _read_meta(path):
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError("%s is not an mlcodec torch checkpoint" % path)
        f.seek(0, 2); size = f.tell()
        if size < 16: raise ValueError("%s is too short to be an mlcodec torch checkpoint" % path)
        f.seek(-8, 2)
        n = struct.unpack("<Q", _read_exact(f, 8, "footer length of %s" % path))[0]
        if n > size - 16 or n < 1: raise ValueError("%s has an invalid footer length %d (file size %d)" % (path, n, size))
        footer_start = size - 8 - n
        f.seek(footer_start)
        meta = json.loads(_read_exact(f, n, "footer of %s" % path))
    if meta.get("version") != VERSION:
        raise ValueError("unsupported torch checkpoint version %r" % meta.get("version"))
    meta_end = int(meta["others_off"]) + int(meta["others_len"])
    if meta["others_off"] < 8 or meta_end > footer_start:
        raise ValueError("%s has an inconsistent metadata layout" % path)
    end = meta_end
    for m in meta["tensors"]:
        off, ln = int(m["off"]), int(m["len"])
        if off < end or off + ln > footer_start:
            raise ValueError("%s has an inconsistent tensor layout (entry %s)" % (path, m["id"]))
        end = off + ln
    return meta


def _ref_for(m, prev_tensors, threads):
    if not m.get("ref"):
        return None
    if prev_tensors is None:
        raise ValueError("this checkpoint was saved against a previous state; pass prev= to torch_load")
    if m["id"] not in prev_tensors:
        raise ValueError("prev is missing tensor %s; cannot decode this delta checkpoint" % m["id"])
    r, rdt = _as_numpy(prev_tensors[m["id"]])
    want = m.get("ref_cast", m["dtype"])
    if rdt != want or want not in _W or list(r.shape) != m["shape"]:
        raise ValueError("wrong prev tensor %s: expected %s %s" % (m["id"], want, m["shape"]))
    if m.get("ref_digest") and _digest(r) != m["ref_digest"]:      # files written by 0.2.0-0.2.6 carry this; newer ones rely on the block checksum
        raise ValueError("wrong prev tensor %s: reference digest does not match" % m["id"])
    r = _contig(r)
    if want != m["dtype"]:
        r = _contig(_cast_ref(r, want, m["dtype"]))
    pred = m.get("pred")
    if pred is not None:                                # the reference is a recorded prediction made from the earlier tensor
        _check_pred(pred, m["id"])
        if m["dtype"] != "float32":
            raise ValueError("tensor %s has an invalid prediction record" % m["id"])
        r = _predict(r, pred)
    return r


def _to_device(value, dtype, map_location):
    """Move a decoded leaf to map_location; None keeps the legacy CPU result."""
    if map_location is None:
        return value
    try:
        import torch
    except ImportError as e:
        raise ValueError("map_location=%r requires torch, which is not installed" % map_location) from e
    try:
        device = torch.device(map_location)
    except Exception as e:
        raise ValueError("invalid map_location %r: %s" % (map_location, e)) from e
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, np.ndarray):
        # ascontiguousarray() promotes a 0-d array to shape (1,); _contig keeps scalars scalar.
        arr = _contig(value)
        if dtype == "bfloat16" or isinstance(value, Bf16Array):
            t = torch.from_numpy(arr.view(np.ndarray)).view(torch.bfloat16)
        else:
            t = torch.from_numpy(arr)
        return t.to(device)
    return value


def _decode_job(m, blob, prev_tensors, threads, path):
    """Checks one coded entry and returns its decode job: (coded bytes, output array, reference or None)."""
    if len(blob) != m["len"]:
        raise ValueError("truncated payload for tensor %s: expected %d bytes, got %d" %
                         (m["id"], m["len"], len(blob)))
    _check_payload_digest(blob, m, path or "checkpoint")       # only files written by 0.2.1-0.2.6 carry one
    dt = m.get("code_dtype", m["dtype"])                       # an integer tensor is coded as 16- or 32-bit words
    shape = m.get("code_shape", m["shape"])
    dtype = np.dtype("int16") if dt == "bfloat16" else np.dtype(dt)
    out = np.empty(shape, dtype)
    ref = _ref_for(m, prev_tensors, threads)
    _check_blob(blob, dt, shape)
    return np.frombuffer(blob, np.uint8), out, ref


def _from_code(out, m):
    """The decoded words of an integer tensor, back as that tensor."""
    if "code_dtype" not in m:
        return out
    return out.reshape(-1).view(np.dtype(m["dtype"])).reshape(m["shape"])


def _decode_entry(m, blob, prev_tensors, threads, path=None, map_location=None):
    """Decode one tensor entry from its payload."""
    if m["kind"] == "raw":
        if len(blob) != m["len"]:
            raise ValueError("truncated payload for tensor %s: expected %d bytes, got %d" %
                             (m["id"], m["len"], len(blob)))
        _check_payload_digest(blob, m, path or "checkpoint")
        arr = np.frombuffer(blob, np.dtype(m["dtype"])).reshape(m["shape"]).copy()
        return _to_device(_from_numpy(arr, m["dtype"]), m["dtype"], map_location)
    buf, out, ref = _decode_job(m, blob, prev_tensors, threads, path)
    _decode_into(buf, out, ref, threads if out.size >= _SMALL else 1)
    return _to_device(_from_numpy(_from_code(out, m), m["dtype"]), m["dtype"], map_location)


def _parse_name(name):
    """'model.w.0' or ['model', 'w', 0] -> ('model', 'w', 0). Prefer the tuple form."""
    if isinstance(name, (list, tuple)):
        return tuple(name)
    if isinstance(name, str):
        out = []
        for part in name.split("."):
            out.append(int(part) if part.isdigit() else part)
        return tuple(out)
    raise TypeError("tensor path must be a string or a tuple of str/int components")


def _get_by_path(obj, path):
    cur = obj
    for c in path:
        if isinstance(cur, dict):
            cur = cur[c]
        elif isinstance(cur, (list, tuple)):
            cur = cur[c]
        else:
            raise KeyError("cannot follow %r in a %s" % (c, type(cur).__name__))
    return cur


def list_tensors(path):
    """Return metadata for every tensor without decoding anything."""
    meta = _read_meta(path)
    out = []
    for m in meta["tensors"]:
        out.append({
            "path": tuple(_uncomp(c) for c in json.loads(m["id"])),
            "dtype": m["dtype"],
            "shape": tuple(m["shape"]),
            "kind": m["kind"],
            "delta": bool(m.get("ref")),
            "raw_bytes": m.get("raw", 0),
            "coded_bytes": m.get("len", 0),
            "same_as": (tuple(_uncomp(c) for c in json.loads(m["src"])) if m.get("src") else None),
        })
    return out


def load_tensor(path, name, prev=None, threads=None, map_location=None):
    """Decode one tensor by path. Reads only that tensor's payload from disk.

    ``map_location`` is forwarded to torch; ``None`` keeps the usual
    numpy/Bf16Array CPU result, while an explicit device returns torch tensors.
    """
    meta = _read_meta(path)
    key = _key(_parse_name(name))
    entry = next((m for m in meta["tensors"] if m["id"] == key), None)
    if entry is None:
        raise KeyError("no tensor %r in %s; call list_tensors() to see paths" % (name, path))
    for _ in range(len(meta["tensors"])):               # a tensor stored as a name: read the one that holds the data
        if entry["kind"] != "same":
            break
        src = next((m for m in meta["tensors"] if m["id"] == entry.get("src")), None)
        if src is None:
            raise ValueError("tensor %r of %s refers to %r, which the file does not hold"
                             % (name, path, entry.get("src")))
        entry = src
    else:
        raise ValueError("tensor %r of %s refers to itself through other names" % (name, path))
    prev_tensors = _flatten(prev)[0] if prev is not None else None
    with open(path, "rb") as f:
        f.seek(entry["off"])
        blob = _read_exact(f, entry["len"], "payload of %r in %s" % (name, path))
    return _decode_entry(entry, blob, prev_tensors, threads or THREADS, path, map_location)


def _build(node, tensors, others):
    k = node["k"]
    if k == "t":
        return tensors[node["id"]]
    if k == "o":
        return others[node["id"]]
    if k == "d":
        return {_uncomp(c["key"]): _build(c["node"], tensors, others) for c in node["c"]}
    if k == "l":
        return [_build(c, tensors, others) for c in node["c"]]
    if k == "p":
        return tuple(_build(c, tensors, others) for c in node["c"])
    raise ValueError("unknown torch checkpoint node %r" % k)


def torch_load(path, prev=None, threads=None, allow_pickle=False, map_location=None):
    """Rebuild the exact original object. prev is only needed for delta files.

    ``map_location`` is forwarded to torch for tensor leaves. ``None`` keeps
    the old CPU behaviour (numpy arrays, or torch tensors for bfloat16); an
    explicit device such as ``'cpu'`` or ``'cuda:0'`` returns torch tensors
    moved there and requires torch. Metadata leaves are never moved.
    """
    threads = threads or THREADS
    meta = _read_meta(path)
    prev_tensors = _flatten(prev)[0] if prev is not None else None
    codec = meta.get("metadata_codec", "pickle")
    if codec == "pickle" and not allow_pickle:
        raise ValueError("this checkpoint needs allow_pickle=True; only use it for trusted files")
    with open(path, "rb") as f:
        f.seek(meta["others_off"])
        blob = _read_exact(f, meta["others_len"], "metadata of %s" % path)
        others = pickle.loads(blob) if codec == "pickle" else json.loads(blob)
        tensors = {}

        def jobs():
            for m in meta["tensors"]:
                if m["kind"] not in ("raw", "same"):
                    f.seek(m["off"])
                    payload = _read_exact(f, m["len"], "payload of %s in %s" % (m["id"], path))
                    yield _decode_job(m, payload, prev_tensors, threads, path)
        decoded = _decode_stream(jobs(), threads)
        try:
            for m in meta["tensors"]:
                if m["kind"] == "same":                 # the same memory as an earlier tensor of this file
                    src = m.get("src")
                    if src not in tensors:
                        raise ValueError("tensor %s of %s refers to %r, which is not an earlier tensor of the file"
                                         % (m["id"], path, src))
                    tensors[m["id"]] = _clone(tensors[src])
                elif m["kind"] == "raw":
                    f.seek(m["off"])
                    payload = _read_exact(f, m["len"], "payload of %s in %s" % (m["id"], path))
                    tensors[m["id"]] = _decode_entry(m, payload, prev_tensors, threads, path, map_location)
                else:
                    tensors[m["id"]] = _to_device(_from_numpy(_from_code(next(decoded), m), m["dtype"]),
                                                  m["dtype"], map_location)
        finally:
            trim()
    return _build(meta["schema"], tensors, others)


def _clone(v):
    if _is_tensor(v):
        a, dt = _as_numpy(v)
        return _from_numpy(a.copy(), dt)
    if isinstance(v, dict):
        return {k: _clone(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clone(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_clone(x) for x in v)
    try:
        return copy.deepcopy(v)
    except Exception:
        return v


def _tensor_meta(v):
    """(dtype name, shape, byte count) of a tensor leaf without copying it"""
    if isinstance(v, _CodedTensor):
        return v.dtype, tuple(v.shape), int(v.nbytes)
    if isinstance(v, Bf16Array):
        return "bfloat16", tuple(v.shape), int(v.size) * 2
    if isinstance(v, np.ndarray):
        return str(v.dtype), tuple(v.shape), int(v.nbytes)
    return str(v.dtype).replace("torch.", ""), tuple(v.shape), int(v.numel()) * int(v.element_size())


def _drop_ref_file(h):
    mm, h["mm"] = h.get("mm"), None
    if mm is not None:
        try:
            mm._mmap.close()
        except Exception:                        # views of the file are still alive somewhere: leave the mapping to them
            pass
        del mm
    path, h["path"] = h.get("path"), None
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


def _drop_ref_blobs(h):
    f, h["f"] = h.get("f"), None
    if f is not None:
        try:
            f.close()
        except Exception:
            pass
    path, h["path"] = h.get("path"), None
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


class _Arena:
    """The coded bytes of a reference, in a few large buffers instead of one object per tensor.

    Measured on 2026-12-01: with one bytes object per tensor the process kept 1.84x of the checkpoint although the
    coded bytes were only 0.83x - the small objects fragment the heap, and freeing them does not give the memory
    back. Large buffers are handed to the allocator whole and returned whole."""

    CHUNK = 16 << 20

    def __init__(self):
        self.bufs = []; self.used = 0

    def put(self, blob):
        n = len(blob)
        if not self.bufs or self.bufs[-1][1] + n > len(self.bufs[-1][0]):
            self.bufs.append([bytearray(max(self.CHUNK, n)), 0])
        buf, off = self.bufs[-1]
        buf[off:off + n] = blob
        self.bufs[-1][1] = off + n; self.used += n
        return (len(self.bufs) - 1, off, n)

    def get(self, loc):
        i, off, n = loc
        return memoryview(self.bufs[i][0])[off:off + n]

    def clear(self):
        self.bufs = []; self.used = 0


class _CodedTensor:
    """One tensor of a coded reference: its type and shape now, its values only when something asks for them."""

    __slots__ = ("_src", "_key", "dtype", "shape", "nbytes")

    def __init__(self, src, key, dtype, shape, nbytes):
        self._src = src; self._key = key; self.dtype = dtype; self.shape = shape; self.nbytes = nbytes

    def _mlcodec_decode(self):
        return self._src.get(self._key)

    def __repr__(self):
        return "<coded reference tensor %s %s>" % (self.dtype, tuple(self.shape))


class _CodedRef:
    """A checkpoint kept CODED in place of a full copy of it.

    ``store(obj)`` codes every tensor of ``obj`` once and returns an object of the same shape whose tensor leaves
    decode themselves when the next save reads them. The process then holds the coded checkpoint instead of a copy
    (float32 around 0.77x of the raw size, bfloat16 around 0.65x, float32 that holds 16-bit values around 0.3x), and
    with ``directory=`` the coded bytes go into one scratch file instead, so the process holds almost nothing and the
    disk holds the coded size rather than ``_DiskRef``'s raw copy. The file is removed by ``close()``, when the object
    is collected, or at interpreter exit.

    ``budget`` bytes of decoded tensors are kept, least recently used dropped first, so the planners and the coder of
    one save decode each tensor once; ``budget=0`` holds nothing and decodes per use."""

    def __init__(self, directory=None, threads=None, level=0, budget=1 << 28):
        self.dir = None if directory is None else os.fspath(directory)
        self.threads = threads
        self.level = level
        self.budget = max(0, int(budget))
        self.tree = None
        self.coded = 0                               # bytes the reference costs now
        self.raw = 0                                 # bytes a full copy would have cost
        self.decodes = 0; self.decodes_last = 0
        self._meta = {}; self._blob = {}; self._arena = _Arena()
        self._cache = collections.OrderedDict(); self._held = 0
        self._h = {"f": None, "path": None}
        self._fin = weakref.finalize(self, _drop_ref_blobs, self._h)

    @property
    def path(self):
        return self._h["path"]

    def close(self):
        self.tree = None
        self._meta = {}; self._blob = {}; self._arena.clear(); self._cache.clear(); self._held = 0
        self.coded = self.raw = 0
        self._fin()

    def _put(self, key, blob):
        if self.dir is None:
            self._blob[key] = self._arena.put(blob)
        else:
            f = self._h["f"]
            if f is None:
                os.makedirs(self.dir, exist_ok=True)
                fd, path = tempfile.mkstemp(prefix="mlcodec-ref-", suffix=".fdlr", dir=self.dir)
                os.close(fd)
                self._h["path"] = path
                f = self._h["f"] = open(path, "r+b")
            f.seek(0, 2)
            self._blob[key] = (f.tell(), len(blob))
            f.write(blob)
        self.coded += len(blob)

    def _bytes(self, key):
        v = self._blob[key]
        if self.dir is None:
            return self._arena.get(v)
        off, n = v
        f = self._h["f"]; f.seek(off)
        return _read_exact(f, n, "coded reference tensor")

    def get(self, key):
        """The tensor, decoded. Kept while the budget allows, so one save decodes it once."""
        a = self._cache.get(key)
        if a is not None:
            self._cache.move_to_end(key)
            return a
        dt, shape, nb, coded = self._meta[key]
        import mlcodec
        blob = self._bytes(key)
        if coded:
            a = mlcodec.decompress(blob, dt, shape, threads=self.threads)
        else:
            a = np.frombuffer(blob, _np_dtype(dt)).reshape(shape)
        self.decodes += 1
        if nb <= self.budget:
            while self._held + nb > self.budget and self._cache:
                self._held -= self._meta[self._cache.popitem(last=False)[0]][2]
            self._cache[key] = a; self._held += nb
        return a

    def store(self, obj):
        """Code every tensor of obj and return the tree of coded leaves."""
        import mlcodec
        self.tree = None                             # the previous reference goes before the new one is taken
        self._meta = {}; self._blob = {}; self._arena.clear(); self._cache.clear(); self._held = 0
        self.coded = self.raw = 0; self.decodes_last = self.decodes; self.decodes = 0
        self._fin()                                  # a new reference: the old scratch file goes
        self._h = {"f": None, "path": None}
        self._fin = weakref.finalize(self, _drop_ref_blobs, self._h)
        n = [0]

        def build(v):
            if _is_tensor(v):
                a, dt = _as_numpy(v)                 # a tensor on a GPU is brought to the CPU here, one at a time
                a = _contig(a); key = n[0]; n[0] += 1
                shape = tuple(a.shape); nb = int(a.nbytes)
                try:
                    blob = mlcodec.compress(_from_numpy(a, dt), threads=self.threads, level=self.level)
                    coded = True
                except TypeError:                    # integers, bools: the coder does not take them, keep the bytes
                    blob = a.tobytes(); coded = False
                del a
                self._meta[key] = (dt, shape, nb, coded)
                self._put(key, blob); self.raw += nb
                return _CodedTensor(self, key, dt, shape, nb)
            if isinstance(v, dict):
                return {k: build(x) for k, x in v.items()}
            if isinstance(v, list):
                return [build(x) for x in v]
            if isinstance(v, tuple):
                return tuple(build(x) for x in v)
            try:
                return copy.deepcopy(v)
            except Exception:
                return v

        try:
            tree = build(obj)
        except BaseException:
            self.close()
            raise
        self.tree = tree
        return tree


class _DiskRef:
    """A checkpoint kept as a raw scratch file on local disk and memory-mapped, in place of a copy in memory.

    ``store(obj)`` writes every tensor of ``obj`` into the file, one tensor at a time, and returns an object of the
    same shape whose tensor leaves are views of the file (bfloat16 as ``Bf16Array``). When the next object has the
    same tensors (types, shapes, order) the file is rewritten in place, so the disk holds one raw checkpoint. The
    pages belong to the file cache: the system writes them out and takes them back when memory is short. The file is
    removed by ``close()``, when the object is collected, or at interpreter exit."""

    def __init__(self, directory):
        self.dir = os.fspath(directory)
        self.layout = None
        self.tree = None
        self._h = {"mm": None, "path": None}
        self._fin = weakref.finalize(self, _drop_ref_file, self._h)

    @property
    def path(self):
        return self._h["path"]

    def close(self):
        self.tree = None
        self.layout = None
        _drop_ref_file(self._h)

    def store(self, obj):
        metas = []

        def scan(v):
            if _is_tensor(v):
                metas.append(_tensor_meta(v))
            elif isinstance(v, dict):
                for x in v.values():
                    scan(x)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    scan(x)

        scan(obj)
        offs, pos = [], 0
        for _, _, nb in metas:
            offs.append(pos)
            pos += (nb + 63) & ~63               # every tensor starts on a 64-byte boundary
        layout = (tuple(metas), pos)
        self.tree = None                         # the views of the old contents go first; a failure below leaves no reference
        if layout != self.layout or self._h["mm"] is None:
            self.close()
            os.makedirs(self.dir, exist_ok=True)
            fd, path = tempfile.mkstemp(prefix="mlcodec-ref-", suffix=".raw", dir=self.dir)
            os.close(fd)
            self._h["path"] = path
            self._h["mm"] = np.memmap(path, np.uint8, "w+", shape=(max(pos, 1),))
            self.layout = layout
        mm = self._h["mm"]
        it = iter(zip(metas, offs))

        def build(v):
            if _is_tensor(v):
                (dt, shape, nb), off = next(it)
                dst = mm[off:off + nb]
                if nb:
                    a, _ = _as_numpy(v)          # a tensor on a GPU is brought to the CPU here, one tensor at a time
                    dst[:] = a.reshape(-1).view(np.uint8)
                    del a
                leaf = dst.view(_np_dtype(dt)).reshape(shape)
                return leaf.view(Bf16Array) if dt == "bfloat16" else leaf
            if isinstance(v, dict):
                return {k: build(x) for k, x in v.items()}
            if isinstance(v, list):
                return [build(x) for x in v]
            if isinstance(v, tuple):
                return tuple(build(x) for x in v)
            try:
                return copy.deepcopy(v)
            except Exception:
                return v

        try:
            tree = build(obj)
        except BaseException:
            self.close()
            raise
        self.tree = tree
        return tree


class TorchCheckpointWriter:
    """Keeps the last checkpoint as the reference; each save is coded against it.

    Where the reference lives:

    - by default in memory: one copy of the checkpoint is held between saves. The old reference is released before
      the new copy is taken, so a save does not hold two copies at once;
    - with ``ref_dir=`` (a directory on a local disk) in a raw scratch file there, memory-mapped: nothing of the
      checkpoint's size stays in the process between saves; the disk holds one raw checkpoint. The file is removed
      by ``close()`` or when the writer is collected.
    - with ``ref_coded=True`` the reference is kept CODED and each tensor is decoded again only when the next save
      needs it: in memory that is the coded size instead of a full copy (float32 ~0.77x, bfloat16 ~0.65x, float32
      holding 16-bit values ~0.3x), and together with ``ref_dir=`` the scratch file holds the coded size instead of
      a raw copy. ``ref_cache=`` is how many bytes of decoded tensors may be held while one save runs.

    If keeping the reference fails, the next save is a full one."""

    def __init__(self, threads=None, level=0, allow_pickle=False, ref_dir=None, ref_coded=False, ref_cache=1 << 28):
        self.prev = None
        self.threads = threads
        self.level = level
        self.allow_pickle = allow_pickle
        if ref_coded:
            self._disk = _CodedRef(ref_dir, threads=threads, level=level, budget=ref_cache)
        else:
            self._disk = _DiskRef(ref_dir) if ref_dir is not None else None

    def save(self, path, obj, fsync=False):
        r = torch_save(path, obj, prev=self.prev, threads=self.threads, level=self.level,
                       fsync=fsync, allow_pickle=self.allow_pickle)
        self.prev = None                         # release the old reference first: never two copies at once
        self.prev = self._disk.store(obj) if self._disk is not None else _clone(obj)
        return r

    def reference_bytes(self):
        """(bytes the reference costs in the process, bytes it costs on disk, bytes a full copy would cost)"""
        if isinstance(self._disk, _CodedRef):
            d = self._disk
            return (d._held if d.dir else d.coded + d._held), (d.coded if d.dir else 0), d.raw
        n = sum(_tensor_meta(v)[2] for v in _flatten(self.prev)[0].values()) if self.prev is not None else 0
        if self._disk is not None:
            return 0, n, n                       # a raw copy on disk, memory-mapped
        return n, 0, n

    def close(self):
        self.prev = None
        if self._disk is not None:
            self._disk.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def info(path):
    """Small summary for the CLI; does not decode tensors or unpickle metadata."""
    meta = _read_meta(path)
    ts = meta["tensors"]
    return {
        "version": meta["version"],
        "tensors": len(ts),
        "delta_tensors": sum(1 for t in ts if t.get("ref")),
        "raw_bytes": sum(t.get("raw", 0) for t in ts),
        "coded_bytes": sum(t.get("len", 0) for t in ts),
        "other_values": meta.get("other_count", 0),
        "metadata_codec": meta.get("metadata_codec", "pickle"),
    }
