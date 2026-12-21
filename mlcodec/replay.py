"""Exact per-step training checkpoints: the step's gradient + a correction against a reproducible replay of the step.

    rec = mlcodec.replay.TorchStepRecorder(optimizer, model.named_parameters())   # torch AdamW / Adam / SGD
    ...
    loss.backward()
    rec.before_step()                       # copies parameters, optimizer state and gradients to the CPU
    optimizer.step()
    rec.save("step01001.mlrs")              # the new state, coded as gradient + correction against the state before

    prev = rec.state()                      # or a state restored earlier (full checkpoint, or the previous step file)
    new = mlcodec.replay.load_step("step01001.mlrs", prev)       # bit for bit the state the optimizer produced

How it works. The writer replays the optimizer step on the CPU with mlreplay (src_c/replay.c), a C implementation that
gives the same bits on every IEEE-754 CPU, and codes every state tensor against that replay. For PyTorch's CUDA kernels
(AdamW / SGD, fused or foreach; for fused AdamW the recorder picks the recipe of the installed torch on the first
save) the replay is the kernel's own arithmetic, so the correction is close to empty; for
anything else the correction simply carries the difference. Either way the reader gets the exact state back: replay +
correction, verified per block by the codec's checksums (a damaged file or the wrong previous state raises
mlcodec.DecodeError instead of returning wrong numbers).

A state is a dict: tensor name -> dict of float32 numpy arrays, {"w", "m", "v"} for AdamW / Adam, {"w", "buf"} for SGD
with momentum, {"w"} for SGD without. Every step file needs the state of the step before it, so a chain of step files
starts from a full checkpoint (mlcodec.save_state / torch_save).

Supported: torch.optim.AdamW and torch.optim.Adam with weight_decay=0 (amsgrad=False, maximize=False), torch.optim.SGD
(maximize=False), float32 parameters. Kinds: adamw_fused (torch 2.5-era fused kernel, double moments), adamw_fused32 (newer fused kernel, all float),
adamw_foreach, sgd_fused, sgd_foreach (the foreach recipe also
serves the single-tensor path; any difference goes into the correction).
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import ctypes, hashlib, json, os, struct
import numpy as np
from . import compress, decompress, DecodeError, as_bf16, _here

MAGIC = b"MLRSTEP1"
FORMAT = 1
KINDS = {"adamw_fused": (np.float64, 8, ("w", "m", "v")), "adamw_fused32": (np.float32, 8, ("w", "m", "v")),
         "adamw_foreach": (np.float32, 7, ("w", "m", "v")),
         "sgd_fused": (np.float64, 6, ("w", "buf")), "sgd_foreach": (np.float32, 6, ("w", "buf"))}
_MAX_HEADER = 64 << 20


def _load():
    names = ["mlreplay.dll"] if os.name == "nt" else ["libmlreplay.so", "libmlreplay.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), os.path.join(_here, "_lib"), _here):
        for n in names:
            p = os.path.join(d, n)
            if d and os.path.exists(p):
                lib = ctypes.CDLL(p); P = ctypes.c_void_p
                for f in (lib.mlr_adamw_fused, lib.mlr_adamw_fused32, lib.mlr_adamw_foreach):
                    f.argtypes = [ctypes.c_size_t, P, P, P, P, P, P, P, P]; f.restype = None
                for f in (lib.mlr_sgd_fused, lib.mlr_sgd_foreach):
                    f.argtypes = [ctypes.c_size_t, P, P, P, P, P, P]; f.restype = None
                return lib
    raise OSError("mlcodec.replay: the mlreplay library was not found next to the package; reinstall, or run build_lib.py")
_lib = None
def _L():
    global _lib
    if _lib is None: _lib = _load()
    return _lib


def scalars(kind, hp, step=None, first=False):
    """The per-step numbers of one parameter group, computed once by the writer and stored in the file.
    hp: lr, betas, eps, weight_decay (AdamW) or lr, momentum, dampening, weight_decay, nesterov (SGD).
    step: the optimizer's step count AFTER this update (AdamW). first: SGD has no momentum buffer yet."""
    f32 = np.float32
    if kind == "adamw_fused":
        lr, (b1, b2), eps, wd = hp["lr"], hp["betas"], hp["eps"], hp["weight_decay"]
        bc1 = f32(1 - b1 ** step); bc2s = f32(np.sqrt(1 - b2 ** step)); ss = f32(lr / np.float64(bc1))
        return np.array([lr * wd, b1, 1 - b1, b2, 1 - b2, eps, float(bc2s), float(ss)], np.float64)
    if kind == "adamw_fused32":                          # newer torch: float throughout, hyper-parameters as floats
        lf, (b1, b2), ef, wf = f32(hp["lr"]), (f32(hp["betas"][0]), f32(hp["betas"][1])), f32(hp["eps"]), f32(hp["weight_decay"])
        bc1 = f32(1) - b1 ** f32(step); bc2s = f32(np.sqrt(f32(1) - b2 ** f32(step)))
        return np.array([lf * wf, b1, f32(1) - b1, b2, f32(1) - b2, ef, bc2s, lf / bc1], np.float32)
    if kind == "adamw_foreach":
        lr, (b1, b2), eps, wd = hp["lr"], hp["betas"], hp["eps"], hp["weight_decay"]
        return np.array([1 - lr * wd, 1 - b1, b2, 1 - b2, (1 - b2 ** step) ** 0.5, -(lr / (1 - b1 ** step)), eps], np.float32)
    if kind in ("sgd_fused", "sgd_foreach"):
        v = [hp["lr"], hp.get("momentum", 0.0), 1 - hp.get("dampening", 0.0), hp.get("weight_decay", 0.0),
             1.0 if hp.get("nesterov") else 0.0, 1.0 if first else 0.0]
        return np.array(v, np.float64 if kind == "sgd_fused" else np.float32)
    raise ValueError("unknown replay kind %r" % (kind,))


def replay(kind, sc, prev, g):
    """One step of the given kind on the CPU: prev = {"w", "m", "v"} or {"w", "buf"} (float32 arrays), g = gradient."""
    dt, ns, parts = KINDS[kind]
    sc = np.ascontiguousarray(sc, dt)
    if sc.size != ns: raise ValueError("%s needs %d scalars, got %d" % (kind, ns, sc.size))
    w = np.ascontiguousarray(prev["w"], np.float32).reshape(-1); n = w.size
    g = np.ascontiguousarray(g, np.float32).reshape(-1)
    if g.size != n: raise ValueError("gradient has %d values, parameter %d" % (g.size, n))
    out = {"w": np.empty(n, np.float32)}
    if kind.startswith("adamw"):
        m = np.ascontiguousarray(prev["m"], np.float32).reshape(-1); v = np.ascontiguousarray(prev["v"], np.float32).reshape(-1)
        if m.size != n or v.size != n: raise ValueError("optimizer state does not match the parameter's size")
        out["m"] = np.empty(n, np.float32); out["v"] = np.empty(n, np.float32)
        f = {"adamw_fused": _L().mlr_adamw_fused, "adamw_fused32": _L().mlr_adamw_fused32}.get(kind, _L().mlr_adamw_foreach)
        f(n, w.ctypes.data, m.ctypes.data, v.ctypes.data, g.ctypes.data, sc.ctypes.data, out["w"].ctypes.data, out["m"].ctypes.data, out["v"].ctypes.data)
    else:
        mom, first = float(sc[1]), float(sc[5]) != 0.0
        b = None
        if mom != 0.0:
            out["buf"] = np.empty(n, np.float32)
            if not first:
                b = np.ascontiguousarray(prev["buf"], np.float32).reshape(-1)
                if b.size != n: raise ValueError("momentum buffer does not match the parameter's size")
        f = _L().mlr_sgd_fused if kind == "sgd_fused" else _L().mlr_sgd_foreach
        f(n, w.ctypes.data, b.ctypes.data if b is not None else None, g.ctypes.data, sc.ctypes.data,
          out["w"].ctypes.data, out["buf"].ctypes.data if "buf" in out else None)
    return out


def _is_bf16_valued(g):
    return bool(np.all((g.view(np.uint32) & 0xFFFF) == 0))


def encode_step(kind, groups, prev, grads, new, level=1, threads=None):
    """-> bytes of one step file.
    groups: list of {"scalars": array from scalars(), "names": [tensor names of this group]}
    prev / new: state dicts (see module doc); grads: tensor name -> float32 gradient the step used."""
    if kind not in KINDS: raise ValueError("unknown replay kind %r" % (kind,))
    parts = KINDS[kind][2]; dt = KINDS[kind][0]
    header = {"format": FORMAT, "kind": kind, "groups": [], "tensors": []}
    blobs, off = [], 0
    def add(b):
        nonlocal off
        blobs.append(b); e = [off, len(b)]; off += len(b); return e
    for gi, grp in enumerate(groups):
        sc = np.ascontiguousarray(grp["scalars"], dt)
        header["groups"].append({"scalars": [float(x).hex() for x in sc]})
        for name in grp["names"]:
            p, q = prev[name], new[name]; g = np.ascontiguousarray(grads[name], np.float32).reshape(-1)
            shape = list(np.shape(q["w"])); rp = replay(kind, sc, p, g)
            ent = {"name": name, "group": gi, "shape": shape, "n": int(g.size), "parts": {}}
            if _is_bf16_valued(g):
                ent["grad_dtype"] = "bfloat16"; ent["parts"]["g"] = add(compress(as_bf16((g.view(np.uint32) >> 16).astype(np.uint16)), level=level, threads=threads))
            else:
                ent["grad_dtype"] = "float32"; ent["parts"]["g"] = add(compress(g, level=level, threads=threads))
            for k in parts:
                if k not in rp: continue
                x = np.ascontiguousarray(q[k], np.float32).reshape(-1)
                if x.size != g.size: raise ValueError("%s/%s has %d values, expected %d" % (name, k, x.size, g.size))
                ent["parts"][k] = add(compress(x, ref=rp[k], level=level, threads=threads))
            header["tensors"].append(ent)
    hb = json.dumps(header, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(hb)) + hb + hashlib.blake2b(hb, digest_size=8).digest() + b"".join(blobs)


def save_step(path, kind, groups, prev, grads, new, level=1, threads=None, fsync=False):
    b = encode_step(kind, groups, prev, grads, new, level, threads)
    with open(path, "wb") as f:
        f.write(b); f.flush()
        if fsync: os.fsync(f.fileno())
    return len(b)


def _parse(buf):
    if len(buf) < len(MAGIC) + 12 or bytes(buf[:8]) != MAGIC: raise DecodeError("not an mlcodec replay step file")
    hl = struct.unpack("<I", bytes(buf[8:12]))[0]
    if hl > _MAX_HEADER or 12 + hl + 8 > len(buf): raise DecodeError("replay step file: header length %d out of range" % hl)
    hb = bytes(buf[12:12 + hl])
    if hashlib.blake2b(hb, digest_size=8).digest() != bytes(buf[12 + hl:20 + hl]): raise DecodeError("replay step file: header checksum mismatch")
    try: h = json.loads(hb)
    except ValueError as e: raise DecodeError("replay step file: header is not valid JSON") from e
    if not isinstance(h, dict) or h.get("format") != FORMAT or h.get("kind") not in KINDS: raise DecodeError("replay step file: unsupported format or kind")
    dt, ns, parts = KINDS[h["kind"]]; data = 20 + hl; size = len(buf)
    if not isinstance(h.get("groups"), list) or not isinstance(h.get("tensors"), list): raise DecodeError("replay step file: malformed header")
    scs = []
    for grp in h["groups"]:
        s = grp.get("scalars") if isinstance(grp, dict) else None
        if not isinstance(s, list) or len(s) != ns: raise DecodeError("replay step file: wrong number of scalars")
        try: scs.append(np.array([float.fromhex(x) for x in s], dt))
        except (TypeError, ValueError) as e: raise DecodeError("replay step file: bad scalar") from e
    for t in h["tensors"]:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not isinstance(t.get("n"), int) or t["n"] < 0: raise DecodeError("replay step file: malformed tensor entry")
        if not isinstance(t.get("group"), int) or not 0 <= t["group"] < len(scs): raise DecodeError("replay step file: bad group index")
        if t.get("grad_dtype") not in ("bfloat16", "float32") or not isinstance(t.get("parts"), dict) or "g" not in t["parts"]: raise DecodeError("replay step file: malformed tensor entry")
        if not isinstance(t.get("shape"), list) or int(np.prod(t["shape"], dtype=np.int64)) != t["n"]: raise DecodeError("replay step file: shape does not match the value count")
        for k, e in t["parts"].items():
            if k != "g" and k not in parts: raise DecodeError("replay step file: unknown part %r" % (k,))
            if not (isinstance(e, list) and len(e) == 2 and all(isinstance(x, int) and x >= 0 for x in e) and data + e[0] + e[1] <= size):
                raise DecodeError("replay step file: part outside the file")
    return h, scs, data


def load_step(src, prev, threads=None):
    """Restore the state after the step from a step file (path or bytes) and the state before it. Bit-exact."""
    if isinstance(src, (bytes, bytearray, memoryview)): buf = memoryview(src)
    else:
        with open(src, "rb") as f: buf = memoryview(f.read())
    h, scs, data = _parse(buf); kind = h["kind"]
    out = dict(prev)                                         # tensors the step did not touch (no gradient) stay as they were
    for t in h["tensors"]:
        name, n, sc = t["name"], t["n"], scs[t["group"]]
        if name not in prev: raise DecodeError("replay step file: the previous state has no tensor %r" % (name,))
        def blob(k): o, ln = t["parts"][k]; return bytes(buf[data + o:data + o + ln])
        try:
            if t["grad_dtype"] == "bfloat16":
                gb = decompress(blob("g"), "bfloat16", (n,), threads=threads)
                gb = gb.view(__import__("torch").int16).numpy() if not isinstance(gb, np.ndarray) else np.asarray(gb).view(np.int16)
                g = (gb.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                g = np.asarray(decompress(blob("g"), "float32", (n,), threads=threads))
            rp = replay(kind, sc, prev[name], g)
            st = {}
            for k in rp:
                if k not in t["parts"]: raise DecodeError("replay step file: %s has no %s part" % (name, k))
                st[k] = np.asarray(decompress(blob(k), "float32", (n,), ref=rp[k], threads=threads)).reshape(t["shape"])
        except DecodeError: raise
        except (ValueError, OSError, KeyError) as e: raise DecodeError("replay step file: %s: %s" % (name, e)) from e
        out[name] = st
    return out


def step_info(src):
    """Header of a step file: kind, groups, tensors, sizes of every part (no decoding)."""
    with open(src, "rb") as f: buf = memoryview(f.read())
    return _parse(buf)[0]


def choose_kind(candidates, meta, prev, grads, new, sample=1 << 16):
    """The candidate recipe that reproduces the most values of the real new state, tried on a sample of the largest
    tensor. Any choice gives exact files (the correction carries the rest); the right one makes the correction empty."""
    best, best_hits = candidates[0], -1
    names = [(n, m) for m in meta for n in m["names"]]
    if not names: return best
    name, m = max(names, key=lambda nm: np.size(new[nm[0]]["w"]))
    n = np.size(new[name]["w"]); idx = slice(0, min(n, sample))
    p = {k: np.asarray(x, np.float32).reshape(-1)[idx] for k, x in prev[name].items()}
    g = np.asarray(grads[name], np.float32).reshape(-1)[idx]
    for kind in candidates:
        rp = replay(kind, scalars(kind, m["hp"], m["step"], m["first"]), p, g)
        hits = sum(int(np.sum(rp[k].view(np.int32) == np.asarray(new[name][k], np.float32).reshape(-1)[idx].view(np.int32))) for k in rp)
        if hits > best_hits: best, best_hits = kind, hits
    return best


class TorchStepRecorder:
    """Records the steps of a torch optimizer as replay step files.
    names: an iterable of (name, parameter), e.g. model.named_parameters(); default p<group>.<index>."""
    def __init__(self, optimizer, names=None, level=1, threads=None):
        import torch
        self.opt, self.level, self.threads, self._before = optimizer, level, threads, None
        cls = type(optimizer).__name__
        lookup = {id(p): n for n, p in names} if names is not None else {}
        self.names = [[lookup.get(id(p), "p%d.%d" % (gi, i)) for i, p in enumerate(g["params"])] for gi, g in enumerate(optimizer.param_groups)]
        for g in optimizer.param_groups:
            if g.get("maximize") or g.get("amsgrad") or g.get("differentiable"):
                raise ValueError("TorchStepRecorder: maximize / amsgrad / differentiable are not supported")
            for p in g["params"]:
                if p.dtype != torch.float32: raise ValueError("TorchStepRecorder: float32 parameters only (got %s)" % p.dtype)
        fused = any(g.get("fused") for g in optimizer.param_groups)
        if cls == "AdamW" or (cls == "Adam" and all(g.get("weight_decay", 0) == 0 for g in optimizer.param_groups)):
            self.kind = "adamw_fused" if fused else "adamw_foreach"
            self.candidates = ["adamw_fused", "adamw_fused32"] if fused else ["adamw_foreach"]
        elif cls == "SGD":
            self.kind = "sgd_fused" if fused else "sgd_foreach"; self.candidates = [self.kind]
        else:
            raise ValueError("TorchStepRecorder: %s is not supported (AdamW, Adam without weight decay, SGD)" % cls)
    @staticmethod
    def _np(t): return t.detach().float().cpu().numpy().reshape(-1).copy()
    def state(self):
        """The optimizer's current state as a replay state dict (copied to the CPU)."""
        out = {}
        for g, names in zip(self.opt.param_groups, self.names):
            for p, name in zip(g["params"], names):
                s = self.opt.state.get(p, {}); d = {"w": self._np(p)}
                if self.kind.startswith("adamw"):
                    if "exp_avg" in s: d["m"] = self._np(s["exp_avg"]); d["v"] = self._np(s["exp_avg_sq"])
                elif s.get("momentum_buffer") is not None: d["buf"] = self._np(s["momentum_buffer"])
                out[name] = d
        return out
    def _steps(self, p):
        s = self.opt.state.get(p, {}).get("step")
        return int(s.item()) if hasattr(s, "item") else int(s or 0)
    def before_step(self):
        """Call after backward(), right before optimizer.step()."""
        prev, grads, meta = self.state(), {}, []
        for gi, (g, names) in enumerate(zip(self.opt.param_groups, self.names)):
            hp = {k: g[k] for k in ("lr", "betas", "eps", "weight_decay", "momentum", "dampening", "nesterov") if k in g}
            live = [(p, n) for p, n in zip(g["params"], names) if p.grad is not None]
            for p, n in live: grads[n] = self._np(p.grad)
            if self.kind.startswith("adamw"):
                for p, n in live:
                    if "m" not in prev[n]: raise ValueError("TorchStepRecorder: the first AdamW step has no state before it; save a full checkpoint after it")
                steps = sorted({self._steps(p) for p, _ in live})
                for s in steps:
                    meta.append({"hp": hp, "names": [n for p, n in live if self._steps(p) == s], "step": s + 1, "first": False})
            else:
                firsts = sorted({("buf" not in prev[n]) for _, n in live})
                for fi in firsts:
                    meta.append({"hp": hp, "names": [n for p, n in live if ("buf" not in prev[n]) == fi], "step": None, "first": fi and g.get("momentum", 0) != 0})
        self._before = (prev, grads, meta)
    def save(self, path, fsync=False):
        """Call right after optimizer.step(). Returns the file size in bytes."""
        if self._before is None: raise RuntimeError("TorchStepRecorder.save: call before_step() before optimizer.step()")
        prev, grads, meta = self._before; self._before = None
        new = self.state()
        if len(self.candidates) > 1:                        # which recipe does this GPU / torch version follow? (first save only)
            self.kind = choose_kind(self.candidates, meta, prev, grads, new); self.candidates = [self.kind]
        groups = [{"scalars": scalars(self.kind, m["hp"], m["step"], m["first"]), "names": m["names"]} for m in meta if m["names"]]
        return save_step(path, self.kind, groups, prev, grads, new, self.level, self.threads, fsync)


def apply_state(optimizer, state, names=None):
    """Copy a replay state dict back into a live torch optimizer (parameters and its m / v / momentum buffers)."""
    import torch
    lookup = {id(p): n for n, p in names} if names is not None else {}
    for gi, g in enumerate(optimizer.param_groups):
        for i, p in enumerate(g["params"]):
            name = lookup.get(id(p), "p%d.%d" % (gi, i)); d = state[name]
            with torch.no_grad(): p.copy_(torch.from_numpy(np.asarray(d["w"], np.float32).reshape(p.shape)))
            s = optimizer.state.setdefault(p, {})
            for k, key in (("m", "exp_avg"), ("v", "exp_avg_sq"), ("buf", "momentum_buffer")):
                if k in d:
                    t = torch.from_numpy(np.asarray(d[k], np.float32).reshape(p.shape)).to(p.device)
                    if key in s and s[key] is not None: s[key].copy_(t)
                    else: s[key] = t.clone()
