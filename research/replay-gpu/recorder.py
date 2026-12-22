"""Prototype: record every fused AdamW step from the GPU. Only the compressed gradient crosses the bus.

GpuRecorder.step() replaces optimizer.step(). Before the update one kernel computes the checksum of the present state and of
the state the C recipe predicts. The next call compares its present state with the previous prediction. If they ever differ,
the present state is still on the GPU and is saved whole, so every recorded step stays exact. Not a product: no index, no
branches, FP32 fused AdamW with initialised moments only.
"""
import ctypes as C, json, os, queue, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from cuda_rt import Kernels, HERE
ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from mlcodec import replay as R
from mlcodec.replay._native import scalars, replay as cpu_replay

KINDS = ["adamw_fused", "adamw_fused32"]; LE, LT, CHUNK = 11, 8, 1024

def tables(T, hist=None, L=None):
    """Histograms or stored code lengths -> lengths, encoder table (code | length << 16), decoder lookups."""
    build = hist is not None; dec = np.empty((T, (1 << LE) + (1 << LT)), np.uint32); enc = np.empty((T, 280), np.uint32) if build else None
    if build: hist = np.ascontiguousarray(hist, np.uint32); L = np.empty((T, 280), np.uint8)
    else: L = np.ascontiguousarray(L, np.uint8)
    if lib().rg_tables(hist.ctypes.data if build else None, T, L.ctypes.data, enc.ctypes.data if build else None, dec.ctypes.data, int(build)): raise ValueError("invalid code lengths")
    return L, enc, dec

class GpuRecorder:
    def __init__(self, opt, names, path, step=0, pending=2):
        self.opt, self.names, self.path, self.k = opt, list(names), Path(path), Kernels()
        self.path.mkdir(parents=True, exist_ok=True); self.at = step; self.kind = None; self.expect = None; self.bases = 0
        T = len(self.names); self.n = [p.numel() for _, p in self.names]; self.group = {id(p): g for g in opt.param_groups for p in g["params"]}
        self.h = torch.zeros(T, 6, dtype=torch.int64, device="cuda"); self.hist = torch.zeros(T, 280, dtype=torch.int32, device="cuda")
        self.first = np.cumsum([0] + [(n + CHUNK - 1) // CHUNK for n in self.n]); self.words = torch.zeros(int(self.first[-1]), dtype=torch.int32, device="cuda")
        self.q = queue.Queue(maxsize=pending); self.pool = queue.Queue(); self.err = None; self.bytes = {}
        for _ in range(pending + 1): self.pool.put(None)
        self.base(step); self.th = threading.Thread(target=self._write, daemon=True); self.th.start()

    def parts(self, p): s = self.opt.state[p]; return p, s["exp_avg"], s["exp_avg_sq"]

    def base(self, step):
        self._file("base-%08d.pt" % step, lambda f: torch.save({n: [t.detach().cpu() for t in self.parts(p)] for n, p in self.names}, f)); self.bases += 1

    def _file(self, name, write):
        tmp = self.path / (name + ".tmp")
        with open(tmp, "wb") as f: write(f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.path / name)

    def _check(self, kinds, coef):
        """Run the prediction. Return the checksums [tensor][6] and the histograms."""
        out = []
        for kind in kinds:
            self.h.zero_(); self.hist.zero_(); self.sc = []
            for i, (name, p) in enumerate(self.names):
                g = self.group[id(p)]; w, m, v = self.parts(p)
                sc = scalars(kind, dict(lr=g["lr"], betas=g["betas"], eps=g["eps"], weight_decay=g["weight_decay"]), self.at + 1 + self.lag)
                self.sc.append([float(x) for x in sc]); every = max(1, self.n[i] >> 18)
                self.k("check", min(self.n[i], 1 << 18), w, m, v, p.grad, ("q", self.n[i]), ("f", coef), ("i", coef != 1), ("i", KINDS.index(kind)),
                       *[("d", x) for x in self.sc[-1]], self.h[i], self.hist[i], ("i", every))
            both = torch.cat([self.h.view(torch.int32), self.hist], 1).cpu().numpy()
            out.append((np.ascontiguousarray(both[:, :12]).view(np.uint64).copy(), both[:, 12:]))
        return out

    def step(self, max_norm=None):
        if self.err: raise self.err
        if self.kind is None: self.lag = int(self.opt.state[self.names[0][1]]["step"]) - self.at
        coef = 1.0
        if max_norm is not None:            # same arithmetic as clip_grad_norm_, but the file keeps the unscaled gradient
            norm = torch.nn.utils.get_total_norm([p.grad for _, p in self.names]) if hasattr(torch.nn.utils, "get_total_norm") else torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for _, p in self.names]))
            coef = float(torch.clamp(max_norm / (norm + 1e-6), max=1.0))
        found = self._check([self.kind] if self.kind else KINDS, coef)
        H, hist = found[0]
        if self.expect is not None and not np.array_equal(H[:, :3], self.expect): self.base(self.at)   # lazily verified
        # tables
        L, enc, _ = tables(len(self.names), hist)
        enc = torch.from_numpy(enc.view(np.int32)).cuda(non_blocking=True)
        for i, (_, p) in enumerate(self.names):
            c0 = int(self.first[i]); self.k("measure", int(self.first[i + 1]) - c0, p.grad, ("q", self.n[i]), enc[i], enc[i, 256:], self.words[c0:])
        ends = torch.cumsum(self.words, 0, dtype=torch.int64); total = int(ends[-1])
        out = torch.empty(total, dtype=torch.int32, device="cuda")
        for i, (_, p) in enumerate(self.names):
            c0 = int(self.first[i]); self.k("encode", int(self.first[i + 1]) - c0, p.grad, ("q", self.n[i]), enc[i], enc[i, 256:], self.words[c0:], ends[c0:], ("q", 0), out)
        pin = self.pool.get(); need = total + len(self.words)
        if pin is None or len(pin) < need: pin = torch.empty(int(need * 1.1), dtype=torch.int32, pin_memory=True)
        pin[:len(self.words)].copy_(self.words, non_blocking=True); pin[len(self.words):need].copy_(out, non_blocking=True)
        ev = torch.cuda.Event(); ev.record()
        if coef != 1.0: torch._foreach_mul_([p.grad for _, p in self.names], coef)
        self.opt.step()
        if self.kind is None:
            h = self.actual(); hits = [int((x[0][:, 3:] == h).sum()) for x in found]; best = int(np.argmax(hits)); self.kind = KINDS[best]
            H = found[best][0]
            sc = [[float(x) for x in scalars(self.kind, dict(lr=g["lr"], betas=g["betas"], eps=g["eps"], weight_decay=g["weight_decay"]), self.at + 1 + self.lag)]
                  for g in (self.group[id(p)] for _, p in self.names)]
        else: sc = self.sc
        self.expect = H[:, 3:].copy(); self.at += 1
        same = all(x == sc[0] for x in sc)
        head = dict(step=self.at, kind=self.kind, coef=float(coef).hex(), names=[n for n, _ in self.names], n=self.n, scalars=[[x.hex() for x in s] for s in (sc[:1] if same else sc)],
                    hash=[[int(x) for x in r] for r in self.expect], chunks=len(self.words), words=total)
        self.q.put((self.at, head, L, pin, need, ev))
        return self.at

    def actual(self):
        h = torch.zeros(len(self.names), 3, dtype=torch.int64, device="cuda")
        for i, (_, p) in enumerate(self.names): self.k("hash", min(self.n[i], 1 << 18), *self.parts(p), ("q", self.n[i]), h[i])
        return h.cpu().numpy().view(np.uint64)

    def _write(self):
        while True:
            job = self.q.get()
            if job is None: return
            try:
                step, head, L, pin, need, ev = job; ev.synchronize(); hb = json.dumps(head).encode(); c = head["chunks"]; a = pin.numpy()
                def write(f):
                    f.write(b"RGPUSTP0" + len(hb).to_bytes(8, "little")); f.write(hb); f.write(np.packbits(np.unpackbits(L[..., None], axis=-1)[..., 4:]).tobytes())
                    f.write(a[:c].astype(np.uint16).tobytes()); f.write(memoryview(a[c:need]).cast("B"))
                self._file("step-%08d.rg" % step, write); self.bytes[step] = os.path.getsize(self.path / ("step-%08d.rg" % step))
            except Exception as e: self.err = e
            finally: self.pool.put(pin); self.q.task_done()

    def flush(self):
        self.q.join()
        if self.err: raise self.err

    def close(self):
        """Verify the last update as well, then stop the writer."""
        self.flush()
        if self.expect is not None and not np.array_equal(self.actual(), self.expect): self.base(self.at)
        self.q.put(None); self.th.join()

# ------------------------------------------------------------------ reading
def read(path):
    b = np.fromfile(path, np.uint8)
    if bytes(b[:8]) != b"RGPUSTP0": raise ValueError("not a step file")
    k = 16 + int.from_bytes(bytes(b[8:16]), "little"); h = json.loads(bytes(b[16:k])); T = len(h["n"])
    q = T * 140; L = np.unpackbits(b[k:k + q]).reshape(T, 280, 4) @ np.array([8, 4, 2, 1], np.uint8); k += q
    w = np.frombuffer(b[k:k + 2 * h["chunks"]].tobytes(), np.uint16).astype(np.int32); k += 2 * h["chunks"]
    pay = np.frombuffer(b[k:].tobytes(), np.uint32)
    if len(pay) != h["words"] or int(w.sum()) != h["words"]: raise ValueError("truncated step file")
    h["sc"] = [[float.fromhex(x) for x in s] for s in h["scalars"]]; h["sc"] *= T if len(h["sc"]) == 1 else 1
    h["c"] = float.fromhex(h["coef"]); h["first"] = np.cumsum([0] + [(n + CHUNK - 1) // CHUNK for n in h["n"]])
    return h, tables(T, L=L)[2], w, pay

class GpuReader:
    """state: {name: [w, m, v]} on the GPU, advanced in place."""
    def __init__(self): self.k = Kernels()
    def advance(self, state, path):
        h, dec, w, pay = read(path); cu = lambda a, t: torch.from_numpy(a.astype(t)).cuda()
        dec, w, pay = cu(dec, np.int32), cu(w, np.int32), torch.from_numpy(pay.view(np.int32).copy()).cuda()
        ends = torch.cumsum(w, 0, dtype=torch.int64); hh = torch.zeros(len(h["n"]), 3, dtype=torch.int64, device="cuda")
        for i, name in enumerate(h["names"]):
            c0, c1, n = int(h["first"][i]), int(h["first"][i + 1]), h["n"][i]; t = state[name]
            self.k("apply", c1 - c0, *t, ("q", n), dec[i], dec[i, 1 << LE:], w[c0:], ends[c0:], ("q", 0), pay, ("f", h["c"]), ("i", h["c"] != 1), ("i", KINDS.index(h["kind"])),
                   *[("d", x) for x in h["sc"][i]])
            self.k("hash", min(n, 1 << 18), *t, ("q", n), hh[i])
        if not np.array_equal(hh.cpu().numpy().view(np.uint64), np.array(h["hash"], np.uint64)): raise ValueError("checksum mismatch at step %d" % h["step"])
        return h["step"]

_lib = None
def lib():
    global _lib
    if _lib is None:
        out = Path(os.environ.get("RG_LIB_DIR", HERE)) / ("rgcpu.dll" if os.name == "nt" else "rgcpu.so")
        if not out.exists() or out.stat().st_mtime < (HERE / "cpu.c").stat().st_mtime:
            cc = [sys.executable, "-m", "ziglang", "cc"] if os.name == "nt" else ["cc"]
            subprocess.check_call(cc + ["-O3", "-mavx2", "-shared", "-fPIC"][:3 if os.name == "nt" else 4] + ["-o", str(out), str(HERE / "cpu.c")])
        _lib = C.CDLL(str(out)); P = C.c_void_p; q = C.c_longlong
        _lib.rg_tables.argtypes = [P, C.c_int, P, P, P, C.c_int]; _lib.rg_decode.argtypes = [P, q, P, P, q, P, P, q, q, q, P]; _lib.rg_hash.argtypes = [P, q]; _lib.rg_hash.restype = C.c_uint64
    return _lib

def cpu_advance(state, path, threads=None):
    """The same on any CPU: decode in C, then the existing C recipe. state: {name: {"w","m","v"}} NumPy, replaced."""
    h, dec, w, pay = read(path); L = lib(); dt = np.float64 if h["kind"] == "adamw_fused" else np.float32; ends = np.cumsum(w, dtype=np.int64)
    jobs = []; grads = [np.empty(n, np.uint32) for n in h["n"]]; ptr = lambda a: a.ctypes.data
    def part(i, a, b):
        c0 = int(h["first"][i])
        if L.rg_decode(ptr(pay), len(pay), ptr(w) + 4 * c0, ptr(ends) + 8 * c0, 0, ptr(dec) + 4 * i * dec.shape[1], ptr(dec) + 4 * (i * dec.shape[1] + (1 << LE)), h["n"][i], a, b, ptr(grads[i])): raise ValueError("bad stream")
    def upd(i):
        g = grads[i].view(np.float32)
        if h["c"] != 1: g = g * np.float32(h["c"])
        new = cpu_replay(h["kind"], np.array(h["sc"][i], dt), state[h["names"][i]], g)
        if [L.rg_hash(ptr(new[k]), h["n"][i]) for k in "wmv"] != h["hash"][i]: raise ValueError("checksum mismatch: %s" % h["names"][i])
        return h["names"][i], new
    with ThreadPoolExecutor(threads or os.cpu_count()) as ex:
        for i in range(len(h["n"])):
            m = int(h["first"][i + 1] - h["first"][i]); jobs += [ex.submit(part, i, a, min(m, a + 2048)) for a in range(0, m, 2048)]
        for j in jobs: j.result()
        return {**state, **dict(ex.map(upd, range(len(h["n"]))))}
