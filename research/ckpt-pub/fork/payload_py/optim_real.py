"""Real training state of a large model: EleutherAI's full DeepSpeed checkpoints of Pythia-1B, optimizer shard of rank 0
(fp32 master weights + Adam exp_avg + exp_avg_sq for 1/64 of the model, about 191 MB per step). For pairs of checkpoints
at gaps from 1 to 1000 optimizer steps, three ways to store the later one with mlcodec (compact profile):
  alone      - no reference
  delta      - against the earlier checkpoint, predict=False
  predicted  - against the earlier checkpoint with the optimizer-rule prediction (the part that may be new)
Every file is read back and compared bit for bit. usage: optim_real.py <work dir> [pairs, e.g. 1:2,2:4]"""
import os, subprocess, sys, time, collections
import numpy as np, torch
from mlcodec import torch_ckpt
WORK = sys.argv[1]
PAIRS = [tuple(int(x) for x in p.split(":")) for p in (sys.argv[2] if len(sys.argv) > 2 else
         "1:2,2:4,4:8,8:16,64:128,256:512,512:1000,1000:2000,71000:72000,142000:143000").split(",")]
RANK = int(os.environ.get("RANK_ID", "0")); REPO = os.environ.get("REPO", "EleutherAI/neox-ckpt-pythia-1b"); BR = os.environ.get("BRANCH", "step%d")
FILE = os.environ.get("FILE", "zero_pp_rank_%d_mp_rank_00_optim_states.pt") % RANK
URL = "https://huggingface.co/" + REPO + "/resolve/" + BR + "/" + FILE
def get(step):
    p = os.path.join(WORK, "opt_r%d_%d.pt" % (RANK, step))
    if not os.path.exists(p) and subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, URL % step]).returncode != 0: raise RuntimeError("download failed: step %d" % step)
    return p
HOW = {}
import pickle, types
class Stub:                                       # stands in for DeepSpeed / Megatron objects (loss scaler etc.): keeps their state as plain data
    def __init__(self, *a, **k): self._args, self._kw = a, k
    def __setstate__(self, s): self._state = s
STUBBED = set()
class StubUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.split(".")[0] in ("deepspeed", "megatron", "apex"): STUBBED.add(mod + "." + name); return type(name, (Stub,), {})
        return super().find_class(mod, name)
PM = types.SimpleNamespace(Unpickler=StubUnpickler, load=pickle.load, loads=pickle.loads, __name__="pickle")
def plain(v):                                     # stub objects -> dicts, so that the checkpoint holds only standard types
    if isinstance(v, Stub): return {"__stub__": type(v).__name__, "state": plain(getattr(v, "_state", None)), "args": plain(list(getattr(v, "_args", ())))}
    if isinstance(v, dict): return {k: plain(x) for k, x in v.items()}
    if isinstance(v, list): return [plain(x) for x in v]
    if isinstance(v, tuple): return tuple(plain(x) for x in v)
    return v
def load(p):
    try: o = torch.load(p, map_location="cpu", weights_only=True); HOW[p] = "weights_only"
    except Exception as e: o = torch.load(p, map_location="cpu", weights_only=False, pickle_module=PM); HOW[p] = "pickle with stubs for %s" % sorted(STUBBED)
    return plain(o)
def describe(v, path="", depth=0, out=None):
    out = [] if out is None else out
    if torch.is_tensor(v): out.append("   %-70s tensor %s %s" % (path, tuple(v.shape), str(v.dtype).replace("torch.", "")))
    elif isinstance(v, dict):
        for k, x in v.items(): describe(x, path + "/" + str(k), depth + 1, out)
    elif isinstance(v, (list, tuple)):
        if len(v) and all(isinstance(x, (int, float)) for x in v) and len(v) > 4: out.append("   %-70s %s of %d numbers" % (path, type(v).__name__, len(v)))
        else:
            for i, x in enumerate(v[:6]): describe(x, path + "/" + str(i), depth + 1, out)
    elif depth <= 6 and any(s in path.lower() for s in ("step", "beta", "lr", "eps", "decay", "scale", "stage", "count", "overflow", "clip")): out.append("   %-70s %r" % (path, v))
    return out
def group(tid):
    t = tid.lower()
    return "Adam v (exp_avg_sq)" if "exp_avg_sq" in t else "Adam m (exp_avg)" if "exp_avg" in t else "fp32 master weights" if "fp32" in t else "other"
def flat(o): return torch_ckpt._flatten(o)[0]
def same(x, y):
    a, _ = torch_ckpt._as_numpy(x); b, _ = torch_ckpt._as_numpy(y); a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and a.dtype.itemsize == b.dtype.itemsize and np.array_equal(a.reshape(-1).view(np.uint8), b.reshape(-1).view(np.uint8))
def step_of(o):
    try: return {k: int(torch_ckpt._as_numpy(v)[0].reshape(-1)[0]) if torch.is_tensor(v) else v for k, v in o["optimizer_state_dict"]["base_optimizer_state"]["state"][0].items() if "step" in str(k)}
    except Exception: return "?"
print("%s %s RANK %d: mlcodec %s, torch %s, %d threads" % (REPO, FILE, RANK, getattr(sys.modules["mlcodec"], "__version__", "?"), torch.__version__, torch_ckpt.THREADS), flush=True)
shown = False
for a, b in PAIRS:
    pa, pb = get(a), get(b)
    import hashlib
    ha, hb = (hashlib.sha256(open(x, "rb").read()).hexdigest()[:16] for x in (pa, pb))
    if ha == hb:
        print("pair step %d -> %d: IDENTICAL FILES (sha256 %s) - skipped" % (a, b, ha), flush=True); continue
    A, B = load(pa), load(pb)
    if not shown:
        print("structure of step %d (%s):" % (b, HOW[pb])); print("\n".join(describe(B)[:40])); shown = True
    tb = flat(B); raw = sum(torch_ckpt._as_numpy(v)[0].nbytes for v in tb.values())
    line = "pair step %d -> %d (optimizer step counter %s -> %s), %.0f MB of tensors:" % (a, b, step_of(A), step_of(B), raw / 1e6); rows = []
    for mode, prev, pred in (("alone", None, True), ("delta", A, False), ("predicted", A, True)):
        out = os.path.join(WORK, "c_%s.mlc" % mode); t0 = time.time()
        size, rawt = torch_ckpt.torch_save(out, B, prev=prev, level=1, allow_pickle=True, predict=pred); te = time.time() - t0
        meta = torch_ckpt._read_meta(out); g = collections.defaultdict(lambda: [0, 0, collections.Counter()])
        for m in meta["tensors"]:
            k = group(m["id"]); g[k][0] += m.get("len", m["raw"]); g[k][1] += m["raw"]; g[k][2][(m.get("pred") or {}).get("kind", "-")] += 1
        t0 = time.time(); back = torch_ckpt.torch_load(out, prev=prev, allow_pickle=True); td = time.time() - t0
        fb = flat(back); ok = set(fb) == set(tb) and all(same(tb[k], fb[k]) for k in tb)
        rows.append("   %-9s whole file %6.2f%% | %s | encode %4.0f MB/s, decode %4.0f MB/s, 1 process | bit-exact: %s" % (
            mode, 100 * size / raw, " | ".join("%s %.2f%% %s" % (k, 100 * c / r, dict(p)) for k, (c, r, p) in sorted(g.items()) if r > raw / 1000), raw / 1e6 / te, raw / 1e6 / td, ok))
        os.remove(out); del back, fb
    print(line); print("\n".join(rows), flush=True)
    del A, B
    for s in (a, b):
        if all(s not in p for p in PAIRS[PAIRS.index((a, b)) + 1:]): os.remove(get(s)) if os.path.exists(os.path.join(WORK, "opt_r%d_%d.pt" % (RANK, s))) else None
print("DONE")
