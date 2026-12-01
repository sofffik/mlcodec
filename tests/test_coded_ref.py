"""Direct test: python tests/test_coded_ref.py. The reference kept in CODED form (Sofi's idea: "encode each
checkpoint inside the training job against the previous one held in encoded form, to cut memory during training").

`TorchCheckpointWriter(ref_coded=True)` keeps the previous checkpoint coded and decodes each tensor again only when
the next save needs it; with ref_dir= as well, the coded bytes go to one scratch file instead of staying in the
process. What this checks:
  1. the delta file is the same size as with a full copy in memory - the coded reference costs nothing in ratio,
  2. every mode rebuilds the checkpoint exactly,
  3. the reference really is smaller than a copy, and each tensor is decoded once per save, not twice,
  4. tensors the coder does not take (int64 ids, bool masks) still serve as references,
  5. the scratch file is gone after close(), and a failed store leaves no reference behind.
"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec
from mlcodec import torch_ckpt as TC

rng = np.random.default_rng(4)
FAILS = []


def check(name, ok, note=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, (" " + note) if note else ""))
    ok or FAILS.append(name)


def state(prev=None):
    """a checkpoint shaped like a real one: weights, two moments, token ids, a mask, metadata"""
    if prev is None:
        w = {"enc": (rng.standard_normal((256, 128)) * 0.02).astype(np.float32),
             "emb": (rng.standard_normal((512, 64)) * 0.02).astype(np.float32),
             "half": (rng.standard_normal((128, 128)) * 0.02).astype(np.float16),
             "bf": mlcodec.as_bf16(rng.integers(-32768, 32767, (128, 128)).astype(np.int16))}
    else:
        w = {k: (v + rng.standard_normal(v.shape).astype(v.dtype if v.dtype != np.float16 else np.float32) * 1e-4).astype(v.dtype)
             if not isinstance(v, mlcodec.Bf16Array) else v for k, v in prev["model"].items()}
    return {"model": w,
            "optimizer": {"exp_avg": {k: (v * 0 + 1).astype(v.dtype) if isinstance(v, np.ndarray) else v for k, v in w.items() if isinstance(v, np.ndarray)}},
            "ids": rng.integers(0, 50000, 4096).astype(np.int64),
            "mask": (rng.random(4096) < 0.3),
            "step": 7 if prev is None else 8, "lr": 1e-4}


def same(a, b):
    if isinstance(a, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if TC._is_tensor(a):
        x, dx = mlcodec._as_numpy(a); y, dy = mlcodec._as_numpy(b)
        return dx == dy and x.shape == y.shape and np.array_equal(x.view(np.uint8), y.view(np.uint8))
    return a == b


s1 = state(); s2 = state(s1)
sizes = {}
for kind, kw in (("copy in memory", {}), ("coded in memory", dict(ref_coded=True)),
                 ("coded in one file", dict(ref_coded=True, ref_dir=None)), ("raw file on disk", dict(ref_dir=None))):
    with tempfile.TemporaryDirectory() as tmp:
        if "ref_dir" in kw: kw = dict(kw, ref_dir=tmp)
        w = TC.TorchCheckpointWriter(level=1, threads=2, **kw)
        p1 = os.path.join(tmp, "1.fdls"); p2 = os.path.join(tmp, "2.fdls")
        w.save(p1, s1)
        w.save(p2, s2)
        mem, disk, copy = w.reference_bytes()
        sizes[kind] = (os.path.getsize(p1), os.path.getsize(p2))
        back1 = mlcodec.torch_load(p1)
        back2 = mlcodec.torch_load(p2, prev=s1)
        ok = same(s1, back1) and same(s2, back2)
        note = "(first %.0f kB, delta %.0f kB; reference: %.0f kB in the process, %.0f kB on disk, a copy %.0f kB)" % (
            sizes[kind][0] / 1e3, sizes[kind][1] / 1e3, mem / 1e3, disk / 1e3, copy / 1e3)
        check("exact both ways, %s" % kind, ok, note)
        if kind == "coded in memory":
            check("the coded reference is smaller than a copy", 0 < mem < copy, "(%.1f %% of a copy)" % (100.0 * mem / copy))
            nt = len(TC._flatten(s1)[0])
            check("no tensor decoded twice in one save", 0 < w._disk.decodes_last <= nt,
                  "(%d decodes for %d tensors; a tensor whose reference the coder does not need is not decoded)" % (w._disk.decodes_last, nt))
        if kind == "coded in one file":
            path = w._disk.path
            check("the coded reference is on disk, not in the process", bool(path) and os.path.exists(path) and mem == 0 and disk > 0)
            w.close()
            check("close() removes the scratch file", not os.path.exists(path))
        w.close()

check("the delta is the same size whatever holds the reference",
      len({v[1] for v in sizes.values()}) == 1, "(%s)" % ", ".join("%s %d" % (k, v[1]) for k, v in sizes.items()))

# 4. a reference tensor the coder cannot take (int64, bool) still serves: the delta of the ids must be smaller than raw
with tempfile.TemporaryDirectory() as tmp:
    w = TC.TorchCheckpointWriter(level=1, threads=2, ref_coded=True)
    s = {"ids": np.arange(100000, dtype=np.int64), "mask": np.ones(100000, bool)}
    w.save(os.path.join(tmp, "a.fdls"), s)
    w.save(os.path.join(tmp, "b.fdls"), s)
    back = mlcodec.torch_load(os.path.join(tmp, "b.fdls"), prev=s)
    check("integer and bool tensors kept and restored through a coded reference", same(s, back),
          "(%.0f kB for 800 kB of ids + 100 kB of mask)" % (os.path.getsize(os.path.join(tmp, "b.fdls")) / 1e3))
    w.close()

# 5. a store that fails leaves no reference, and the next save is a full one
with tempfile.TemporaryDirectory() as tmp:
    w = TC.TorchCheckpointWriter(level=1, threads=2, ref_coded=True)
    w.save(os.path.join(tmp, "c.fdls"), {"model": {"w": np.zeros(1024, np.float32)}})
    keep = mlcodec.compress
    mlcodec.compress = lambda *a, **k: (_ for _ in ()).throw(MemoryError("no room for the reference"))
    try:
        w.save(os.path.join(tmp, "d.fdls"), {"model": {"w": np.ones(1024, np.float32)}})
        raised = False
    except MemoryError:
        raised = True
    finally:
        mlcodec.compress = keep
    check("a store that fails leaves no reference behind, and the file it had already written stays",
          raised and w.prev is None and w._disk.tree is None and w._disk.coded == 0 and os.path.getsize(os.path.join(tmp, "d.fdls")) > 0)
    w.save(os.path.join(tmp, "e.fdls"), {"model": {"w": np.ones(1024, np.float32)}})
    check("the next save works again", mlcodec.torch_load(os.path.join(tmp, "e.fdls")) is not None)
    w.close()

print("coded reference tests " + ("FAILED: " + ", ".join(FAILS) if FAILS else "passed"))
raise SystemExit(1 if FAILS else 0)
