"""Local smoke test of the two analysis scripts on made-up safetensors files (catches script bugs before a server round)."""
import json, os, struct, subprocess, sys, tempfile
import numpy as np
d = tempfile.mkdtemp(); r = np.random.default_rng(0)
def bf16(x): return (np.ascontiguousarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)
def write(path, tensors, code):
    h = {}; off = 0; blobs = []
    for k, a in tensors.items():
        b = a.tobytes(); h[k] = {"dtype": code, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; off += len(b); blobs.append(b)
    hb = json.dumps(h).encode(); hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for b in blobs: f.write(b)
base = {"l%d.w" % i: (r.standard_normal((300 + 20 * i, 520)) * 0.03 * (1 + r.random((300 + 20 * i, 1)))).astype(np.float32) for i in range(12)}
ft = {k: (v + 0.002 * r.standard_normal(v.shape) + 0.01 * (r.standard_normal((v.shape[0], 3)) @ r.standard_normal((3, v.shape[1])))).astype(np.float32) for k, v in base.items()}
for name, t in (("s_base.st", base), ("s_ft.st", ft), ("q_base.st", base), ("q_ft.st", ft)): write(os.path.join(d, name), {k: bf16(v) for k, v in t.items()}, "BF16")
write(os.path.join(d, "olmo_part.st"), {k: v for k, v in list(base.items())[:4]}, "F32")
env = dict(os.environ, PYTHONPATH="C:/tmp/mlcodec-pkg")
for s in ("test_lowrank.py", "test_expctx.py"):
    p = subprocess.run([sys.executable, "C:/tmp/ckpt-pub/payload/" + s], cwd=d, env=env, capture_output=True, text=True)
    print("==", s, "exit", p.returncode); print((p.stdout + p.stderr)[-1700:])
