"""How long does a predicted reference take: NumPy definition against the C library, 25.6 M float32 values (102 MB)."""
import sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
from mlcodec import torch_ckpt as tc
r = np.random.default_rng(1); x = (r.standard_normal(25_600_000) * 0.02).astype(np.float32)
def best(f, n=3):
    b = 1e9
    for _ in range(n):
        t = time.perf_counter(); f(); b = min(b, time.perf_counter() - t)
    return b
print("%-28s %10s %12s %12s" % ("prediction", "NumPy, s", "C 1 thread", "C all threads"))
for cand in ({"kind": "pow", "c": (0.99).hex()},
             {"kind": "mul32", "c": float(np.float32(0.999)).hex(), "steps": 1}, {"kind": "mul32", "c": float(np.float32(0.999)).hex(), "steps": 10}, {"kind": "mul32", "c": float(np.float32(0.999)).hex(), "steps": 100},
             {"kind": "fma", "c": float(np.float32(0.1)).hex(), "steps": 1}, {"kind": "fma", "c": float(np.float32(0.1)).hex(), "steps": 10}):
    a = best(lambda: tc._predict_np(x, cand), 2); b = best(lambda: tc._predict(x, cand, threads=1)); c = best(lambda: tc._predict(x, cand))
    same = np.array_equal(tc._predict_np(x, cand).view(np.uint32), tc._predict(x, cand).view(np.uint32))
    print("%-28s %10.3f %12.3f %12.3f   same bits: %s" % (cand["kind"] + (" x%d" % cand["steps"] if "steps" in cand else ""), a, b, c, same), flush=True)
