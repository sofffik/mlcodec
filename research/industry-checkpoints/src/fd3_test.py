"""fastdelta3 on the Pythia-14m pair (142000 -> 143000): sizes, thread scaling, whole-checkpoint totals."""
import sys, os, subprocess as sp, numpy as np
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
from ckio import *
tmp = "C:/tmp/industry/checkpoints/out/tmp"; os.makedirs(tmp, exist_ok=True); EXE = "C:/tmp/industry/checkpoints/src/fastdelta3.exe"
def bf16(x):
    u = x.view(np.uint32).astype(np.uint64); r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return r.astype(np.uint16).view(np.float16)
def run(tg, rf, W, threads, side=None, tag="a"):
    tg.tofile(f"{tmp}/f3_t{tag}.bin"); a = [EXE, str(W), f"{tmp}/f3_t{tag}.bin"]
    if rf is not None: rf.tofile(f"{tmp}/f3_r{tag}.bin"); a.append(f"{tmp}/f3_r{tag}.bin")
    else: a.append("-")
    if side is not None: side.astype(np.uint8).tofile(f"{tmp}/f3_s{tag}.bin"); a.append(f"{tmp}/f3_s{tag}.bin")
    else: a.append("-")
    r = sp.run(a + ["-", str(threads), "1048576", "5"], capture_output=True, text=True)
    o = (r.stdout.strip() + " " + r.stderr.strip()).strip(); kv = dict(x.split("=") for x in o.split() if "=" in x)
    return o, kv
w3, w2 = py_load(143000), py_load(142000)
print("thread scaling, 16-bit model weights (28 MB):")
for th in (1, 2, 4, 8, 12): print("  ", run(bf16(w3), bf16(w2), 16, th)[0], flush=True)
print("thread scaling, 32-bit model weights (56 MB):")
for th in (1, 4, 8, 12): print("  ", run(w3, w2, 32, th)[0], flush=True)
tot = {16: 0, 32: 0}; raw = {16: 0, 32: 0}
for kind, nm in (("w", "model weights"), ("v", "training table 2"), ("m", "training table 1")):
    a, b = py_load(143000, kind), py_load(142000, kind)
    for W, cv in ((16, bf16), (32, lambda x: x)):
        side = None
        if kind == "m":
            vv = cv(py_load(143000, "v")); e = ((vv.view(np.uint16) >> 7) & 0xFF) if W == 16 else ((vv.view(np.uint32) >> 23) & 0xFF)
            side = np.clip((e.astype(np.int64) - int(np.median(e))) // 2 + 32, 0, 63)
        o, kv = run(cv(a), cv(b), W, 8, side); tot[W] += int(kv["bytes"]); raw[W] += cv(a).nbytes
        print(f"{nm:17s} {W}-bit: {o}", flush=True)
for W in (16, 32): print(f"WHOLE checkpoint, all parts {W}-bit: {100*tot[W]/raw[W]:.2f}% of raw")
w16 = int(run(bf16(w3), bf16(w2), 16, 8)[1]["bytes"]); mixed = w16
for kind in ("v", "m"):
    a, b = py_load(143000, kind), py_load(142000, kind); side = None
    if kind == "m":
        e = (py_load(143000, "v").view(np.uint32) >> 23) & 0xFF; side = np.clip((e.astype(np.int64) - int(np.median(e))) // 2 + 32, 0, 63)
    mixed += int(run(a, b, 32, 8, side)[1]["bytes"])
print(f"WHOLE checkpoint, 16-bit weights + 32-bit training tables (the mix NVIDIA benchmarked): {100*mixed/(bf16(w3).nbytes + 2*w3.nbytes):.2f}% of raw = {(bf16(w3).nbytes + 2*w3.nbytes)/mixed:.2f}x")
