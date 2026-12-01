"""Run fastdelta2 on the Pythia-14m pair (142000 -> 143000): weights and both optimizer tables, 16-bit (bf16 cast) and 32-bit,
1 thread and all threads; optimizer table 1 also with a side context = exponent of table 2 (decoded first)."""
import sys, os, subprocess as sp, numpy as np
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
from ckio import *
tmp = "C:/tmp/industry/checkpoints/out/tmp"; os.makedirs(tmp, exist_ok=True); EXE = "C:/tmp/industry/checkpoints/src/fastdelta2.exe"
def bf16(x):
    u = x.view(np.uint32).astype(np.uint64); r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return r.astype(np.uint16).view(np.float16)
def run(tg, rf, W, threads, side=None):
    tg.tofile(f"{tmp}/f2_t.bin"); a = [EXE, str(W), f"{tmp}/f2_t.bin"]
    if rf is not None: rf.tofile(f"{tmp}/f2_r.bin"); a.append(f"{tmp}/f2_r.bin")
    else: a.append("-")
    if side is not None: side.astype(np.uint8).tofile(f"{tmp}/f2_s.bin"); a.append(f"{tmp}/f2_s.bin")
    else: a.append("-")
    r = sp.run(a + [f"{tmp}/f2_o.bin", str(threads)], capture_output=True, text=True)
    return (r.stdout.strip() + " " + r.stderr.strip()).strip()
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 8
for kind, nm in (("w", "model weights"), ("v", "training table 2"), ("m", "training table 1")):
    a, b = py_load(143000, kind), py_load(142000, kind)
    for W, cv in ((16, bf16), (32, lambda x: x)):
        print(f"{nm:17s} {W}-bit 1 thread : {run(cv(a), cv(b), W, 1)}", flush=True)
        print(f"{nm:17s} {W}-bit {NT} threads: {run(cv(a), cv(b), W, NT)}", flush=True)
v = py_load(143000, "v"); m = py_load(143000, "m")
for W, cv in ((16, bf16), (32, lambda x: x)):
    vv = cv(v); e = ((vv.view(np.uint16) >> 7) & 0xFF) if W == 16 else ((vv.view(np.uint32) >> 23) & 0xFF)
    side = np.clip((e.astype(np.int64) - int(np.median(e))) // 2 + 32, 0, 63)
    print(f"training table 1  {W}-bit, no reference, context = size from table 2: {run(cv(m), None, W, NT, side)}", flush=True)
    print(f"training table 1  {W}-bit, no reference, no context               : {run(cv(m), None, W, NT)}", flush=True)
