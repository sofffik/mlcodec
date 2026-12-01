"""Our replay log on one rank's shard, measured on the laptop CPU (i5-12450HX, 8 cores / 12 threads).
Data: Pythia-160m AdamW states captured on an A100 (torch 2.14.1 fused AdamW), every 16th value = 10.1 M params, steps 21-23.
Measures: exactness of the C replay vs the GPU, bytes/param of the step file, encode / decode time, replay throughput
with 1..N threads. Output: one line per measurement + a JSON line at the end."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, r"C:\tmp\mlcodec-pkg")
import mlcodec.replay as R

HP = dict(lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
KIND = "adamw_fused32"
res = {"cpu": "i5-12450HX (8 cores, 12 threads)", "steps": []}
def best(f, rep=3):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); out = f(); t.append(time.perf_counter() - t0)
    return min(t), out
SK = int(os.environ.get("SK", "4"));   # every SK-th value of the 1/16 sample: all tensors, 1/64 of the model
STEPS_ = [int(x) for x in os.environ.get("STEPS_", "22").split(",")]
for st in STEPS_:
    z = np.load(r"C:\tmp\ckpt-pub\fork\replay\gpu_a100\sample_step%d.npz" % st)
    prev = {k: np.ascontiguousarray(z[k + "0"][::SK]) for k in ("w", "m", "v")}; new = {k: np.ascontiguousarray(z[k + "1"][::SK]) for k in ("w", "m", "v")}; g = np.ascontiguousarray(z["g"][::SK]); n = g.size; del z
    sc = R.scalars(KIND, HP, step=st)
    rp = R.replay(KIND, sc, prev, g)
    exact = {k: 100.0 * float(np.mean(rp[k].view(np.int32) == new[k].view(np.int32))) for k in ("w", "m", "v")}
    bf16 = 100.0 * float(np.mean((g.view(np.uint32) & 0xFFFF) == 0))
    groups = [{"scalars": sc, "names": ["t"]}]
    row = {"step": st, "n": n, "exact_pct": exact, "grad_bf16_pct": bf16}
    for th in (1, 8):
        te, blob = best(lambda: R.encode_step(KIND, groups, {"t": prev}, {"t": g}, {"t": new}, threads=th), 2)
        td, back = best(lambda: R.load_step(blob, {"t": prev}, threads=th), 2)
        ok = all(np.array_equal(back["t"][k].reshape(-1).view(np.int32), new[k].view(np.int32)) for k in ("w", "m", "v"))
        row["threads%d" % th] = {"bytes_per_param": len(blob) / n, "encode_s": te, "decode_s": td, "bit_exact": ok}
    # gradient part alone if it were exactly bf16 (the usual case under bf16 autocast with bf16 gradient all-reduce)
    gb = (g.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    te2, blob2 = best(lambda: R.encode_step(KIND, groups, {"t": prev}, {"t": gb}, {"t": R.replay(KIND, sc, prev, gb)}, threads=8), 2)
    row["bf16_grad_bytes_per_param"] = len(blob2) / n
    # replay throughput: one C call per chunk, chunks run on N threads (ctypes releases the GIL)
    tp = {}
    for nt in (1, 2, 4, 8, 12):
        idx = np.array_split(np.arange(n), nt)
        chunks = [({"w": prev["w"][i[0]:i[-1] + 1], "m": prev["m"][i[0]:i[-1] + 1], "v": prev["v"][i[0]:i[-1] + 1]}, g[i[0]:i[-1] + 1]) for i in idx]
        with ThreadPoolExecutor(nt) as ex:
            t, _ = best(lambda: list(ex.map(lambda c: R.replay(KIND, sc, c[0], c[1]), chunks)), 3)
        tp[nt] = n / t / 1e6
    row["replay_Mparams_per_s"] = tp
    res["steps"].append(row)
    print("step %d: n %d | C replay vs GPU exact w %.4f%% m %.4f%% v %.4f%% | grads exactly bf16 %.2f%%" % (st, n, exact["w"], exact["m"], exact["v"], bf16))
    for th in (1, 8):
        r = row["threads%d" % th]; print("   %d thread(s): %.3f B/param, encode %.2f s, decode %.2f s, bit-exact %s" % (th, r["bytes_per_param"], r["encode_s"], r["decode_s"], r["bit_exact"]))
    print("   with an exactly-bf16 gradient: %.3f B/param" % row["bf16_grad_bytes_per_param"])
    print("   replay only, M params/s: " + "  ".join("%d thr %.0f" % (k, v) for k, v in tp.items()))
open(r"C:\tmp\ckpt-pub\fork2\distrib\measured.json", "w").write(json.dumps(res, indent=1))
print("JSON written")
