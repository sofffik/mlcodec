"""The shipped mlcodec.replay on the stored GPU captures: one raw file for the "bytes per parameter per step" claim.
usage: python research/finish/replay_measure.py <folder with the captures> > research/finish/results/replay_shipped_results.txt

A capture is an .npz with the float32 state before one optimizer step (w0, m0, v0), the gradient the step used (g) and
the state the GPU kernel produced (w1, m1, v1), all as flat arrays, plus the hyper-parameters and the step number.
The captures are samples kept from the GPU runs of 2026-11-26/27 (every 16th value of Pythia-160m on an A100, every
64th on a T4, every 64th of the 35.8 M-parameter model under two torch versions). They are data and are not in git.
For each capture this script does what TorchStepRecorder.save does: choose_kind picks the recipe, encode_step writes
the step file, load_step restores it from the state before, and the result is compared bit for bit with the GPU's.
PREDICTION (written before the first run, 2026-12-03): A100 sample 1.14 bytes per parameter (the fork session measured
1.142 with its prototype on this file), T4 Pythia sample 1.09-1.10, the small model 1.0-1.1; corrections below 0.001
where the recipe matches the kernel; 100 % of values restored exactly on every capture; plain delta 6.3-7.1."""
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import mlcodec
from mlcodec import replay as R

PYTHIA_HP = {"lr": 0.0001, "betas": [0.9, 0.95], "eps": 1e-08, "weight_decay": 0.1}
A100_STEPS = {"sample_step21.npz": 21, "sample_step22.npz": 22, "sample_step23.npz": 23}
LABEL = {"gpu_a100": "A100-SXM4-40GB, torch 2.14.1, Pythia-160m on WikiText-2, every 16th value",
         "gpu2_cgpu_t4": "Tesla T4, Colab"}


def bits_equal(a, b): return bool(np.array_equal(np.asarray(a, np.float32).reshape(-1).view(np.uint32), np.asarray(b, np.float32).reshape(-1).view(np.uint32)))


def one(path):
    z = np.load(path, allow_pickle=True); base = os.path.basename(path); folder = os.path.basename(os.path.dirname(path))
    if "hp" in z.files: hp = json.loads(str(z["hp"])); step = int(float(z["step"]))
    elif folder == "gpu_a100": hp = PYTHIA_HP; step = A100_STEPS[base]            # hyper-parameters of that run: its results.txt
    else: return None
    prev = {"t": {"w": z["w0"], "m": z["m0"], "v": z["v0"]}}; new = {"t": {"w": z["w1"], "m": z["m1"], "v": z["v1"]}}; g = {"t": z["g"]}; n = z["g"].size
    meta = [{"names": ["t"], "hp": hp, "step": step, "first": False}]
    kind = R.choose_kind(["adamw_fused", "adamw_fused32"], meta, prev, g, new); sc = R.scalars(kind, hp, step)
    rp = R.replay(kind, sc, prev["t"], g["t"])
    ex = {k: 100.0 * float(np.mean(rp[k].view(np.uint32) == new["t"][k].view(np.uint32))) for k in ("w", "m", "v")}
    t0 = time.perf_counter(); blob = R.encode_step(kind, [{"scalars": sc, "names": ["t"]}], prev, g, new, level=1); te = time.perf_counter() - t0
    t0 = time.perf_counter(); back = R.load_step(blob, prev); td = time.perf_counter() - t0
    ok = all(bits_equal(back["t"][k], new["t"][k]) for k in ("w", "m", "v"))
    h = R._parse(memoryview(blob))[0]; parts = h["tensors"][0]["parts"]; gd = h["tensors"][0]["grad_dtype"]
    delta = sum(len(mlcodec.compress(new["t"][k], ref=prev["t"][k], level=1)) for k in ("w", "m", "v"))
    alone = sum(len(mlcodec.compress(new["t"][k], level=1)) for k in ("w", "m", "v"))
    print("%s/%s | step %d | %d values | recipe chosen %s | replay = GPU: w %.4f %% m %.4f %% v %.4f %%" % (folder, base, step, n, kind, ex["w"], ex["m"], ex["v"]))
    print("    step file %d bytes = %.4f bytes per parameter (gradient as %s %.4f + corrections w %.5f m %.5f v %.5f + header %.5f) | restored bit for bit: %s"
          % (len(blob), len(blob) / n, gd, parts["g"][1] / n, parts["w"][1] / n, parts["m"][1] / n, parts["v"][1] / n, (len(blob) - sum(p[1] for p in parts.values())) / n, "YES" if ok else "NO"))
    print("    same state as a plain delta of the previous one %.3f | alone %.3f | raw 12 | this machine, default threads: write %.2f s, restore %.2f s (%.0f / %.0f M values a second)"
          % (delta / n, alone / n, te, td, n / 1e6 / te, n / 1e6 / td))
    return folder, base, len(blob) / n, parts["g"][1] / n, sum(parts[k][1] for k in ("w", "m", "v")) / n, ok, delta / n


def main(root):
    import platform
    print("=== shipped mlcodec.replay on stored GPU captures | mlcodec %s | replay library version %s | %s %s | numpy %s"
          % (mlcodec.__version__, getattr(R._L(), "mlr_version", lambda: "?")(), platform.system(), platform.machine(), np.__version__))
    rows = []
    for sub in ("gpu_a100", "gpu2_cgpu_t4"):
        for p in sorted(glob.glob(os.path.join(root, sub, "*.npz"))):
            r = one(p)
            if r: rows.append(r)
    print("SUMMARY (bytes per parameter per step, full float32 AdamW state = 12 raw):")
    groups = {}
    for folder, base, tot, gr, cor, ok, delta in rows: groups.setdefault((folder, base.rsplit("_step", 1)[0]), []).append((tot, gr, cor, ok, delta))
    for (folder, name), v in groups.items():
        print("  %s %s: %d steps | step file %.3f-%.3f (gradient %.3f-%.3f, corrections %.5f-%.5f) | plain delta %.2f-%.2f | all restored exactly: %s"
              % (folder, name, len(v), min(x[0] for x in v), max(x[0] for x in v), min(x[1] for x in v), max(x[1] for x in v), min(x[2] for x in v), max(x[2] for x in v), min(x[4] for x in v), max(x[4] for x in v), all(x[3] for x in v)))
    print("RANGE over every capture: %.3f-%.3f bytes per parameter per step" % (min(r[2] for r in rows), max(r[2] for r in rows)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "C:/tmp/ckpt-pub/fork/replay")
