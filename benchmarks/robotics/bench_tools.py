"""ALP (reference C++) and OpenZL (its own command-line tool) on the arrays bench_cpu.py uses.

    python bench_tools.py DATA_DIR NAME WORK_DIR OUT.json      WORK_DIR holds ozl/zli and alp_bench (see setup.sh)

OpenZL: profile for little-endian unsigned integers of the value width, at its default level, at level 9 and with a
compressor trained by `zli train` on the very same files (in-sample, the most favourable case for OpenZL).
The trained compressor itself is reported but not charged to the size. The training time is capped.
"""
import json, os, re, subprocess, sys, tempfile, time
import numpy as np
from pathlib import Path
from bench_cpu import load, payloads, cpu

TRAIN_SECS = int(os.environ.get("OZL_TRAIN_SECS", "240"))


def sh(*a, timeout=3000):
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def main(data, name, work, out):
    work = Path(work).resolve(); zli = work / "ozl/zli"; arrays, ids, info = load(data, name); P = payloads(arrays, ids)
    res = {"cpu": cpu(), "alp": {}, "openzl": {}}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        tmp = Path(tmp)
        for lay, xs in P.items():
            d = tmp / lay; d.mkdir(); raw = sum(x.nbytes for x in xs)
            for i, x in enumerate(xs): (d / f"{i:05d}_{x.shape[0]}.bin").write_bytes(x.tobytes())
            files = sorted(d.iterdir())
            tot, spd = 0, []
            for f, x in zip(files, xs):
                rc, o = sh(work / "alp_bench", "f32" if x.itemsize == 4 else "f64", x.shape[0], f, 5 if lay == "recording" else 1)
                if rc: raise RuntimeError(f"ALP {name} {lay} {f.name}: {o}")
                j = json.loads(o); tot += j["bytes"]; spd.append((x.nbytes, j))
            res["alp"][lay] = {"bytes": round(tot), "encode_MBps": round(raw / sum(n / j["encode_MBps"] for n, j in spd), 1),
                               "decode_MBps": round(raw / sum(n / j["decode_MBps"] for n, j in spd), 1),
                               "rd_share": round(sum(j["rowgroups_rd"] for _, j in spd) / sum(j["rowgroups"] for _, j in spd), 3)}
            print("ALP", name, lay, res["alp"][lay], flush=True)
            res["openzl"][lay] = r = {"default": 0, "level 9": 0, "trained": 0, "train_seconds": 0, "compressor_bytes": 0}
            for w in sorted({x.itemsize for x in xs}):       # OpenZL trains one compressor per value width
                fs = [f for f, x in zip(files, xs) if x.itemsize == w]; prof = f"le-u{8 * w}"
                td = tmp / f"{lay}_train{w}"; td.mkdir()
                for f in fs: os.link(f, td / f.name)
                trained = tmp / f"{lay}{w}.zlc"; t = time.time()
                rc, o = sh(zli, "train", "--profile", prof, td, "-o", trained, "--max-time-secs", TRAIN_SECS, "--force")
                if rc or not trained.exists(): raise RuntimeError("zli train: " + o[-600:])
                r["train_seconds"] += round(time.time() - t); r["compressor_bytes"] += trained.stat().st_size
                for nm, a in {"default": ["--profile", prof], "level 9": ["--profile", prof, "--level", 9], "trained": ["--compressor", trained]}.items():
                    for f in fs:
                        z, y = tmp / "a.zl", tmp / "a.raw"
                        rc, o = sh(zli, "compress", *a, f, "-o", z, "--force"); assert rc == 0, o[-500:]
                        rc, o = sh(zli, "decompress", z, "-o", y, "--force"); assert rc == 0, o[-500:]
                        if y.read_bytes() != f.read_bytes(): raise RuntimeError(f"OpenZL {nm} not exact")
                        r[nm] += z.stat().st_size
            print("OPENZL", name, lay, r, flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
