"""Does our sao decode get faster with repetition, and is it page faults? (prediction W2 in PREDICTIONS.md)
Fresh process: encode once, then 60 decodes in a row; for each, the time and the minor page faults it caused.
Run twice by run_codec.sh: as is, and with glibc told to keep freed memory (MALLOC_MMAP_THRESHOLD_ / TRIM)."""
import bz2, os, subprocess, time
try:
    import resource
    def faults(): return resource.getrusage(resource.RUSAGE_SELF).ru_minflt
except ImportError:                                 # Windows (plumbing check only)
    def faults(): return 0
import numpy as np
import mlcodec.rules as rules

SMOKE = os.environ.get("INTS_SMOKE") == "1"
WORK = os.environ.get("WORK", "work")
SAO_DT = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
TAG = os.environ.get("WARM_TAG", "as is")


def data():
    if SMOKE:
        r = np.random.default_rng(3); n = 30000; rec = np.zeros(n, SAO_DT)
        rec["ra"] = np.sort(r.integers(0, 1 << 26, n)) * (2 * np.pi / (1 << 26)); rec["mag"] = r.integers(-100, 1200, n)
        return bytes(28) + rec.tobytes()
    os.makedirs(WORK, exist_ok=True); p = WORK + "/sao.bz2"
    if not os.path.exists(p):
        subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2"], check=True)
    return bz2.decompress(open(p, "rb").read())


if __name__ == "__main__":
    d = data(); blob = rules.encode_records(d, SAO_DT, 28, threads=1); ts = []; fs = []
    for i in range(60):
        f0 = faults(); t = time.perf_counter()
        o = rules.decode_records(blob, threads=1)
        ts.append((time.perf_counter() - t) * 1e3); fs.append(faults() - f0)
        if o != d: raise SystemExit("NOT EXACT")
    pick = [0, 1, 2, 4, 9, 14, 19, 29, 59]
    line = "WARM | %s | ms (minor faults) for decode no. %s | best of 1-15 %.2f, best of 16-60 %.2f, median of 31-60 %.2f ms" % (
        TAG, " ".join("%d: %.2f (%d)" % (i + 1, ts[i], fs[i]) for i in pick), min(ts[:15]), min(ts[15:]), float(np.median(ts[30:])))
    print(line, flush=True)
    with open("ints_results_warm.txt", "a") as f:
        f.write(line + "\n")
