"""Silesia sao: ours (mlcodec.rules.encode_records, format-v1 library as installed, no timers) on one thread, size and
encode / decode speed, decoded and compared every run. OpenZL runs after it in the same job (ozl_sao.sh), on the same
machine. Prediction R1 in PREDICTIONS.md was written before the run."""
import bz2, os, subprocess, time
import numpy as np
import mlcodec, mlcodec.rules as rules

SMOKE = os.environ.get("INTS_SMOKE") == "1"
WORK = os.environ.get("WORK", "work")
SAO_DT = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


def machine():
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name") or ln.startswith("CPU part"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine()


def data():
    if SMOKE:
        r = np.random.default_rng(3); n = 30000; rec = np.zeros(n, SAO_DT)
        rec["ra"] = np.sort(r.integers(0, 1 << 26, n)) * (2 * np.pi / (1 << 26)); rec["dec"] = r.integers(-(1 << 24), 1 << 24, n) * (np.pi / (1 << 25))
        rec["mag"] = r.integers(-100, 1200, n); rec["pra"] = (r.integers(-900, 900, n) * 1e-4).astype("<f4")
        return bytes(28) + rec.tobytes()
    os.makedirs(WORK, exist_ok=True); p = WORK + "/sao.bz2"
    if not os.path.exists(p):
        subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2"], check=True)
    b = bz2.decompress(open(p, "rb").read())
    if len(b) != 7251944:
        raise SystemExit("sao: %d bytes, expected 7251944" % len(b))
    open(WORK + "/sao", "wb").write(b)
    return b


def best(f, reps):
    t, out = 1e18, None
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); dt = time.perf_counter() - t0
        if dt < t: t, out = dt, r
    return t, out


if __name__ == "__main__":
    d = data(); mb = len(d) / 1e6
    say("SAOVS | %s | %d logical CPUs | mlcodec %s | numpy %s" % (machine(), os.cpu_count() or 1, mlcodec.__version__, np.__version__))
    te, blob = best(lambda: rules.encode_records(d, SAO_DT, 28, threads=1), 3)
    td, back = best(lambda: rules.decode_records(blob, threads=1), 15)
    same = back == d
    allsame = all(rules.decode_records(blob, threads=1) == d for _ in range(3))
    say("OURS | sao | %d bytes | encode %.1f MB/s (best of 3) | decode %.2f ms = %.0f MB/s (best of 15) | %s" % (len(blob), mb / te, td * 1e3, mb / td, "exact" if same and allsame else "NOT EXACT"))
    with open("ints_results_saovs.txt", "w") as f:
        f.write("\n".join(OUT) + "\n")
    print("OURS DONE", flush=True)
