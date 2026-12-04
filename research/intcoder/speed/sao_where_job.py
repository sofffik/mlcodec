"""Where every millisecond of the sao decode goes (prediction W1 in PREDICTIONS.md, written before the run).
Every C function of both libraries (fdli: the integer coder, fdlr: the rules front end) is wrapped with a timer by
name; the Python side is profiled with cProfile. Library as installed (no phase timers). One thread."""
import bz2, cProfile, ctypes, io, os, pstats, subprocess, time
import numpy as np
import mlcodec.ints as ints, mlcodec.rules as rules
from mlcodec import _fdlr

SMOKE = os.environ.get("INTS_SMOKE") == "1"
WORK = os.environ.get("WORK", "work")
SAO_DT = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
OUT = []
REPS = 5 if SMOKE else 30


def say(s=""):
    print(s, flush=True); OUT.append(s)


def data():
    if SMOKE:
        r = np.random.default_rng(3); n = 30000; rec = np.zeros(n, SAO_DT)
        rec["ra"] = np.sort(r.integers(0, 1 << 26, n)) * (2 * np.pi / (1 << 26)); rec["dec"] = r.integers(-(1 << 24), 1 << 24, n) * (np.pi / (1 << 25))
        rec["mag"] = r.integers(-100, 1200, n); rec["pra"] = (r.integers(-900, 900, n) * 1e-4).astype("<f4")
        return bytes(28) + rec.tobytes()
    os.makedirs(WORK, exist_ok=True); p = WORK + "/sao.bz2"
    if not os.path.exists(p):
        subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2"], check=True)
    return bz2.decompress(open(p, "rb").read())


CT = {}


def wrap(lib, tag):
    for name in list(vars(lib)):                     # ctypes caches looked-up functions in the instance dict
        f = getattr(lib, name)
        if not isinstance(f, ctypes._CFuncPtr):
            continue

        def mk(f=f, key="%s.%s" % (tag, name)):
            def g(*a):
                t = time.perf_counter_ns(); r = f(*a); d = time.perf_counter_ns() - t
                c = CT.setdefault(key, [0, 0]); c[0] += 1; c[1] += d
                return r
            return g
        setattr(lib, name, mk())


if __name__ == "__main__":
    d = data(); blob = rules.encode_records(d, SAO_DT, 28, threads=1)
    assert rules.decode_records(blob, threads=1) == d
    best = 1e18
    for _ in range(REPS):
        t = time.perf_counter(); rules.decode_records(blob, threads=1); best = min(best, time.perf_counter() - t)
    import platform
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.machine()) if os.path.exists("/proc/cpuinfo") else platform.processor()
    say("WHERE | %s | sao %d bytes | decode best of %d, no wrappers: %.2f ms" % (cpu, len(blob), REPS, best * 1e3))
    # every C call that the decode made (wrapping after a first decode so ctypes has cached the functions in use)
    wrap(ints._load(), "fdli"); wrap(_fdlr._load(), "fdlr")
    CT.clear(); t = time.perf_counter()
    for _ in range(REPS): rules.decode_records(blob, threads=1)
    tw = (time.perf_counter() - t) / REPS
    tot_c = sum(v[1] for v in CT.values()) / REPS / 1e6
    say("WHERE | with wrappers %.2f ms a decode, of it inside C functions %.2f ms, Python and numpy %.2f ms" % (tw * 1e3, tot_c, tw * 1e3 - tot_c))
    for k, (n, ns) in sorted(CT.items(), key=lambda kv: -kv[1][1]):
        say("C | %-28s | %5.1f calls | %7.3f ms a decode" % (k, n / REPS, ns / REPS / 1e6))
    pr = cProfile.Profile(); pr.enable()
    for _ in range(REPS): rules.decode_records(blob, threads=1)
    pr.disable(); s = io.StringIO(); st = pstats.Stats(pr, stream=s); st.sort_stats("tottime").print_stats(30)
    for ln in s.getvalue().splitlines():
        p = ln.split()
        try:
            own, cum = float(p[1]), float(p[3])
        except (ValueError, IndexError):
            continue
        if len(p) >= 6 and p[0].replace("/", "").isdigit():
            say("PY | calls %s | own %.3f ms a decode | with callees %.3f ms | %s" % (p[0], float(p[1]) / REPS * 1e3, float(p[3]) / REPS * 1e3, " ".join(p[5:])[-110:]))
    with open("ints_results_where.txt", "w") as f:
        f.write("\n".join(OUT) + "\n")
    print("JOB DONE", flush=True)
