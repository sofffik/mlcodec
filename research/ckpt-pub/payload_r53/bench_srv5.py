"""16-bit speed: the previous build (0.2.9), the new build with its AVX2 / BMI2 loops switched off, and the new build as is; ZipNN on x86."""
import os, sys, time, subprocess as sp, platform
NP = int(sys.argv[1]); ARM = platform.machine() in ("aarch64", "arm64"); ZipNN = None
if not ARM:
    try:
        from zipnn import ZipNN
    except Exception as e: print("ZipNN not available:", e)
def fd(exe, w, t, r, th, level, scalar):
    env = dict(os.environ)
    if scalar: env["FDL4_SCALAR"] = "1"
    best = None
    for _ in range(2):
        o = sp.run(["./" + exe, str(w), t, r, str(th), "4", str(level)], capture_output=True, text=True, env=env).stdout
        if "BIT-EXACT" not in o: return (float("nan"),) * 3
        d = dict(x.split("=") for x in o.split() if "=" in x); cur = (float(d["pct"]), float(d["enc_MBps"]), float(d["dec_MBps"]))
        best = cur if best is None else (cur[0], max(best[1], cur[1]), max(best[2], cur[2]))
    return best
def tm(f, n=3):
    b = 1e9; r = None
    for _ in range(n):
        t0 = time.perf_counter(); r = f(); b = min(b, time.perf_counter() - t0)
    return r, b
def zn(tb, rb, dt, th):
    if ZipNN is None: return None
    mb = len(tb) / 1e6
    try:
        if rb is None:
            z = ZipNN(bytearray_dtype=dt, threads=th); c, te = tm(lambda: z.compress(bytearray(tb))); d, td = tm(lambda: z.decompress(c)); assert bytes(d) == tb
            _, tc = tm(lambda: bytearray(tb)); te -= tc
        else:
            z = ZipNN(bytearray_dtype=dt, threads=th, delta_compressed_type="byte"); c, te = tm(lambda: z.compress(bytearray(tb), delta_second_data=bytearray(rb)))
            d, td = tm(lambda: z.decompress(c, delta_second_data=bytearray(rb))); assert bytes(d) == tb
            _, tc = tm(lambda: (bytearray(tb), bytearray(rb))); te -= tc; _, tc1 = tm(lambda: bytearray(rb)); td -= tc1
        return 100 * len(c) / len(tb), mb / te, mb / td
    except Exception as e:
        print("  ZipNN failed:", repr(e)[:120]); return None
RUNS = [("fdl4_prev", 0, "0.2.9", False), ("fdl4_new", 0, "new", False)]
if not ARM: RUNS.insert(1, ("fdl4_new", 0, "new, no AVX2", True))
sets = [l.split("|") for l in open("sets.txt").read().strip().split("\n")]
for th in sorted({1, NP}):
    print("\n--- %d thread(s) --- columns: size %% of raw, encode / decode MB/s" % th, flush=True)
    for name, w, t, r, dt in sets:
        tb = open(t, "rb").read(); rb = open(r, "rb").read(); print(name, flush=True)
        for mode, ref in (("from previous", r),):
            z = zn(tb, rb if ref != "-" else None, dt, th)
            print("  %s" % mode + ("   ZipNN %6.2f%% %5.0f / %5.0f" % z if z else "   ZipNN not run"), flush=True)
            for exe, level, label, scalar in RUNS:
                r_ = fd(exe, w, t, ref, th, level, scalar)
                print("      %-13s %6.2f%% %5.0f / %5.0f" % ((label,) + r_) + ("   vs ZipNN: encode x%.2f, decode x%.2f" % (r_[1] / z[1], r_[2] / z[2]) if z else ""), flush=True)
        del tb, rb
