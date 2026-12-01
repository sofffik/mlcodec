"""Server speed comparison of the fdl4 library (fast profile = level 0, compact profile = level 1), two compilers, against ZipNN.
Same machine, same files, best of several runs."""
import sys, time, subprocess as sp, platform
NP = int(sys.argv[1]); EXES = sys.argv[2].split(','); ARM = platform.machine() in ("aarch64", "arm64")
ZipNN = None
if not ARM:                      # loading zipnn crashes Python on the ARM runner
    try:
        from zipnn import ZipNN
    except Exception as e:
        print("ZipNN not available:", e)
def fd(exe, w, t, r, th, level):
    best = None
    for _ in range(2):
        o = sp.run(["./" + exe, str(w), t, r, str(th), "5", str(level)], capture_output=True, text=True).stdout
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
            _, tc = tm(lambda: (bytearray(tb), bytearray(rb))); te -= tc; _, tc1 = tm(lambda: bytearray(rb)); td -= tc1      # copies ZipNN needs because it overwrites its inputs
        return 100 * len(c) / len(tb), mb / te, mb / td
    except Exception as e:
        print("  ZipNN failed:", repr(e)[:120]); return None
sets = [l.split("|") for l in open("sets.txt").read().strip().split("\n")]
for th in sorted({1, NP}):
    print("\n--- %d thread(s) --- columns: size %% of raw, encode / decode MB/s" % th, flush=True)
    for name, w, t, r, dt in sets:
        tb = open(t, "rb").read(); rb = open(r, "rb").read(); print(name, flush=True)
        for mode, ref in (("from previous", r), ("single file", "-")):
            z = zn(tb, rb if ref != "-" else None, dt, th)
            print("  %s" % mode + ("   ZipNN %6.2f%% %5.0f / %5.0f" % z if z else "   ZipNN not run"), flush=True)
            for e in EXES:
                for level, lname in ((2, "turbo"), (0, "fast"), (1, "compact")):
                    r_ = fd(e, w, t, ref, th, level)
                    print("      %-12s %-8s %6.2f%% %5.0f / %5.0f" % ((e, lname) + r_) + ("   vs ZipNN: encode x%.2f, decode x%.2f" % (r_[1] / z[1], r_[2] / z[2]) if z else ""), flush=True)
        del tb, rb
