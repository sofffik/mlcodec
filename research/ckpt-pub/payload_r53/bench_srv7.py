"""Round 27 speed and size: the 0.2.9 build against the new one (zero / mixed-width marking, AVX2 loops), ZipNN on x86.
sets.txt lines: name|W|target|ref or -|dtype for ZipNN"""
import os, sys, time, subprocess as sp, platform
NP = int(sys.argv[1]); ARM = platform.machine() in ("aarch64", "arm64"); ZipNN = None
if not ARM:
    try:
        from zipnn import ZipNN
    except Exception as e: print("ZipNN not available:", e)
def fd(exe, w, t, r, th, level):
    best = None
    for _ in range(2):
        o = sp.run(["./" + exe, str(w), t, r, str(th), "4", str(level)], capture_output=True, text=True).stdout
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
sets = [l.split("|") for l in open("sets.txt").read().strip().split("\n")]
for th in sorted({1, NP}):
    print("\n--- %d thread(s) --- columns: size %% of raw, encode / decode MB/s" % th, flush=True)
    for name, w, t, r, dt in sets:
        tb = open(t, "rb").read(); rb = open(r, "rb").read() if r != "-" else None
        z = zn(tb, rb, dt, th)
        print(name + ("   | ZipNN %6.2f%% %5.0f / %5.0f" % z if z else "   | ZipNN not run"), flush=True)
        for level, lname in ((0, "fast"), (1, "compact")):
            a = fd("fdl4_prev", w, t, r, th, level); b = fd("fdl4_new", w, t, r, th, level)
            print("      %-8s before %6.2f%% %5.0f / %5.0f    new %6.2f%% %5.0f / %5.0f    new/before: encode x%.2f decode x%.2f" % ((lname,) + a + b + (b[1] / a[1], b[2] / a[2]))
                  + ("   new/ZipNN: size %+.1f pts, encode x%.2f, decode x%.2f" % (b[0] - z[0], b[1] / z[1], b[2] / z[2]) if z else ""), flush=True)
        del tb, rb
