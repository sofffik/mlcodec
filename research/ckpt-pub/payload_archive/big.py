"""Code a big checkpoint against the previous one in pieces (so it fits in a small server's memory) and add up the result.
usage: big.py <old.safetensors> <new.safetensors> <threads> <zipnn 0/1> [max_GB]"""
import sys, json, struct, subprocess, time, os
old, new, NP, ZREF = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); MAXB = int(float(sys.argv[5]) * 1e9) if len(sys.argv) > 5 else 1 << 62
CH = 1 << 30
def head(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); return 8 + n, {k: v for k, v in h.items() if k != "__metadata__"}
bo, ho = head(old); bn, hn = head(new)
assert {k: (v["dtype"], v["data_offsets"]) for k, v in ho.items()} == {k: (v["dtype"], v["data_offsets"]) for k, v in hn.items()}, "the two files are laid out differently"
by = {}
for k, v in hn.items(): by[v["dtype"]] = by.get(v["dtype"], 0) + v["data_offsets"][1] - v["data_offsets"][0]
print("  stored number formats: " + ", ".join("%s %.0f MB" % (d, b / 1e6) for d, b in sorted(by.items())), flush=True)
def run(args):
    o = subprocess.run(["./fastdelta3"] + args, capture_output=True, text=True).stdout
    d = dict(x.split("=") for x in o.split() if "=" in x); d["ok"] = "BIT-EXACT" in o
    if not d["ok"]: print("  CODER OUTPUT:", o[:300])
    return d
def tm(f, *a):
    t0 = time.perf_counter(); r = f(*a); return r, time.perf_counter() - t0
ZipNN = None
if ZREF:                      # loading zipnn crashes Python on the ARM runner, so load it only when asked
    try:
        from zipnn import ZipNN
    except Exception:
        ZipNN = None
for dt, W in (("F32", 32), ("BF16", 16), ("F16", 16)):
    rngs = sorted(tuple(v["data_offsets"]) for v in hn.values() if v["dtype"] == dt)
    if not rngs: continue
    tot = sum(b - a for a, b in rngs); tot = min(tot, MAXB)
    agg = {}   # name -> [bytes, enc_seconds, dec_seconds]
    def add(name, nbytes, raw, e, d):
        a = agg.setdefault(name, [0, 0.0, 0.0]); a[0] += nbytes; a[1] += raw / 1e6 / e; a[2] += raw / 1e6 / d
    done = 0; blocks = [0, 0, 0]; allok = True; first = True; fo = open(old, "rb"); fn = open(new, "rb"); ri = 0; pos = rngs[0][0]
    while done < tot:
        want = min(CH, tot - done); tb = bytearray(); rb = bytearray()
        while len(tb) < want and ri < len(rngs):
            a, b = rngs[ri]; take = min(b - pos, want - len(tb))
            fn.seek(bn + pos); tb += fn.read(take); fo.seek(bo + pos); rb += fo.read(take); pos += take
            if pos >= b:
                ri += 1
                if ri < len(rngs): pos = rngs[ri][0]
        raw = len(tb); open("c_t.bin", "wb").write(tb); open("c_r.bin", "wb").write(rb)
        d = run([str(W), "c_t.bin", "c_r.bin", "-", "-", str(NP), "1048576", "1"]); allok &= d["ok"]
        add("fast coder, from previous checkpoint, %d threads" % NP, int(d["bytes"]), raw, float(d["enc_MBps"]), float(d["dec_MBps"]))
        a, b = d["delta_blocks"].split("/"); blocks[0] += int(a); blocks[1] += int(b); blocks[2] += int(d.get("narrowed_to_16bit", 0))
        if first and NP > 1:
            for th in sorted({1, 2} - {NP}):
                d1 = run([str(W), "c_t.bin", "c_r.bin", "-", "-", str(th), "1048576", "1"]); allok &= d1["ok"]
                print("  first piece only (%.0f MB), %d thread(s): %s%% of raw, encode %s decode %s MB/s" % (raw / 1e6, th, d1["pct"], d1["enc_MBps"], d1["dec_MBps"]), flush=True)
        s = run([str(W), "c_t.bin", "-", "-", "-", str(NP), "1048576", "1"]); allok &= s["ok"]
        add("fast coder, single file (no previous checkpoint), %d threads" % NP, int(s["bytes"]), raw, float(s["enc_MBps"]), float(s["dec_MBps"]))
        if ZREF and ZipNN and W == 32:
            try:
                for nt in sorted({1, NP}):
                    z = ZipNN(bytearray_dtype="float32", threads=nt); c, te = tm(z.compress, bytearray(tb)); dd, td = tm(z.decompress, c); assert bytes(dd) == bytes(tb)
                    add("ZipNN single file, %d thread(s)" % nt, len(c), raw, raw / 1e6 / te, raw / 1e6 / td)
                    z = ZipNN(bytearray_dtype="float32", threads=nt, delta_compressed_type="byte"); b2 = bytearray(tb); r2 = bytearray(rb); r3 = bytearray(rb)
                    c, te = tm(lambda: z.compress(b2, delta_second_data=r2)); dd, td = tm(lambda: z.decompress(c, delta_second_data=r3)); assert bytes(dd) == bytes(tb)
                    add("ZipNN change mode, %d thread(s)" % nt, len(c), raw, raw / 1e6 / te, raw / 1e6 / td)
            except Exception as e:
                print("  ZipNN failed:", repr(e)[:200]); ZREF = 0
        done += raw; first = False; del tb, rb
    print("  %s part: %.2f GB coded in %d pieces; blocks coded as a change %d of %d; blocks found to be 16-bit values %d; every piece decoded exactly: %s"
          % (dt, done / 1e9, (done + CH - 1) // CH, blocks[0], blocks[1], blocks[2], allok))
    for name, (nb, te, td) in agg.items():
        print("    %-58s %6.2f%% of raw   encode %5.0f decode %5.0f MB/s" % (name, 100 * nb / done, done / 1e6 / te, done / 1e6 / td), flush=True)
for f in ("c_t.bin", "c_r.bin"):
    if os.path.exists(f): os.remove(f)
