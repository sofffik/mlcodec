import sys, time, numpy as np
try:
    from zipnn import ZipNN
except Exception as e:
    print("  ZipNN not available:", e); sys.exit(0)
t = open(sys.argv[1], "rb").read(); r = open(sys.argv[2], "rb").read(); th = int(sys.argv[3]); mb = len(t) / 1e6
def tm(f, *a):
    t0 = time.perf_counter(); o = f(*a); return o, time.perf_counter() - t0
for nt in sorted({1, th}):
    try:
        z = ZipNN(bytearray_dtype="float32", threads=nt); c, te = tm(z.compress, bytearray(t)); d, td = tm(z.decompress, c); assert bytes(d) == t
        print("  ZipNN single file, %d thread(s): %.2f%% of raw  encode %.0f decode %.0f MB/s" % (nt, 100 * len(c) / len(t), mb / te, mb / td))
        z = ZipNN(bytearray_dtype="float32", threads=nt, delta_compressed_type="byte"); b2 = bytearray(t); r2 = bytearray(r); r3 = bytearray(r)
        c, te = tm(lambda: z.compress(b2, delta_second_data=r2)); d, td = tm(lambda: z.decompress(c, delta_second_data=r3)); assert bytes(d) == t
        print("  ZipNN change mode, %d thread(s): %.2f%% of raw  encode %.0f decode %.0f MB/s" % (nt, 100 * len(c) / len(t), mb / te, mb / td))
    except Exception as e:
        print("  ZipNN failed with %d thread(s): %r" % (nt, e))
