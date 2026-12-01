import sys, json, struct, numpy as np
old, new, out, rep16 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
def payload(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; parts = []; other = 0
        for k in sorted(k for k in h if k != "__metadata__"):
            a, b = h[k]["data_offsets"]
            if h[k]["dtype"] == "F32": f.seek(base + a); parts.append(f.read(b - a))
            else: other += b - a
    return np.frombuffer(b"".join(parts), "<f4"), other
r, _ = payload(old); t, other = payload(new)
t.tofile(out + "_t32.bin"); r.tofile(out + "_r32.bin")
with np.errstate(over="ignore"):
    t16, r16 = t.astype(np.float16), r.astype(np.float16)
exact = bool((t16.astype(np.float32).view(np.uint32) == t.view(np.uint32)).all() and (r16.astype(np.float32).view(np.uint32) == r.view(np.uint32)).all())
print("  %.1f M weights stored as 32-bit (%.0f MB); other data %.2f MB; every value is exactly a 16-bit float: %s" % (t.size / 1e6, t.nbytes / 1e6, other / 1e6, exact))
if rep16 and exact:
    np.tile(t16, rep16).tofile(out + "_t16.bin"); np.tile(r16, rep16).tofile(out + "_r16.bin")
