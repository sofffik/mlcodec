"""fastdelta4 vs fastdelta3 vs ZipNN, one thread, same machine, same files, best of several runs (the laptop is shared, so timings are noisy)."""
import sys, time, subprocess as sp, numpy as np
sys.path.insert(0, "C:/tmp/industry/checkpoints/out/zipnn_pkg")
from zipnn import ZipNN
D = "C:/tmp/industry/checkpoints/"; O = D + "data/olmo7b/model_layers_10_self_attn_o_proj_weight"; P = D + "data/pub/"
TH = sys.argv[1] if len(sys.argv) > 1 else "1"
def fd(exe, w, t, r):
    best = None
    for _ in range(3):
        o = sp.run([D + "src/" + exe, str(w), t, r, "-", "-", TH, "1048576", "7"], capture_output=True, text=True).stdout
        d = dict(x.split("=") for x in o.split() if "=" in x); assert "BIT-EXACT" in o, o
        cur = (float(d["pct"]), float(d["enc_MBps"]), float(d["dec_MBps"]))
        best = cur if best is None else (cur[0], max(best[1], cur[1]), max(best[2], cur[2]))
    return best
def tm(f, n=5):
    b = 1e9; r = None
    for _ in range(n):
        t0 = time.perf_counter(); r = f(); b = min(b, time.perf_counter() - t0)
    return r, b
def zn(tb, rb, dt):
    mb = len(tb) / 1e6; nt = int(TH)
    if rb is None:
        z = ZipNN(bytearray_dtype=dt, threads=nt); c, te = tm(lambda: z.compress(bytearray(tb))); d, td = tm(lambda: z.decompress(c)); assert bytes(d) == tb
    else:
        z = ZipNN(bytearray_dtype=dt, threads=nt, delta_compressed_type="byte"); c, te = tm(lambda: z.compress(bytearray(tb), delta_second_data=bytearray(rb))); d, td = tm(lambda: z.decompress(c, delta_second_data=bytearray(rb))); assert bytes(d) == tb
        # the timed region includes two bytearray copies of the inputs (ZipNN overwrites its input); measure and subtract them
        _, tc = tm(lambda: (bytearray(tb), bytearray(rb))); te -= tc; _, tc1 = tm(lambda: bytearray(rb)); td -= tc1
        return 100 * len(c) / len(tb), mb / te, mb / td
    _, tc = tm(lambda: bytearray(tb)); te -= tc
    return 100 * len(c) / len(tb), mb / te, mb / td
sets = [("7B model, true 32-bit (67 MB)", 32, O + ".248000.f32", O + ".247000.f32", "float32"),
        ("Pythia-70m as stored, 16-bit values in 32-bit (282 MB)", 32, P + "x32_t.bin", P + "x32_r.bin", "float32"),
        ("Pythia-70m 16-bit form (141 MB)", 16, P + "t16.bin", P + "r16.bin", "float16")]
import os, struct, json
if not os.path.exists(P + "x32_t.bin"):
    for nm, st in (("x32_t.bin", "pythia-70m_step101000.safetensors"), ("x32_r.bin", "pythia-70m_step100000.safetensors")):
        b = open(P + st, "rb").read(); h = struct.unpack("<Q", b[:8])[0]; open(P + nm, "wb").write(b[8 + h:])
print("threads:", TH)
for name, w, t, r, dt in sets:
    tb = open(t, "rb").read(); rb = open(r, "rb").read(); print(name, flush=True)
    for mode, ref in (("from previous checkpoint", r), ("single file", "-")):
        a3 = fd("fastdelta3.exe", w, t, ref); a4 = fd("fastdelta4.exe", w, t, ref); z = zn(tb, rb if ref != "-" else None, dt)
        print("  %-24s old coder %6.2f%% %5.0f / %5.0f | NEW coder %6.2f%% %5.0f / %5.0f | ZipNN %6.2f%% %5.0f / %5.0f   (size, encode / decode MB/s)" % ((mode,) + a3 + a4 + z), flush=True)
