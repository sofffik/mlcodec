"""Public comparison point: EleutherAI/pythia-70m model.safetensors, step100000 -> step101000 (the pair the ULPack preprint reports:
compressed / payload in fp16: ULPack 0.601, FM-Delta 0.641, ZipNN 0.679, XOR+zstd-19 0.686; as read by the earlier helper)."""
import sys, os, json, struct, subprocess as sp, numpy as np
sys.path.insert(0, "C:/tmp/industry/checkpoints/src"); sys.path.insert(0, "C:/tmp/industry/checkpoints/out/zipnn_pkg")
import bench
D = "C:/tmp/industry/checkpoints/data/pub"; tmp = "C:/tmp/industry/checkpoints/out/tmp"; EXE = "C:/tmp/industry/checkpoints/src/fastdelta3.exe"
NT = sys.argv[1] if len(sys.argv) > 1 else "8"
def payload(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; parts = []; other = 0
        for k in sorted(k for k in h if k != "__metadata__"):
            a, b = h[k]["data_offsets"]
            if h[k]["dtype"] == "F32": f.seek(base + a); parts.append(f.read(b - a))
            else: other += b - a
    return np.frombuffer(b"".join(parts), "<f4"), len(parts), other
r32, nt, oth = payload(f"{D}/pythia-70m_step100000.safetensors"); t32, _, _ = payload(f"{D}/pythia-70m_step101000.safetensors")
t16, r16 = t32.astype(np.float16), r32.astype(np.float16)
exact = bool((t16.astype(np.float32).view(np.uint32) == t32.view(np.uint32)).all())
print(f"pythia-70m step100000 -> step101000: {nt} float tensors, {t32.size/1e6:.1f} M weights, stored as 32-bit ({t32.nbytes/1e6:.0f} MB); other data {oth/1e6:.2f} MB")
print(f"every stored 32-bit value is exactly a 16-bit float: {exact}  (if True, the 16-bit form is the same information in half the bytes)")
def fd(tg, rf, W, th):
    tg.tofile(f"{tmp}/pb_t.bin"); a = [EXE, str(W), f"{tmp}/pb_t.bin"]
    if rf is not None: rf.tofile(f"{tmp}/pb_r.bin"); a.append(f"{tmp}/pb_r.bin")
    else: a.append("-")
    o = sp.run(a + ["-", "-", str(th), "1048576", "3"], capture_output=True, text=True).stdout.strip()
    return dict(x.split("=") for x in o.split() if "=" in x)
for W, tg, rf, nm in ((16, t16, r16, "16-bit form"), (32, t32, r32, "32-bit as stored")):
    raw = tg.nbytes; print(f"--- {nm}: raw {raw/1e6:.0f} MB")
    for th in ("1", NT):
        k = fd(tg, rf, W, th); print(f"  fast coder, from previous checkpoint, {th:>2s} thread(s): {100*int(k['bytes'])/raw:6.2f}% of raw   encode {k['enc_MBps']} decode {k['dec_MBps']} MB/s", flush=True)
    k = fd(tg, None, W, NT); print(f"  fast coder, single file, {NT} threads              : {100*int(k['bytes'])/raw:6.2f}% of raw   encode {k['enc_MBps']} decode {k['dec_MBps']} MB/s", flush=True)
    dt = "float16" if W == 16 else "float32"; b, rb = tg.tobytes(), rf.tobytes()
    for nm2, fn, a in (("ZipNN single file", bench.zipnn_single, (b, dt)), ("ZipNN change mode", bench.zipnn_xor, (b, rb, dt)), ("XOR + zstd-19", bench.xor_zstd, (b, rb, W // 8))):
        c, e, d = fn(*a); print(f"  {nm2:50s}: {100*c/raw:6.2f}% of raw   encode {e:.0f} decode {d:.0f} MB/s (1 thread)", flush=True)
    T1 = [(tg.size, tg.size)]
    for nm2, mode in (("ULPack-style rebuild", "U"), ("FM-Delta-style rebuild", "F")):
        c, e, d = bench.ckc(tg, rf, T1, mode); print(f"  {nm2:50s}: {100*c/raw:6.2f}% of raw   encode {e:.0f} decode {d:.0f} MB/s (1 thread)", flush=True)
print("PUB BENCH 2 DONE")
