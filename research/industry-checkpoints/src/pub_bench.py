"""Public comparison point: EleutherAI Pythia checkpoints AS STORED (fp16 model.safetensors), consecutive steps.
The ULPack preprint reports, for pythia-70m step100000 -> step101000 (compressed / payload): ULPack 0.601, FM-Delta 0.641,
ZipNN 0.679, XOR+zstd-19 0.686 (numbers as read by the earlier helper; not re-verified here).
usage: pub_bench.py <repo, e.g. EleutherAI/pythia-70m> <ref step> <target step> [threads]"""
import sys, os, json, struct, time, urllib.request, subprocess as sp, numpy as np
sys.path.insert(0, "C:/tmp/industry/checkpoints/src"); sys.path.insert(0, "C:/tmp/industry/checkpoints/out/zipnn_pkg")
repo, s0, s1 = sys.argv[1], sys.argv[2], sys.argv[3]; NT = sys.argv[4] if len(sys.argv) > 4 else "8"
D = "C:/tmp/industry/checkpoints/data/pub"; os.makedirs(D, exist_ok=True); tmp = "C:/tmp/industry/checkpoints/out/tmp"; os.makedirs(tmp, exist_ok=True)
def fetch(step):
    out = f"{D}/{repo.split('/')[-1]}_step{step}.safetensors"
    if os.path.exists(out) and os.path.getsize(out) > 1000: return out
    u = f"https://huggingface.co/{repo}/resolve/step{step}/model.safetensors"; t = time.time()
    rq = urllib.request.Request(u, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(rq, timeout=120) as r, open(out + ".part", "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b)
    assert total == 0 or os.path.getsize(out + ".part") == total, "short download"
    os.replace(out + ".part", out); print(f"downloaded {out} {os.path.getsize(out)/1e6:.0f} MB in {time.time()-t:.0f} s", flush=True); return out
def payload(path, dtype="F16"):
    """concatenate the raw bytes of all tensors of one dtype, in header (name) order; returns (bytes, n tensors, other bytes)"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; parts = []; other = 0
        for k in sorted(k for k in h if k != "__metadata__"):
            a, b = h[k]["data_offsets"]
            if h[k]["dtype"] == dtype: f.seek(base + a); parts.append(f.read(b - a))
            else: other += b - a
    return b"".join(parts), len(parts), other, sorted(set(v["dtype"] for k, v in h.items() if k != "__metadata__"))
p0, p1 = fetch(s0), fetch(s1)
r, nt, oth, dts = payload(p0); t, _, _, _ = payload(p1)
assert len(r) == len(t)
print(f"{repo} step{s0} -> step{s1}: {nt} fp16 tensors, payload {len(t)/1e6:.1f} MB, other dtypes {dts} {oth/1e6:.2f} MB (not coded here)", flush=True)
open(f"{tmp}/pb_t.bin", "wb").write(t); open(f"{tmp}/pb_r.bin", "wb").write(r)
EXE = "C:/tmp/industry/checkpoints/src/fastdelta2.exe"
for th in ("1", NT):
    o = sp.run([EXE, "16", f"{tmp}/pb_t.bin", f"{tmp}/pb_r.bin", "-", f"{tmp}/pb_o.bin", th], capture_output=True, text=True).stdout.strip()
    print(f"  fastdelta2 from previous checkpoint, {th} thread(s): {o}", flush=True)
o = sp.run([EXE, "16", f"{tmp}/pb_t.bin", "-", "-", f"{tmp}/pb_o.bin", NT], capture_output=True, text=True).stdout.strip()
print(f"  fastdelta2 single file, {NT} threads: {o}", flush=True)
import bench
tt, rr = np.frombuffer(t, np.float16), np.frombuffer(r, np.float16)
for nm, fn, a in (("ZipNN single", bench.zipnn_single, (t, "float16")), ("ZipNN change mode", bench.zipnn_xor, (t, r, "float16")), ("XOR + zstd-19", bench.xor_zstd, (t, r, 2))):
    c, e, d = fn(*a); print(f"  {nm:20s}: {100*c/len(t):.2f}% of payload, enc {e:.0f} dec {d:.0f} MB/s (1 thread)", flush=True)
T1 = [(tt.size, tt.size)]
for nm, mode in (("ULPack-style rebuild (ckc U)", "U"), ("FM-Delta-style rebuild (ckc F)", "F")):
    c, e, d = bench.ckc(tt, rr, T1, mode); print(f"  {nm:30s}: {100*c/len(t):.2f}% of payload, enc {e:.0f} dec {d:.0f} MB/s", flush=True)
print("PUB BENCH DONE")
