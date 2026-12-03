"""Form 14, kind 1 (the top three mantissa bits coded together with the exponent, compact profile) on the eight bfloat16
files of round 58b, against the same build without it and against ZipNN. PREDICTION_joint.md.
usage: jx_job.py           (free runner; needs clang, numpy, zipnn, the package source in ./pkg)
Every output is decoded by the build with the form and compared. Sizes are of the bfloat16 tensors of the file."""
import ctypes, json, mmap, os, struct, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get("WORK", "/mnt/work"); SRC = os.path.join(HERE, "pkg", "src_c", "fdl4.c")
REPOS = ["Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B-Instruct", "numind/NuExtract-1.5-tiny",
         "HuggingFaceTB/SmolLM2-360M-Instruct", "saheedniyi/YarnGPT2", "Qwen/Qwen2.5-1.5B-Instruct"]
try:
    from zipnn import ZipNN
except Exception as e:
    ZipNN = None; print("ZipNN not available: %r" % (e,))


def build(tag, flags):
    so = os.path.join(W, "lib_%s.so" % tag)
    r = subprocess.run(["clang", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", "-fvisibility=hidden"] + flags + ["-o", so, SRC], capture_output=True, text=True)
    if r.returncode: raise SystemExit("build %s failed: %s" % (tag, r.stderr[-300:]))
    L = ctypes.CDLL(so); L.fdl4_bound.restype = ctypes.c_size_t; L.fdl4_bound.argtypes = [ctypes.c_int, ctypes.c_size_t]
    L.fdl4_encode2.restype = ctypes.c_size_t; L.fdl4_encode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    L.fdl4_decode2.restype = ctypes.c_int; L.fdl4_decode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return L


def ours(L, DEC, arrs, level, th):
    tot = 0; te = td = 0.0; kinds = {}
    for a in arrs:
        n = a.size; cap = L.fdl4_bound(16, n); out = np.empty(cap, np.uint8); back = np.empty_like(a); best = 1e9
        for _ in range(2):
            t = time.perf_counter(); ln = L.fdl4_encode2(16, a.ctypes.data, None, n, out.ctypes.data, cap, th, level); best = min(best, time.perf_counter() - t)
        assert ln; te += best; best = 1e9
        for _ in range(3):
            t = time.perf_counter(); rc = DEC.fdl4_decode2(16, out.ctypes.data, ln, None, back.ctypes.data, n, th); best = min(best, time.perf_counter() - t)
        assert rc == 0 and back.tobytes() == a.tobytes(), "round trip failed"
        td += best; tot += ln
        nblk = (n + (1 << 20) - 1) >> 20                              # stream: 24-byte header, 20 bytes an index entry, then the blocks
        for b in range(nblk):
            off = int(np.frombuffer(out[24 + 20 * b:32 + 20 * b].tobytes(), "<u8")[0]); f = int(out[off]); k = (f, int(out[off + 1]) if f == 14 else -1); kinds[k] = kinds.get(k, 0) + 1
    return tot, te, td, kinds


def zipnn(arrs, th):
    tot = 0; te = td = 0.0
    for a in arrs:
        z = ZipNN(bytearray_dtype="bfloat16", threads=th); best = 1e9
        for _ in range(2):
            b = bytearray(a.tobytes()); t = time.perf_counter(); c = z.compress(b); best = min(best, time.perf_counter() - t)
        te += best; best = 1e9
        for _ in range(3):
            t = time.perf_counter(); d = z.decompress(c); best = min(best, time.perf_counter() - t)
        assert bytes(d) == a.tobytes(), "ZipNN round trip failed"
        td += best; tot += len(c)
    return tot, te, td


def one(repo, NEW, OLD):
    p = os.path.join(W, "jx.safetensors")
    if subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://huggingface.co/%s/resolve/main/model.safetensors" % repo]).returncode: print("JX %s: download failed" % repo); return
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    arrs = [np.ascontiguousarray(np.frombuffer(mm, np.uint16, (v["data_offsets"][1] - v["data_offsets"][0]) // 2, 8 + n + v["data_offsets"][0])) for k, v in hdr.items() if k != "__metadata__" and v["dtype"] == "BF16"]
    raw = sum(a.nbytes for a in arrs); mb = raw / 1e6
    print("\n== %s: %d bfloat16 tensors, %.0f MB" % (repo, len(arrs), mb), flush=True)
    res = {}
    for th in (1, 4):
        rows = [("fast", NEW, 0), ("compact without the joint kind", OLD, 1), ("compact with the joint kind", NEW, 1)]
        for name, L, lv in rows:
            tot, te, td, kinds = ours(L, NEW, arrs, lv, th); res[(name, th)] = (tot, te, td)
            print("  %d thread(s) %-31s %.4f of raw | encode %5.0f, decode %5.0f MB/s%s" % (th, name, tot / raw, mb / te, mb / td,
                  (" | blocks by form: " + ", ".join("%s x %d" % ("14/%d" % k[1] if k[0] == 14 else str(k[0]), v) for k, v in sorted(kinds.items()))) if th == 1 else ""), flush=True)
        if ZipNN is not None:
            tot, te, td = zipnn(arrs, th); res[("zipnn", th)] = (tot, te, td)
            print("  %d thread(s) %-31s %.4f of raw | encode %5.0f, decode %5.0f MB/s" % (th, "ZipNN", tot / raw, mb / te, mb / td), flush=True)
    a, b = res[("compact without the joint kind", 1)], res[("compact with the joint kind", 1)]; a4, b4 = res[("compact without the joint kind", 4)], res[("compact with the joint kind", 4)]
    line = "  JX %s: compact %.4f -> %.4f of raw (%+.2f %%) | decode %.2fx on one thread, %.2fx on four | encode %.2fx / %.2fx" % (repo, a[0] / raw, b[0] / raw, 100.0 * (b[0] - a[0]) / a[0], a[2] / b[2], a4[2] / b4[2], a[1] / b[1], a4[1] / b4[1])
    if ("zipnn", 1) in res:
        z, z4 = res[("zipnn", 1)], res[("zipnn", 4)]
        line += " | against ZipNN %.4f: %+.2f points, decode %.2fx / %.2fx of ZipNN's, encode %.2fx / %.2fx" % (z[0] / raw, 100.0 * (b[0] - z[0]) / raw, z[2] / b[2], z4[2] / b4[2], z[1] / b[1], z4[1] / b4[1])
    print(line, flush=True)
    del arrs; mm.close(); f.close(); os.remove(p)


if __name__ == "__main__":
    cpu = subprocess.run("lscpu | grep -m1 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip()
    NEW = build("new", []); OLD = build("old", ["-DFDL4_NO_JOINT"]); print("built both | %s | %d cpus" % (cpu, os.cpu_count()), flush=True)
    for repo in REPOS:
        try: one(repo, NEW, OLD)
        except Exception as e: print("JX %s failed: %r" % (repo, repr(e)[:300]), flush=True)
    print("ALL DONE")
