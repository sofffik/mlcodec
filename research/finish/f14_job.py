"""Block form 14 against the forms it replaces, on a real file, on a server: size, encode and decode speed.
usage: f14_job.py           (free runner; needs clang, numpy, huggingface_hub, the package source in ./pkg)

Two builds of the current src_c/fdl4.c: with form 14 (default) and without it (-DFDL4_NO_FORM14 = the coder before it).
Data: every F16 tensor of bartowski/Llama-3.2-1B-Instruct-GGUF's f16 file (half-precision values that hold bfloat16
numbers), and as a control the bfloat16 tensors of the upstream safetensors file (a random low plane: form 14 must not
be chosen and the bytes must be the same in both builds). Both profiles, one and four threads; every output of either
build is decoded by the build with form 14 and compared.
PREDICTION (2026-12-03, before the run): F16 file 84.4-84.6 % -> 66-67.5 % of raw in both profiles. Decode: slower than
the fast profile's old form (one coded plane and one raw plane), 0.5-0.8x of its speed; faster than the compact
profile's old form (rANS), 2-4x. Encode: 0.7-1.2x of fast, 2-4x of compact. Control: identical bytes."""
import ctypes, json, mmap, os, struct, subprocess, sys, time
import numpy as np

DENSE = None
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get("WORK", "/mnt/work"); SRC = os.path.join(HERE, "pkg", "src_c", "fdl4.c")


def build(tag, flags):
    so = os.path.join(W, "lib_%s.so" % tag)
    r = subprocess.run(["clang", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", "-fvisibility=hidden"] + flags + ["-o", so, SRC], capture_output=True, text=True)
    if r.returncode: raise SystemExit("build %s failed: %s" % (tag, r.stderr[-300:]))
    L = ctypes.CDLL(so); L.fdl4_bound.restype = ctypes.c_size_t; L.fdl4_bound.argtypes = [ctypes.c_int, ctypes.c_size_t]
    L.fdl4_encode2.restype = ctypes.c_size_t; L.fdl4_encode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    L.fdl4_decode2.restype = ctypes.c_int; L.fdl4_decode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return L


def run(label, arrs, NEW, OLD):
    raw = sum(a.nbytes for a in arrs); res = {}
    if DENSE is not None:                                    # the sparser sample of the shipped rule must choose as the dense one did
        same = 0; tot = 0
        for a in arrs:
            for level in (0, 1):
                o = []
                for L in (NEW, DENSE):
                    cap = L.fdl4_bound(16, a.size); out = np.empty(cap, np.uint8); ln = L.fdl4_encode2(16, a.ctypes.data, None, a.size, out.ctypes.data, cap, 4, level); o.append(bytes(out[:ln]))
                tot += 1; same += o[0] == o[1]
        print("  F14 %s: the sparse sample writes the same bytes as the dense one in %d of %d encodings" % (label, same, tot), flush=True)
    print("\n== %s: %d tensors, %.1f MB" % (label, len(arrs), raw / 1e6), flush=True)
    for level, pname in ((0, "fast"), (1, "compact")):
        for tag, L in (("without form 14", OLD), ("with form 14", NEW)):
            tot = 0; te = {1: 0.0, 4: 0.0}; td = {1: 0.0, 4: 0.0}; outs = []
            for a in arrs:
                n = a.size; cap = L.fdl4_bound(16, n); out = np.empty(cap, np.uint8); back = np.empty_like(a)
                for th in (1, 4):
                    best = 1e9
                    for _ in range(2):
                        t = time.perf_counter(); ln = L.fdl4_encode2(16, a.ctypes.data, None, n, out.ctypes.data, cap, th, level); best = min(best, time.perf_counter() - t)
                    assert ln; te[th] += best; best = 1e9
                    for _ in range(3):
                        t = time.perf_counter(); rc = NEW.fdl4_decode2(16, out.ctypes.data, ln, None, back.ctypes.data, n, th); best = min(best, time.perf_counter() - t)
                    assert rc == 0 and back.tobytes() == a.tobytes(), "round trip failed"
                    td[th] += best
                tot += ln; outs.append(bytes(out[:ln]))
            res[(level, tag)] = (tot, te, td, outs); mb = raw / 1e6
            print("  %-8s %-16s %.4f of raw (%8.2f MB) | one thread: encode %5.0f, decode %5.0f MB/s | 4 threads: encode %5.0f, decode %5.0f MB/s"
                  % (pname, tag, tot / raw, tot / 1e6, mb / te[1], mb / td[1], mb / te[4], mb / td[4]), flush=True)
        (b0, e0, d0, o0), (b1, e1, d1, o1) = res[(level, "without form 14")], res[(level, "with form 14")]
        print("  F14 %s, %s: size %.4f -> %.4f of raw (%+.1f %%) | decode %.2fx on one thread, %.2fx on four | encode %.2fx / %.2fx | same bytes in %d of %d tensors"
              % (label, pname, b0 / raw, b1 / raw, 100.0 * (b1 - b0) / b0, d0[1] / d1[1], d0[4] / d1[4], e0[1] / e1[1], e0[4] / e1[4], sum(x == y for x, y in zip(o0, o1)), len(o0)), flush=True)


def main():
    sys.path.insert(0, os.path.join(HERE, "pkg"))
    from huggingface_hub import hf_hub_download
    from mlcodec import gguf_repo as G
    cpu = subprocess.run("lscpu | grep -m1 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip()
    global DENSE
    DENSE = build("dense", ["-DFDL4_SKEW_DENSE"])
    NEW = build("new", []); OLD = build("old", ["-DFDL4_NO_FORM14"]); print("built both | %s | %d cpus" % (cpu, os.cpu_count()), flush=True)
    p = hf_hub_download("bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-f16.gguf", local_dir=os.path.join(W, "f14"))
    fh = open(p, "rb"); mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    arrs = [np.ascontiguousarray(np.frombuffer(mm, np.uint16, t[4] // 2, t[3])) for t in (G._tensors(p) or []) if t[1] == "F16"]
    run("half-precision file of bfloat16 weights (Llama-3.2-1B f16.gguf)", arrs, NEW, OLD); del arrs; mm.close(); fh.close(); os.remove(p)
    q = hf_hub_download("unsloth/Llama-3.2-1B-Instruct", "model.safetensors", local_dir=os.path.join(W, "f14"))
    f = open(q, "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); m2 = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    arrs = [np.ascontiguousarray(np.frombuffer(m2, np.uint16, (v["data_offsets"][1] - v["data_offsets"][0]) // 2, 8 + n + v["data_offsets"][0])) for k, v in hdr.items() if k != "__metadata__" and v["dtype"] == "BF16"]
    run("control: the bfloat16 weights themselves (model.safetensors)", arrs, NEW, OLD)
    print("ALL DONE")


if __name__ == "__main__":
    main()
