"""Modes 11 and 12 in the FAST profile: what they cost in bytes and what they buy in decode time, on real fine-tunes.
PREDICTION_m1112.md. usage: m1112_job.py            (free runner; needs clang, numpy, the package source in ./pkg)

Builds of the CURRENT src_c/fdl4.c that differ only in the encoder's choice for a fast-profile block (the format and
the decoder are the same; every output is decoded by the shipped build and compared):
  S     shipped: a byte form (unchanged values marked = mode 11, small steps as bytes = mode 12) whenever it applies
  N     no byte forms in the fast profile (-DFDL4_FAST_NOBYTES): the delta coder alone, as in version 0.2.9
  T<p>  a byte form only if it is at most p % larger than what the delta coder writes (-DFDL4_FAST_TOL=p)
  P     a byte form only if it is smaller, or the delta coder fell back to rANS for this block (-DFDL4_FAST_PICK)
Reference points from the shipped build: the compact profile, and profile "auto" for three storage speeds."""
import ctypes, json, mmap, os, struct, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get("WORK", "/mnt/work")
SRC = os.path.join(HERE, "pkg", "src_c", "fdl4.c")
VARIANTS = [("S", []), ("N", ["-DFDL4_FAST_NOBYTES"]), ("T3", ["-DFDL4_FAST_TOL=3"]), ("T10", ["-DFDL4_FAST_TOL=10"]),
            ("T25", ["-DFDL4_FAST_TOL=25"]), ("T50", ["-DFDL4_FAST_TOL=50"]), ("P", ["-DFDL4_FAST_PICK"])]
PAIRS = [   # fine-tune, base; the first three are the pairs of rounds 50 / 52 / 53, the next two are from round 45
    ("trantam31/smollm2-360m-e2-pilot-lr1e-5", "HuggingFaceTB/SmolLM2-360M"),
    ("ShadyAdham0/smol-sft-test", "HuggingFaceTB/SmolLM2-360M"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-360M"),
    ("numind/NuExtract-1.5-tiny", "Qwen/Qwen2.5-0.5B"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B"),
]


def build():
    libs = {}
    for tag, flags in VARIANTS:
        so = os.path.join(W, "lib_%s.so" % tag)
        r = subprocess.run(["clang", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", "-fvisibility=hidden"] + flags + ["-o", so, SRC], capture_output=True, text=True)
        if r.returncode: print("build %s FAILED: %s" % (tag, r.stderr[-300:])); continue
        L = ctypes.CDLL(so); L.fdl4_bound.restype = ctypes.c_size_t; L.fdl4_bound.argtypes = [ctypes.c_int, ctypes.c_size_t]
        L.fdl4_encode3.restype = ctypes.c_size_t; L.fdl4_encode3.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_double]
        L.fdl4_decode2.restype = ctypes.c_int; L.fdl4_decode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libs[tag] = L
    return libs


def st_tensors(path):
    """name -> (dtype, uint16 / uint32 view) of a safetensors file, memory-mapped"""
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); out = {}
    for k, v in hdr.items():
        if k == "__metadata__" or v["dtype"] not in ("BF16", "F16", "F32"): continue
        a, b = v["data_offsets"]; out[k] = (v["dtype"], np.frombuffer(mm, np.uint32 if v["dtype"] == "F32" else np.uint16, (b - a) // (4 if v["dtype"] == "F32" else 2), 8 + n + a))
    return out


def as_bf16(dt, u):
    """as served: 16-bit, bfloat16 (float32 rounded to nearest, ties to even, by the package's own conversion)"""
    import mlcodec
    if dt == "BF16": return np.ascontiguousarray(u)
    return mlcodec._cast_bits(np.ascontiguousarray(u), "float32" if dt == "F32" else "float16", "bfloat16")


def fetch(repo):
    p = os.path.join(W, repo.replace("/", "__") + ".st")
    if not os.path.exists(p):
        r = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://huggingface.co/%s/resolve/main/model.safetensors" % repo])
        if r.returncode: print("DOWNLOAD FAILED %s" % repo, flush=True); return None
    return p


def measure(libs, ft, base):
    S = libs["S"]; pf, pb = fetch(ft), fetch(base)
    if not pf or not pb: return
    tf, tb = st_tensors(pf), st_tensors(pb); xs = []; ys = []; skipped = 0
    for k, (dt, u) in tf.items():
        if k not in tb or tb[k][1].size != u.size or u.size == 0: skipped += u.size; continue
        xs.append(as_bf16(dt, u)); ys.append(as_bf16(*tb[k]))
    raw = sum(x.nbytes for x in xs); nval = raw // 2
    same = sum(int(np.count_nonzero(x == y)) for x, y in zip(xs, ys)); one = sum(int(np.count_nonzero(np.abs(x.astype(np.int32) - y.astype(np.int32)) <= 1)) for x, y in zip(xs, ys))
    print("\n== %s against %s: %d tensors, %.0f MB as bfloat16 | values equal to the base %.1f %%, within one step %.1f %% (bit patterns) | %d values in tensors without a partner left out"
          % (ft, base, len(xs), raw / 1e6, 100.0 * same / nval, 100.0 * one / nval, skipped), flush=True)
    rows = {}
    def run(tag, L, level, kb, label):
        tot = 0; te = {1: 0.0, 4: 0.0}; td = {1: 0.0, 4: 0.0}
        for x, y in zip(xs, ys):
            n = x.size; cap = L.fdl4_bound(16, n); out = np.empty(cap, np.uint8); back = np.empty_like(x)
            for th in (1, 4):
                best = 1e9
                for _ in range(2):
                    t = time.perf_counter(); ln = L.fdl4_encode3(16, x.ctypes.data, y.ctypes.data, n, out.ctypes.data, cap, th, level, kb); best = min(best, time.perf_counter() - t)
                assert ln, "encode failed"; te[th] += best; best = 1e9
                for _ in range(3):                                   # decoded by the SHIPPED build: the variants change the encoder's choice only
                    t = time.perf_counter(); rc = S.fdl4_decode2(16, out.ctypes.data, ln, y.ctypes.data, back.ctypes.data, n, th); best = min(best, time.perf_counter() - t)
                assert rc == 0 and back.tobytes() == x.tobytes(), "round trip failed (%s)" % tag
                td[th] += best
            tot += ln
        rows[tag] = (tot, te, td); mb = raw / 1e6
        print("  %-34s %.4f of raw (%7.2f MB) | one thread: encode %5.0f, decode %5.0f MB/s | 4 threads: encode %5.0f, decode %5.0f MB/s"
              % (label, tot / raw, tot / 1e6, mb / te[1], mb / td[1], mb / te[4], mb / td[4]), flush=True)
    names = {"S": "fast, shipped rule", "N": "fast, no byte forms (as 0.2.9)", "T3": "fast, byte form if <= +3 %", "T10": "fast, byte form if <= +10 %",
             "T25": "fast, byte form if <= +25 %", "T50": "fast, byte form if <= +50 %", "P": "fast, byte form if smaller or rANS"}
    for tag, _ in VARIANTS:
        if tag in libs: run(tag, libs[tag], 0, 0.0, names[tag])
    run("C", S, 1, 0.0, "compact (shipped)")
    for mbps in (20, 200, 1000): run("A%d" % mbps, S, 0, 1e9 / (mbps * 1e6), "auto for %d MB/s storage, 1 thread" % mbps)
    if "N" in rows:
        (bs, _, ds), (bn, _, dn) = rows["S"], rows["N"]
        for th in (1, 4):
            gain = dn[th] - ds[th]; extra = bs - bn
            if extra <= 0: print("  M1112 %s, %d thread(s): the shipped rule is not larger than no byte forms (%+.2f MB), decode %.2fx" % (ft, th, extra / 1e6, dn[th] / ds[th]))
            elif gain <= 0: print("  M1112 %s, %d thread(s): the shipped rule is %.2f MB larger and NOT faster to decode (%.2fx): a loss" % (ft, th, extra / 1e6, dn[th] / ds[th]))
            else: print("  M1112 %s, %d thread(s): shipped is %+.1f %% in size (%+.2f points of raw) and decodes %.2fx faster; it loads sooner from any storage faster than %.0f MB/s"
                        % (ft, th, 100.0 * extra / bn, 100.0 * extra / raw, dn[th] / ds[th], extra / 1e6 / gain))
    sys.stdout.flush()
    del xs, ys, tf, tb
    for q in ([pf] if base in [b for _, b in PAIRS[PAIRS.index((ft, base)) + 1:]] else [pf, pb]):
        try: os.remove(q)
        except OSError: pass


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, "pkg"))
    cpu = subprocess.run("lscpu | grep -m1 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip()
    libs = build(); print("built: %s | %s | %d cpus | %s" % (sorted(libs), cpu, os.cpu_count(), subprocess.run(["clang", "--version"], capture_output=True, text=True).stdout.splitlines()[0]), flush=True)
    for ft, base in PAIRS:
        try: measure(libs, ft, base)
        except Exception as e: print("  %s failed: %r" % (ft, repr(e)[:300]), flush=True)
    print("ALL DONE")
