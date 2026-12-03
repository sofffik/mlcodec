"""Raw numbers for two claims of the documents that had no result file (docs/DISCREPANCIES.md item 1.9):
  - the block checksum's speed ("about 18 GB/s on one laptop core", CHANGELOG 0.2.x);
  - tied tensors stored once ("a bf16 2048x256 tied pair writes 2.78 MB where two coded copies would be 5.56", STATUS).
usage: python research/finish/claims_job.py        (prints result lines; sizes are the same on every machine)"""
import ctypes, os, platform, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import mlcodec
from mlcodec import torch_ckpt as tc

def cpu():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"): return l.split(":", 1)[1].strip()
    except OSError: pass
    return platform.processor() or platform.machine()

def checksum():
    L = mlcodec._lib; L.fdl4_hash64.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; L.fdl4_hash64.restype = ctypes.c_uint64
    for mb in (1, 4, 256):                                    # one codec block of float16 / float32 (2^20 values), then a buffer larger than the caches
        a = np.random.default_rng(1).integers(0, 256, mb << 20, dtype=np.uint8); reps = max(3, 2048 // mb); best = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(reps): h = L.fdl4_hash64(a.ctypes.data, a.size)
            best = min(best, (time.perf_counter() - t0) / reps)
        print("CLAIM checksum fdl4_hash64, one thread, %3d MB buffer: %.1f GB/s (best of 5; digest %016x)" % (mb, a.size / best / 1e9, h))

def _b(x):
    if isinstance(x, np.ndarray): return x.tobytes()
    import torch
    return (x.view(torch.int16) if x.dtype == torch.bfloat16 else x).numpy().tobytes()

def tied():
    r = np.random.default_rng(3)
    for shape, kind in (((2048, 256), "bfloat16"), ((2048, 256), "float32"), ((8192, 256), "bfloat16"), ((4096, 256), "float32")):
        w32 = (r.standard_normal(shape) * 0.02).astype(np.float32)
        w = mlcodec.as_bf16((w32.view(np.uint32) >> 16).astype(np.uint16).view(np.int16).reshape(shape)) if kind == "bfloat16" else w32
        w2 = w.copy() if kind == "float32" else mlcodec.as_bf16(np.asarray(w).view(np.int16).copy())
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "tied.fdlc"); b = os.path.join(d, "two.fdlc")
            tc.torch_save(a, {"model": {"embed.weight": w, "lm_head.weight": w}})
            tc.torch_save(b, {"model": {"embed.weight": w, "lm_head.weight": w2}})
            back = tc.torch_load(a); ok = all(_b(back["model"][n]) == np.asarray(w).tobytes() for n in ("embed.weight", "lm_head.weight"))
            print("CLAIM tied pair %s %dx%d (raw %.2f MB a copy): one tensor under two names %.3f MB | the same values in separate memory %.3f MB | read back exactly: %s"
                  % (kind, shape[0], shape[1], np.asarray(w).nbytes / 1e6, os.path.getsize(a) / 1e6, os.path.getsize(b) / 1e6, ok))

if __name__ == "__main__":
    print("=== claims | mlcodec %s | %s | %s | %d cpus" % (mlcodec.__version__, platform.system() + " " + platform.machine(), cpu(), os.cpu_count()))
    checksum(); tied()
