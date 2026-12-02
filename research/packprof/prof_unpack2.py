import cProfile, io, os, pstats, shutil, sys, tempfile, time
import numpy as np, gguf
from gguf.constants import GGMLQuantizationType as T
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
from mlcodec import gguf_repo as G, _ggufq as GQ
rng = np.random.default_rng(1); d = tempfile.mkdtemp(dir="C:/tmp/ckpt-pub/packprof")
try:
    def write(path, tensors):
        w = gguf.GGUFWriter(path, "llama"); w.add_name("fake")
        for name, arr, ty, shape in tensors:
            if ty is None: w.add_tensor(name, arr)
            else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(shape[0], -1), raw_dtype=T[ty])
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    def near(ref, ty, noise):
        bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb; blk = rng.integers(0, 256, (n, bs), dtype=np.uint8)
        blk[:, 0:4] = np.frombuffer(np.float16([0.01, 0.005] * n).tobytes(), np.uint8).reshape(n, 4)
        q = G.predict(blk, ref.reshape(n, wpb), ty).astype(np.int32); q += (rng.random(q.shape) < noise) * rng.choice([-1, 1], q.shape)
        blk[:, cs] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty); return blk.reshape(-1)
    rows, cols, nt = 2048, 4096, 24
    ws = [(rng.standard_normal((rows, cols)) * 0.02).astype(np.float16) for _ in range(nt)]
    f16 = os.path.join(d, "m-f16.gguf"); write(f16, [("t%d.weight" % i, w, None, None) for i, w in enumerate(ws)])
    q = os.path.join(d, "m-Q4_K.gguf"); write(q, [("t%d.weight" % i, near(w.astype(np.float32).reshape(-1), "Q4_K", 0.02), "Q4_K", (rows, cols)) for i, w in enumerate(ws)])
    raw = os.path.getsize(q); box = os.path.join(d, "b.fdlg"); G.pack([q], box, log=lambda s: None, external=[f16], laws="fast"); out = os.path.join(d, "rb")
    G.unpack(box, out, log=lambda s: None, external=[f16]); shutil.rmtree(out)
    pr = cProfile.Profile(); t = time.perf_counter(); pr.enable(); G.unpack(box, out, log=lambda s: None, external=[f16]); pr.disable(); dt = time.perf_counter() - t
    print("laws=fast rebuild %.0f MB in %.2f s = %.0f MB/s" % (raw / 1e6, dt, raw / 1e6 / dt))
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(16)
    for l in s.getvalue().splitlines():
        l = l.strip()
        if l and l[0].isdigit():
            p = l.split(None, 5); print("   %6s s  %s" % (p[1], p[5][-100:]))
finally:
    shutil.rmtree(d, ignore_errors=True)
