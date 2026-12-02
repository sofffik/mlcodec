"""wall-clock per stage of the REBUILD of a K-quant against an outside float file, laws='predict' and laws='fast'"""
import collections, os, shutil, sys, tempfile, time, hashlib
import numpy as np, gguf
from gguf.constants import GGMLQuantizationType as T
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
from mlcodec import gguf_repo as G, _ggufq as GQ, ints as I
rng = np.random.default_rng(1); d = tempfile.mkdtemp(dir="C:/tmp/ckpt-pub/packprof")
try:
    def write(path, tensors):
        w = gguf.GGUFWriter(path, "llama"); w.add_name("fake")
        for name, arr, ty, shape in tensors:
            if ty is None: w.add_tensor(name, arr)
            else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(shape[0], -1), raw_dtype=T[ty])
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    def near(ref, ty, noise, good):
        bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb; blk = rng.integers(0, 256, (n, bs), dtype=np.uint8)
        if ty in ("Q4_K", "Q5_K"): blk[:, 0:4] = np.frombuffer(np.float16([0.01, 0.005] * n).tobytes(), np.uint8).reshape(n, 4)
        if ty == "Q6_K": blk[:, 208:210] = np.frombuffer(np.float16([0.003] * n).tobytes(), np.uint8).reshape(n, 2)
        pr = GQ.lawpred(ty, ref.reshape(n, wpb)); own = blk.copy(); GQ.lawput(ty, own, pr); m = rng.random(n) < good; blk[m] = own[m]
        q = G.predict(blk, ref.reshape(n, wpb), ty).astype(np.int32); q += (rng.random(q.shape) < noise) * rng.choice([-1, 1], q.shape)
        blk[:, cs] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty); return blk.reshape(-1)
    rows, cols, nt = 2048, 4096, 12
    ws = [(rng.standard_normal((rows, cols)) * 0.02).astype(np.float16) for _ in range(nt)]
    f16 = os.path.join(d, "m-f16.gguf"); write(f16, [("t%d.weight" % i, w, None, None) for i, w in enumerate(ws)])
    q = os.path.join(d, "m-Q4_K.gguf"); write(q, [("t%d.weight" % i, near(w.astype(np.float32).reshape(-1), "Q4_K", 0.02, 0.7), "Q4_K", (rows, cols)) for i, w in enumerate(ws)])
    raw = os.path.getsize(q); TT = collections.Counter()
    def wrap(mod, name, label):
        f = getattr(mod, name)
        def w(*a, **k):
            t = time.perf_counter(); r = f(*a, **k); TT[label] += time.perf_counter() - t; return r
        setattr(mod, name, w)
    for mod, name, label in ((GQ, "decode", "codes: predict + add residual (C)"), (GQ, "lawpred", "law: prediction (C)"), (GQ, "lawcond_sm", "law: against the file's own d (C)"), (GQ, "lawput", "law: write"),
                             (GQ, "unzig", "residual: unfold (C)"), (G, "_f16_to_f32", "reference: f16 -> f32"), (G, "_sha_file", "sha256 of files"), (G, "_res_unpack", "residual streams: decode"), (I, "decode", "  of which the integer coder")): wrap(mod, name, label)
    for laws in ("predict", "fast"):
        box = os.path.join(d, "b.fdlg"); G.pack([q], box, log=lambda s: None, external=[f16], laws=laws); out = os.path.join(d, "rb")
        TT.clear(); t = time.perf_counter(); G.unpack(box, out, log=lambda s: None, external=[f16]); dt = time.perf_counter() - t; shutil.rmtree(out)
        print("laws=%-7s container %.2f %% | rebuild %.1f MB in %.2f s = %.1f MB/s of the quant (the float reference read is %.0f MB)" % (laws, 100.0 * os.path.getsize(box) / raw, raw / 1e6, dt, raw / 1e6 / dt, os.path.getsize(f16) / 1e6))
        for k, v in TT.most_common(): print("      %5.2f s %5.1f %%  %s" % (v, 100 * v / dt, k))
        print("      %5.2f s %5.1f %%  everything else (numpy, file writes, Python)" % (dt - sum(v for k, v in TT.items() if not k.startswith("  ")), 100 * (dt - sum(v for k, v in TT.items() if not k.startswith("  "))) / dt))
finally:
    shutil.rmtree(d, ignore_errors=True)
