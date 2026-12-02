"""wall-clock per stage of pack against a reference (wrappers around the stage functions; stages nest: _ref_values includes dequant)"""
import collections, os, sys, tempfile, time
import numpy as np, gguf
from gguf.constants import GGMLQuantizationType as T
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
from mlcodec import gguf_repo as G, _ggufq as GQ
import zstandard as zs
exec(open("C:/tmp/ckpt-pub/packprof/prof_pack.py", encoding="utf-8").read().split("rows, cols, nt")[0].split("rng = np.random")[1].join(["rng = np.random", ""]) if False else "")
rng = np.random.default_rng(1); d = tempfile.mkdtemp(dir="C:/tmp/ckpt-pub/packprof")
def write(path, tensors):
    w = gguf.GGUFWriter(path, "llama"); w.add_name("fake")
    for name, arr, ty, shape in tensors:
        if ty is None: w.add_tensor(name, arr)
        else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(shape[0], -1), raw_dtype=T[ty])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
def near(ref, ty, noise):
    bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb; blk = rng.integers(0, 256, (n, bs), dtype=np.uint8)
    if ty in ("Q4_K", "Q5_K"): blk[:, 0:4] = np.frombuffer(np.float16([0.01, 0.005] * n).tobytes(), np.uint8).reshape(n, 4)
    if ty == "Q6_K": blk[:, 208:210] = np.frombuffer(np.float16([0.003] * n).tobytes(), np.uint8).reshape(n, 2)
    q = G.predict(blk, ref.reshape(n, wpb), ty).astype(np.int32); q += (rng.random(q.shape) < noise) * rng.choice([-1, 1], q.shape)
    blk[:, cs] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty); return blk.reshape(-1)
rows, cols, nt = 2048, 4096, 8
ws = [(rng.standard_normal((rows, cols)) * 0.02).astype(np.float16) for _ in range(nt)]
f16 = os.path.join(d, "m-f16.gguf"); write(f16, [("t%d.weight" % i, w, None, None) for i, w in enumerate(ws)])
q8 = os.path.join(d, "x-Q8_0.gguf"); write(q8, [("t%d.weight" % i, gguf.quants.quantize(w.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)) for i, w in enumerate(ws)])
q6 = os.path.join(d, "m-Q6_K.gguf"); write(q6, [("t%d.weight" % i, near(w.astype(np.float32).reshape(-1), "Q6_K", 0.02), "Q6_K", (rows, cols)) for i, w in enumerate(ws)])
q4 = os.path.join(d, "m-Q4_K.gguf"); write(q4, [("t%d.weight" % i, near(w.astype(np.float32).reshape(-1), "Q4_K", 0.02), "Q4_K", (rows, cols)) for i, w in enumerate(ws)])
TT = collections.Counter()
def wrap(mod, name, label):
    f = getattr(mod, name)
    def w(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); TT[label] += time.perf_counter() - t; return r
    setattr(mod, name, w)
for mod, name, label in ((GQ, "encode", "codes: predict + residual (C)"), (GQ, "lawpred", "law: scale search (C)"), (GQ, "lawget", "law: read"), (GQ, "dequant", "reference: dequantise (C)"), (G, "_lawfull", "law: full prediction (incl. C)"),
                         (G, "_f16_to_f32", "reference: f16 -> f32"), (G, "_sha", "sha256 of tensors"), (G, "_code_quant", "TOTAL of the quant coder")): wrap(mod, name, label)
class ZC:
    def __init__(s, *a, **k): s.z = zs.ZstdCompressor(*a, **k)
    def compress(s, b):
        t = time.perf_counter(); r = s.z.compress(b); TT["zstd of residuals and laws"] += time.perf_counter() - t; return r
import types
fake = types.SimpleNamespace(**{k: getattr(zs, k) for k in dir(zs) if not k.startswith("__")}); fake.ZstdCompressor = ZC; sys.modules["zstandard"] = fake
for label, files, ext in (("Q6_K against an outside Q8_0", [q6], [q8]), ("Q4_K against an outside Q8_0", [q4], [q8]), ("Q4_K against an outside F16", [q4], [f16])):
    TT.clear(); raw = sum(os.path.getsize(p) for p in files); box = os.path.join(d, "b.fdlg"); t = time.perf_counter(); G.pack(files, box, log=lambda s: None, external=ext); dt = time.perf_counter() - t
    print("%-30s %6.1f MB in %5.2f s = %5.1f MB/s" % (label, raw / 1e6, dt, raw / 1e6 / dt))
    for k, v in TT.most_common(): print("      %5.2f s %5.1f %%  %s" % (v, 100 * v / dt, k))
