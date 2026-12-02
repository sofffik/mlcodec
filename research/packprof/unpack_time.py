"""pack and unpack time against a reference on fake files of realistic size (best of 3)"""
import os, sys, tempfile, time, shutil
import numpy as np, gguf
from gguf.constants import GGMLQuantizationType as T
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
from mlcodec import gguf_repo as G
rng = np.random.default_rng(1); d = tempfile.mkdtemp(dir="C:/tmp/ckpt-pub/packprof")
def write(path, tensors):
    w = gguf.GGUFWriter(path, "llama"); w.add_name("fake")
    for name, arr, ty, shape in tensors:
        if ty is None: w.add_tensor(name, arr)
        else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(shape[0], -1), raw_dtype=T[ty])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
def near(ref, ty, noise, good):
    """blocks whose law is what the search itself gives for a share `good` of the blocks (so the head is predicted there), random elsewhere"""
    from mlcodec import _ggufq as GQ
    bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb; blk = rng.integers(0, 256, (n, bs), dtype=np.uint8)
    if ty in ("Q4_K", "Q5_K"): blk[:, 0:4] = np.frombuffer(np.float16([0.01, 0.005] * n).tobytes(), np.uint8).reshape(n, 4)
    if ty == "Q6_K": blk[:, 208:210] = np.frombuffer(np.float16([0.003] * n).tobytes(), np.uint8).reshape(n, 2)
    pr = GQ.lawpred(ty, ref.reshape(n, wpb)); own = blk.copy(); GQ.lawput(ty, own, pr); m = rng.random(n) < good; blk[m] = own[m]
    q = G.predict(blk, ref.reshape(n, wpb), ty).astype(np.int32); q += (rng.random(q.shape) < noise) * rng.choice([-1, 1], q.shape)
    blk[:, cs] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty); return blk.reshape(-1)
rows, cols, nt = 2048, 4096, 8
ws = [(rng.standard_normal((rows, cols)) * 0.02).astype(np.float16) for _ in range(nt)]
f16 = os.path.join(d, "m-f16.gguf"); write(f16, [("t%d.weight" % i, w, None, None) for i, w in enumerate(ws)])
import itertools
for (ty, good), laws in itertools.product((("Q4_K", 0.7), ("Q6_K", 0.7)), ("predict", "fast")):
    q = os.path.join(d, "m-%s-%d.gguf" % (ty, int(good * 100))); write(q, [("t%d.weight" % i, near(w.astype(np.float32).reshape(-1), ty, 0.02, good), ty, (rows, cols)) for i, w in enumerate(ws)])
    raw = os.path.getsize(q); box = os.path.join(d, "b.fdlg"); tp = tu = 9e9
    for _ in range(3):
        t = time.perf_counter(); G.pack([q], box, log=lambda s: None, external=[f16], laws=laws); tp = min(tp, time.perf_counter() - t)
        out = os.path.join(d, "rb"); t = time.perf_counter(); G.unpack(box, out, log=lambda s: None, external=[f16]); tu = min(tu, time.perf_counter() - t)
        assert open(q, "rb").read() == open(os.path.join(out, os.path.basename(q)), "rb").read(); shutil.rmtree(out)
    print("%s against an outside F16, laws=%-7s head predictable in %3.0f %% of blocks: %5.1f MB, container %5.2f %% | pack %5.1f MB/s | unpack %5.1f MB/s" % (ty, laws, 100 * good, raw / 1e6, 100.0 * os.path.getsize(box) / raw, raw / 1e6 / tp, raw / 1e6 / tu))
