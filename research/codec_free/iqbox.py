"""the real fixtures through the whole container: a GGUF file with the float tensors, one with the quantised blocks,
pack -> size of the quant file as a share of itself, law coding chosen, unpack -> byte-identical, speed.
usage: iqbox.py <fixture.npz> ..."""
import os, sys, tempfile, time
import numpy as np, gguf
from gguf.constants import GGMLQuantizationType as T
from mlcodec import gguf_repo as G
for fx in sys.argv[1:]:
    z = np.load(fx); ty = str(z["ty"]); bs = G.BLOCK[ty][0]
    with tempfile.TemporaryDirectory() as d:
        def write(path, tensors):
            w = gguf.GGUFWriter(path, "llama"); w.add_name("fx")
            for name, arr, t in tensors:
                if t is None: w.add_tensor(name, arr)
                else: w.add_tensor(name, np.ascontiguousarray(arr).reshape(arr.shape[0], -1), raw_dtype=T[t])
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        f = os.path.join(d, "fx-f32.gguf"); q = os.path.join(d, "fx-q.gguf"); n = len(z["names"])
        write(f, [("t%d.weight" % k, z["x%d" % k], None) for k in range(n)]); write(q, [("t%d.weight" % k, z["b%d" % k], ty) for k in range(n)])
        box = os.path.join(d, "b.fdlg"); t0 = time.perf_counter(); r = G.pack([q], box, log=lambda s: None, external=[f]); tp = time.perf_counter() - t0
        with open(box, "rb") as fh: man = G._manifest(fh)
        segs = [s for x in man["files"] for s in x["segs"] if s.get("cb")]; x = r["files"][-1]; sz = os.path.getsize(q)
        out = os.path.join(d, "o"); t0 = time.perf_counter(); G.unpack(box, out, external=[f], log=lambda s: None); tu = time.perf_counter() - t0
        same = open(q, "rb").read() == open(os.path.join(out, "fx-q.gguf"), "rb").read()
        print("IQBOX %s: %.1f MB -> %.2f %% | %s | law coding %s, c = %s | byte-identical %s | pack %.0f MB/s, rebuild %.0f MB/s"
              % (ty, sz / 1e6, x["pct"], ", ".join("%s %.2f" % kv for kv in x["parts"].items() if not kv[0].startswith("_")), sorted({s.get("lawp") for s in segs}), ", ".join("%.5f" % s["lk"] for s in segs if "lk" in s), same, sz / 1e6 / tp, sz / 1e6 / tu), flush=True)
