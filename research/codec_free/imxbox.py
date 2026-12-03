"""the real K-type fixtures through the whole container, without and with the repository's importance matrix.
Tensors keep their real names and row length (first whole rows of the fixture). usage: imxbox.py <imatrix.dat> <fixture.npz> ..."""
import os, sys, tempfile, time
import numpy as np, gguf
from gguf.constants import GGMLQuantizationType as T
from mlcodec import gguf_repo as G
mp = sys.argv[1]
for fx in sys.argv[2:]:
    z = np.load(fx); ty = str(z["ty"]); bs = G.BLOCK[ty][0]
    with tempfile.TemporaryDirectory() as d:
        def write(path, tensors):
            w = gguf.GGUFWriter(path, "llama"); w.add_name("fx")
            for name, arr, t in tensors:
                if t is None: w.add_tensor(name, arr)
                else: w.add_tensor(name, arr, raw_dtype=T[t])
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        fl = []; qt = []
        for k in range(len(z["names"])):
            cols = int(z["cols"][k]); rows = z["x%d" % k].size // cols; nb = rows * cols // G.BLOCK[ty][1]
            fl.append((str(z["names"][k]), np.ascontiguousarray(z["x%d" % k].reshape(-1)[:rows * cols].reshape(rows, cols)), None))
            qt.append((str(z["names"][k]), np.ascontiguousarray(z["b%d" % k][:nb].reshape(rows, -1)), ty))
        f = os.path.join(d, "fx-f32.gguf"); q = os.path.join(d, "fx-q.gguf"); write(f, fl); write(q, qt); sz = os.path.getsize(q); res = []
        for label, kw in (("without the matrix", {}), ("with the repository's matrix", {"imatrix": mp})):
            box = os.path.join(d, "b.fdlg"); t0 = time.perf_counter(); r = G.pack([q], box, log=lambda s: None, external=[f], **kw); tp = time.perf_counter() - t0
            with open(box, "rb") as fh: man = G._manifest(fh)
            lp = sorted({s.get("lawp") for x in man["files"] for s in x["segs"] if s.get("k") == "q"}); x = r["files"][-1]
            out = os.path.join(d, "o" + str(len(res))); t0 = time.perf_counter(); G.unpack(box, out, external=[f], log=lambda s: None); tu = time.perf_counter() - t0
            same = open(q, "rb").read() == open(os.path.join(out, "fx-q.gguf"), "rb").read()
            res.append("%s: %.2f %% (%s; law exact %.1f %%, codes exact %.2f %%; law coding %s; byte-identical %s; pack %.0f, rebuild %.0f MB/s)"
                       % (label, x["pct"], ", ".join("%s %.2f" % kv for kv in x["parts"].items() if not kv[0].startswith("_") and kv[0] != "other"), 100 * x.get("law_zero", 0), 100 * x.get("residual_zero", 0), lp, same, sz / 1e6 / tp, sz / 1e6 / tu))
        print("IMXBOX %s %.1f MB | " % (ty, sz / 1e6) + " | ".join(res), flush=True)
