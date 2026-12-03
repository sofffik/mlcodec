"""where does the time of a codebook tensor go in pack / unpack? the fixture tiled to ~32 tensors. usage: iqprof.py <fixture.npz>"""
import cProfile, os, pstats, sys, tempfile, time
import numpy as np, gguf
from gguf.constants import GGMLQuantizationType as T
from mlcodec import gguf_repo as G
z = np.load(sys.argv[1]); ty = str(z["ty"]); reps = 8
with tempfile.TemporaryDirectory() as d:
    def write(path, tensors):
        w = gguf.GGUFWriter(path, "llama"); w.add_name("fx")
        for name, arr, t in tensors:
            if t is None: w.add_tensor(name, arr)
            else: w.add_tensor(name, np.ascontiguousarray(arr).reshape(arr.shape[0], -1), raw_dtype=T[t])
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    f = os.path.join(d, "fx-f32.gguf"); q = os.path.join(d, "fx-q.gguf"); n = len(z["names"])
    write(f, [("t%d_%d.weight" % (k, r), np.roll(z["x%d" % k], r, axis=0), None) for k in range(n) for r in range(reps)])
    write(q, [("t%d_%d.weight" % (k, r), np.roll(z["b%d" % k], r, axis=0), ty) for k in range(n) for r in range(reps)])
    box = os.path.join(d, "b.fdlg"); sz = os.path.getsize(q); out = os.path.join(d, "o")
    t0 = time.perf_counter(); r = G.pack([q, f], box, log=lambda s: None); tp = time.perf_counter() - t0
    t0 = time.perf_counter(); G.unpack(box, out, ["fx-q.gguf"], log=lambda s: None); tu = time.perf_counter() - t0
    x = [y for y in r["files"] if y["file"] == "fx-q.gguf"][0]
    print("IQPROF %s: quant file %.0f MB -> %.2f %% | pack of both files %.1f s, quant file alone %.1f s = %.0f MB/s | rebuild of the quant file %.1f s = %.0f MB/s" % (ty, sz / 1e6, x["pct"], tp, x["sec"], sz / 1e6 / x["sec"], tu, sz / 1e6 / tu))
    pr = cProfile.Profile(); pr.enable(); G.unpack(box, os.path.join(d, "o2"), ["fx-q.gguf"], log=lambda s: None); pr.disable()
    st = pstats.Stats(pr); st.sort_stats("tottime"); import io; s = io.StringIO(); st.stream = s; st.print_stats(9); print("\n".join(l[:150] for l in s.getvalue().splitlines() if "ncalls" in l or l.strip()[:1].isdigit()))
