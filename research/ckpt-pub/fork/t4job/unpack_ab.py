"""v4 vs v5 unpack on the same seat-only quant file, interleaved, to disk and to RAM (run 7, PREDICTION_gguf7.md item 4)"""
import os, sys, time, shutil
import numpy as np
import gguf, mlcodec
from gguf.constants import GGMLQuantizationType as T
shutil.copy("/content/gguf_repo_v4.py", os.path.join(os.path.dirname(mlcodec.__file__), "_tmp_v4.py"))
from mlcodec import gguf_repo as V5, _tmp_v4 as V4
OUT = "/content/out/unpack_ab.txt"
def say(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
rng = np.random.default_rng(0); d = "/content/work/ab"; os.makedirs(d, exist_ok=True); p = os.path.join(d, "m-Q4_K.gguf")
w = gguf.GGUFWriter(p, "llama"); w.add_name("fake")
for i in range(16):
    w.add_tensor("t%d.weight" % i, rng.integers(0, 256, (4096, 144 * 216), dtype=np.uint8), raw_dtype=T.Q4_K)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
mb = os.path.getsize(p) / 1e6; boxes = {}
for nm, V in (("v4", V4), ("v5", V5)):
    boxes[nm] = os.path.join(d, nm + ".box"); t = time.time(); V.pack([p], boxes[nm], log=lambda s: None)
    say("%s pack %.0f MB in %.1f s" % (nm, mb, time.time() - t))
for where in ("/content/work/ab", "/dev/shm/ab"):
    ts = {"v4": [], "v5": []}
    for r in range(4):
        for nm, V in ((("v5", V5), ("v4", V4)) if r % 2 else (("v4", V4), ("v5", V5))):
            o = os.path.join(where, "%s_%d" % (nm, r)); t = time.time(); V.unpack(boxes[nm], o, log=lambda s: None)
            ts[nm].append(time.time() - t); shutil.rmtree(o)
    for nm in ts:
        say("%s -> %s: %s s | best %.0f MB/s, median %.0f MB/s" % (nm, where, " ".join("%.1f" % x for x in ts[nm]), mb / min(ts[nm]), mb / sorted(ts[nm])[1]))
shutil.rmtree(d); shutil.rmtree("/dev/shm/ab", ignore_errors=True); say("UNPACK_AB DONE")
