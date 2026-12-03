"""Prior-art check asked for before any ERA5 claim: pcodec in Auto and with its FloatMult and Dict modes FORCED, on the
same arrays as our rule coder. FloatMult is given OUR recovered step (the fairest form: pcodec with the answer).
Sizes only (they do not depend on the machine); speed is measured on the runner by rules_job.py.
usage: python pcodec_modes_local.py sao <sao file> | era5 <folder of chunks>"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules
from pcodec import ChunkConfig, ModeSpec, DeltaSpec, standalone


def pco(v, mode=None, level=8, delta=None):
    kw = {"compression_level": level}
    if mode is not None: kw["mode_spec"] = mode
    if delta is not None: kw["delta_spec"] = delta
    blob = standalone.simple_compress(np.ascontiguousarray(v), ChunkConfig(**kw))
    assert standalone.simple_decompress(blob).tobytes() == np.ascontiguousarray(v).tobytes()
    return len(blob)


def row(name, v, shape=None):
    v = np.ascontiguousarray(v); N = v.size; r = rules.detect(v); out = {}
    out["ours"] = len(rules.encode(v.reshape(shape) if shape else v))
    out["pcodec auto"] = pco(v); out["pcodec auto, level 12"] = pco(v, level=12)
    out["pcodec dict"] = pco(v, ModeSpec.try_dict())
    if r is not None:
        out["pcodec float-mult, our step"] = pco(v, ModeSpec.try_float_mult(r["step"]))
        out["pcodec float-mult, our step, level 12"] = pco(v, ModeSpec.try_float_mult(r["step"]), level=12)
        n = r["n"]; out["pcodec on OUR whole numbers (+ our correction)"] = pco(n.astype(np.int64)) + (len(rules.encode(v.reshape(shape) if shape else v)) - len(rules._code(n, 1, None, shape[-1] if shape else 0)[1]) if True else 0)
    best = min((x, k) for k, x in out.items() if k != "ours")
    print("%-28s %s | best pcodec: %s -> ours %+.1f %%" % (name, " | ".join("%s %.2f" % (k, 8 * x / N) for k, x in out.items()), best[1], 100 * (out["ours"] / best[0] - 1)), flush=True)
    return out


if sys.argv[1] == "sao":
    b = open(sys.argv[2], "rb").read(); dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")]); r = np.frombuffer(b[28:], dt)
    print("Silesia sao, bits a record per column")
    for f in ("ra", "dec", "pra", "pdec"): row(f, r[f])
else:
    import numcodecs
    print("ARCO-ERA5 surface fields, bits a value")
    for f in sorted(x for x in os.listdir(sys.argv[2]) if x.endswith(".1000000") and ".L" not in x):
        v = np.frombuffer(numcodecs.Blosc().decode(open(os.path.join(sys.argv[2], f), "rb").read()), "<f4")
        row(f.split(".")[0], v, (721, 1440))
