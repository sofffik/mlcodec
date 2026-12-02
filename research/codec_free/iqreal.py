"""the C codebook coder on the real fixtures: dequantisation equals gguf-py's, encode -> decode is byte-identical,
the measured cost in bits a weight (signs and ranks through the integer coder, law bytes through zstd), and the speed.
usage: iqreal.py <fixture.npz> [threads]"""
import sys, time
import numpy as np, zstandard
from mlcodec import _ggufq as C, ints
from gguf import quants as Q
from gguf.constants import GGMLQuantizationType as T
z = np.load(sys.argv[1]); ty = str(z["ty"]); th = int(sys.argv[2]) if len(sys.argv) > 2 else 4
cty = "IQ3_S+" if ty == "IQ3_S" else ty; bs, wpb, nc = C.info(cty); zc = zstandard.ZstdCompressor(level=19)
LAW = {"IQ2_XXS": [0, 1] + [2 + 8 * s + 7 for s in range(8)], "IQ3_XXS": [0, 1] + [66 + 4 * s + 3 for s in range(8)], "IQ2_XS": [0, 1] + list(range(66, 74)),
       "IQ2_S": [0, 1] + list(range(74, 82)), "IQ3_S": [0, 1] + list(range(106, 110))}[ty]
tot = np.zeros(6)
for k in range(len(z["names"])):
    blk = np.ascontiguousarray(z["b%d" % k]); x = np.ascontiguousarray(z["x%d" % k]); n = blk.shape[0]
    ok_d = np.array_equal(C.dequant(cty, blk), Q.dequantize(blk.reshape(-1), T[ty]).reshape(n, 256).astype(np.float32))
    t0 = time.perf_counter(); res, zeros = C.encode(cty, blk, x, th); te = time.perf_counter() - t0
    out = np.zeros_like(blk); law = blk[:, LAW].copy()
    if ty in ("IQ2_XXS", "IQ3_XXS"): law[:, 2:] &= 0xF0
    out[:, LAW] = law
    t0 = time.perf_counter(); C.decode(cty, out, x, res, th); td = time.perf_counter() - t0
    nsg = nc - 256 // (8 if ty.startswith("IQ2") else 4); sg = res[:, :nsg].astype(np.uint8); ix = res[:, nsg:]; ixa = ix.astype(np.uint8) if ix.max() < 256 else ix.astype(np.uint16)
    bsg = min(len(ints.encode(np.ascontiguousarray(sg).reshape(-1), stride=0, threads=1, copy=False)), len(zc.compress(sg.tobytes())))
    bix = min(len(ints.encode(np.ascontiguousarray(ixa).reshape(-1), stride=0, threads=1, copy=False)), len(zc.compress(ixa.tobytes())))
    blaw = len(zc.compress(law.tobytes())); K = 32 if ty.startswith("IQ2") else 16
    print("%s %-22s dequant == gguf %s | byte-identical %s | signs %.1f %% zero, rank 0 %.1f %%, escapes %.2f %% | bits a weight: signs %.3f + ranks %.3f + law %.3f = %.3f of %.3f (%.1f %%) | encode %.0f, decode %.0f MB/s of quant bytes (%d threads)"
          % (ty, str(z["names"][k])[:22], ok_d, np.array_equal(out, blk), 100 * (sg == 0).mean(), 100 * (ix == 0).mean(), 100 * (ix >= K).mean(), 8 * bsg / (n * 256), 8 * bix / (n * 256), 8 * blaw / (n * 256),
             8 * (bsg + bix + blaw) / (n * 256), bs * 8 / 256, 100 * (bsg + bix + blaw) / (n * bs), n * bs / 1e6 / te, n * bs / 1e6 / td, th), flush=True)
    tot += [bsg, bix, blaw, n * bs, te, td]
print("IQREAL %s: %.1f %% of the type's size (signs %.1f + ranks %.1f + law %.1f) | encode %.0f MB/s, decode %.0f MB/s" % (ty, 100 * tot[:3].sum() / tot[3], 100 * tot[0] / tot[3], 100 * tot[1] / tot[3], 100 * tot[2] / tot[3], tot[3] / 1e6 / tot[4], tot[3] / 1e6 / tot[5]))
