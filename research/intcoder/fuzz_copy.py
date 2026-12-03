"""every single damaged byte in a copy / rank stream: the decoder must refuse or return the exact values - never wrong values"""
import sys, numpy as np
import os
sys.path.insert(0, os.environ.get("MLCODEC_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # this checkout, not another one
import mlcodec.ints as I
rng = np.random.default_rng(3); tok = np.load("C:/tmp/ckpt-pub/intcoder/tok_local.npy")
for name, a in (("int64 tokens", tok[:150000].astype(np.int64)), ("int32 tokens", tok[500000:580000].astype(np.int32)), ("uint16 tokens", (tok[:60000] % 50000).astype(np.uint16))):
    blob = bytearray(I.encode(a)); kinds = {bytes(blob[i:i + 4]) for i in range(0, len(blob) - 4) if bytes(blob[i:i + 4]) in (b"FDLZ", b"FDLY", b"FDLR")}
    refused = exact = wrong = 0; N = 4000
    pos = np.concatenate((np.arange(0, min(200, len(blob))), rng.integers(0, len(blob), N - min(200, len(blob)))))
    for q in pos:
        b = bytearray(blob); b[q] ^= 1 << int(rng.integers(0, 8))
        try:
            r = I.decode(bytes(b), a.dtype, a.shape)
            if np.array_equal(r, a): exact += 1
            else: wrong += 1
        except ValueError: refused += 1
    print("%-14s %7d bytes, pieces inside %s | %d damaged copies: refused %d, exact %d, WRONG VALUES %d" % (name, len(blob), sorted(k.decode() for k in kinds), N, refused, exact, wrong))
