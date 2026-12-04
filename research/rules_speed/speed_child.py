"""One timing child: imports mlcodec from <tree>, decodes <blob> k times on one thread, prints one line per decode with
the total and the time inside each rules front-end wrapper (unrank, apply, join, lookup_into, apply_into).
usage: speed_child.py <tree> <blob file> <original file> <k>"""
import os
import sys
import time

tree, blobf, origf, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.path.insert(0, tree)
import mlcodec  # noqa: E402
from mlcodec import _fdlr, rules  # noqa: E402

assert os.path.dirname(mlcodec.__file__).startswith(os.path.abspath(tree)), mlcodec.__file__
lib = os.path.abspath(_fdlr._load()._name)
assert lib.startswith(os.path.abspath(tree)), "C library from outside the tree: " + lib
blob = open(blobf, "rb").read()
orig = open(origf, "rb").read()
NAMES = [n for n in ("unrank", "apply", "join", "lookup_into", "apply_into", "ints_into") if hasattr(_fdlr, n)]
acc = {n: 0.0 for n in NAMES}
real = {n: getattr(_fdlr, n) for n in NAMES}


def timed(n):
    f = real[n]

    def g(*a, **kw):
        t = time.perf_counter()
        try:
            return f(*a, **kw)
        finally:
            acc[n] += time.perf_counter() - t
    return g


out = rules.decode_records(blob, threads=1)            # warm-up and the exactness check
if out != orig:
    print("CHILD | NOT EXACT")
    sys.exit(1)
for i in range(k):                                     # plain decodes first: no wrapper cost in the total
    t = time.perf_counter(); rules.decode_records(blob, threads=1); T = time.perf_counter() - t
    print("PLAIN | %.6f" % T)
for n in NAMES:
    setattr(_fdlr, n, timed(n))
for i in range(k):
    for n in NAMES:
        acc[n] = 0.0
    t = time.perf_counter(); rules.decode_records(blob, threads=1); T = time.perf_counter() - t
    print("SPLIT | %.6f | " % T + " | ".join("%s %.6f" % (n, acc[n]) for n in NAMES))
