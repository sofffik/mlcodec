"""Local real token ids (GPT-2 tokens of this project's own text files, 2.96 M tokens): the copy mode, greedy against
optimal parse, with the cost of each stream. Reference on the same array: lzma -6 2.207, xz -9e 2.148, zstd -19 2.449."""
import ctypes, sys, time
import numpy as np
sys.path.insert(0, "C:/tmp/mlcodec-pkg"); import mlcodec.ints as ints
ids = np.load("C:/tmp/ckpt-pub/intcoder/tok_local.npy"); lib = ints._load(); n = ids.size


def streams(fn):
    tot = np.zeros(4); t0 = time.perf_counter(); nmatch = nlit = 0
    for c in range(0, n, ints.PIECE):
        w = np.ascontiguousarray(ids[c:c + ints.PIECE]); m = w.size; lit = np.empty(m, w.dtype); run = np.empty(m, np.uint32); ln = np.empty(m, np.uint32); ds = np.empty(m, np.uint32); nl = ctypes.c_size_t(0)
        nm = fn(w.ctypes.data, m, 4, lit.ctypes.data, run.ctypes.data, ln.ctypes.data, ds.ctypes.data, ctypes.byref(nl)); nmatch += nm; nlit += nl.value
        tot += [len(ints._one(x, s, 0)) for x, s in ((lit[:nl.value], 1), (run[:nm], 0), (ln[:nm], 0), (ds[:nm], 0))]
    return 8 * tot / n, time.perf_counter() - t0, nmatch, nlit


for name, fn in (("greedy", lib.fdli_lz_parse), ("optimal", lib.fdli_lz_parse_opt)):
    b, sec, nm, nl = streams(fn)
    print("%-8s %.3f bits a token = literals %.3f + runs %.3f + lengths %.3f + distances %.3f | %d matches, %d literals (%.1f %%), mean match %.1f | parse + code %.1f MB/s"
          % (name, b.sum(), b[0], b[1], b[2], b[3], nm, nl, 100 * nl / n, (n - nl) / max(nm, 1), 4 * n / sec / 1e6), flush=True)
t0 = time.perf_counter(); blob = ints.encode(ids); te = time.perf_counter() - t0; t0 = time.perf_counter(); back = ints.decode(blob, ids.dtype, ids.shape); td = time.perf_counter() - t0
assert back.tobytes() == ids.tobytes()
print("package: %.3f bits a token, exact | encode %.0f MB/s, decode %.0f MB/s (all threads) | lzma -6 2.207, xz -9e 2.148, zstd -19 2.449" % (8 * len(blob) / n, 4 * n / te / 1e6, 4 * n / td / 1e6))
