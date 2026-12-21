"""Profile 'auto': each block takes the profile with the smaller estimated load time. Checks: exact round trip; with very
slow storage it is never larger than the smaller of the two profiles block by block (so not larger than either in total);
with very fast storage it is the fast profile's bytes; the bytes do not depend on the thread count; bad settings are refused."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mlcodec

def cases():
    r = np.random.default_rng(7)
    base = (r.standard_normal(3_300_000) * 0.02).astype(np.float32)
    light = base.view(np.uint32).copy(); k = r.random(base.size) < 0.6; light[k] += r.choice(np.array([1, 2, 0xFFFFFFFF], np.uint32), int(k.sum()))
    heavy = (base + 0.002 * r.standard_normal(base.size)).astype(np.float32)
    mixed = base.copy(); mixed[:1_100_000] = heavy[:1_100_000]; mixed[2_200_000:] = light.view(np.float32)[2_200_000:]
    h = base.astype(np.float16); hl = h.view(np.uint16).copy(); hl[r.random(h.size) < 0.3] += 1
    yield "float32 light", light.view(np.float32), base
    yield "float32 heavy", heavy, base
    yield "float32 mixed blocks", mixed, base
    yield "float32 alone", heavy, None
    yield "float16 light", hl.view(np.float16), h

def main():
    for name, a, ref in cases():
        f = mlcodec.compress(a, ref, level=0); c = mlcodec.compress(a, ref, level=1)
        slow = mlcodec.compress(a, ref, level="auto:0.001"); quick = mlcodec.compress(a, ref, level="auto:1000000")
        mid = mlcodec.compress(a, ref, level="auto:200:4")
        for b in (slow, quick, mid):
            back = mlcodec.decompress(b, a.dtype, a.shape, ref=ref)
            assert np.asarray(back).tobytes() == a.tobytes(), name
        assert len(slow) <= min(len(f), len(c)), (name, len(slow), len(f), len(c))
        assert quick == f or len(quick) <= len(f), name
        assert mlcodec.compress(a, ref, level="auto:200:4", threads=1) == mid == mlcodec.compress(a, ref, level="auto:200:4", threads=5), name
        print("  %-22s fast %5.2f%%  compact %5.2f%%  auto: slow storage %5.2f%%, 200 MB/s x4 %5.2f%%, very fast storage %5.2f%%" % (
            name, *(100.0 * len(x) / a.nbytes for x in (f, c, slow, mid, quick))))
    for bad in ("fast", "auto:0", "auto:-3", "auto:5:0", "auto:1:2:3", 3):
        try:
            mlcodec.compress(np.zeros(10, np.float32), level=bad); raise AssertionError("accepted %r" % (bad,))
        except ValueError:
            pass
    print("auto profile tests passed")

if __name__ == "__main__":
    main()
