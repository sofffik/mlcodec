"""Cross-machine check of the C AdamW replay: same inputs -> same replay bytes and same correction bytes on every CPU,
and the laptop's corrections decode here to the GPU's exact state. Also times the replay."""
import os, sys, json, time, hashlib, platform
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "creplay"))
import creplay, mlcodec
exp = json.load(open(os.path.join(HERE, "expected.json")))
print("machine: %s %s, python %s, mlcodec %s, replay lib %s" % (platform.system(), platform.machine(), platform.python_version(), mlcodec.__version__, os.path.basename(creplay.build())), flush=True)
ok_all = True
for kind in ("fused", "foreach"):
    S = np.load(os.path.join(HERE, "cross", "set_%s.npz" % kind)); n = S["w0"].size
    rw, rm, rv = creplay.replay(kind, S["w0"], S["m0"], S["v0"], S["g"], S["sc"])
    h = hashlib.sha256(b"".join(x.tobytes() for x in (rw, rm, rv))).hexdigest()[:16]
    corr = [mlcodec.compress(S[k], ref=r, level=1, threads=1) for k, r in (("w1", rw), ("m1", rm), ("v1", rv))]
    hc = hashlib.sha256(b"".join(bytes(x) for x in corr)).hexdigest()[:16]
    exact = [100 * np.mean(r.view(np.int32) == S[k].view(np.int32)) for k, r in (("w1", rw), ("m1", rm), ("v1", rv))]
    dec_ok = True                                                      # decode the LAPTOP's corrections with THIS machine's replay
    for k, nm, r in (("w1", "w", rw), ("m1", "m", rm), ("v1", "v", rv)):
        b = open(os.path.join(HERE, "cross", "corr_%s_%s.bin" % (kind, nm)), "rb").read()
        d = np.asarray(mlcodec.decompress(b, "float32", S[k].shape, ref=r, threads=1)); dec_ok &= bool(np.array_equal(d.view(np.uint8), S[k].view(np.uint8)))
    same_r, same_c = h == exp[kind]["replay"], hc == exp[kind]["corr"]; ok_all &= same_r and same_c and dec_ok
    print("%-7s %d values: replay hash %s (%s laptop) | correction hash %s (%s laptop) | laptop's corrections decode bit-exact: %s | replay = GPU: w %.4f%% m %.4f%% v %.4f%%" % (
        kind, n, h, "SAME AS" if same_r else "DIFFERENT FROM", hc, "SAME AS" if same_c else "DIFFERENT FROM", dec_ok, *exact), flush=True)
N = 40_000_000; rng = np.random.default_rng(0)
a = [rng.standard_normal(N, dtype=np.float32) * 0.02 for _ in range(2)] + [np.abs(rng.standard_normal(N, dtype=np.float32)) * 1e-6, rng.standard_normal(N, dtype=np.float32) * 1e-3]
for kind in ("fused", "foreach"):
    sc = creplay.scalars(kind, 3e-4, 0.9, 0.95, 1e-8, 0.1, 100); best = 1e9
    for _ in range(3): t0 = time.perf_counter(); creplay.replay(kind, *a, sc); best = min(best, time.perf_counter() - t0)
    print("timing %-7s one thread: %.2f ns per value -> %.2f s per step for 162M parameters" % (kind, 1e9 * best / N, best / N * 162.3e6), flush=True)
print("ALL CHECKS PASSED" if ok_all else "SOME CHECK FAILED")
