"""A whole checkpoint (many tensors) through the Python module, against ZipNN called the same way: one tensor at a time.
usage: module_speed.py title new.safetensors old.safetensors"""
import json, os, sys, time, platform
import numpy as np
import mlcodec
NP = os.cpu_count(); ZipNN = None
if platform.machine() not in ("aarch64", "arm64"):
    try:
        from zipnn import ZipNN
    except Exception as e: print("ZipNN not available:", repr(e)[:80])
DT = {"F32": np.float32, "F16": np.float16, "BF16": np.int16}
def load_st(p):
    b = np.fromfile(p, np.uint8); n = int(b[:8].view("<u8")[0]); h = json.loads(bytes(b[8:8 + n])); out = {}
    for k in sorted(h, key=lambda k: h[k]["data_offsets"][0] if k != "__metadata__" else -1):
        if k == "__metadata__" or h[k]["dtype"] not in DT: continue
        a, e = h[k]["data_offsets"]; arr = b[8 + n + a:8 + n + e].copy().view(DT[h[k]["dtype"]]).reshape(h[k]["shape"])
        out[k] = mlcodec.as_bf16(arr) if h[k]["dtype"] == "BF16" else arr
    return out
def best(f, n=3):
    b = 1e9; r = None
    for _ in range(n):
        t0 = time.perf_counter(); r = f(); b = min(b, time.perf_counter() - t0)
    return r, b
title, pn, po = sys.argv[1:4]; LEVEL = int(sys.argv[4]) if len(sys.argv) > 4 else 0; title += ' [profile level %d]' % LEVEL
new = load_st(pn); old = load_st(po); keys = [k for k in new if k in old and np.asarray(old[k]).shape == np.asarray(new[k]).shape and np.asarray(new[k]).size]
raw = sum(np.asarray(new[k]).nbytes for k in keys); mb = raw / 1e6; sizes = sorted(np.asarray(new[k]).size for k in keys)
w = 32 if np.asarray(new[keys[0]]).dtype == np.float32 else 16
print("\n%s: %d tensors, %.0f MB, %d-bit; %d of them smaller than one codec block (2^20 values), holding %.0f%% of the bytes" % (title, len(keys), mb, w, sum(1 for s in sizes if s <= 1 << 20), 100 * sum(s for s in sizes if s <= 1 << 20) / sum(sizes)))
arr = {k: mlcodec._as_numpy(new[k])[0] for k in keys}; ref = {k: mlcodec._as_numpy(old[k])[0] for k in keys}
tmp = "/dev/shm/c.fdls" if os.path.isdir("/dev/shm") else "c.fdls"
for th in sorted({1, NP}):
    print("  %d thread(s); MB/s as compress / decompress" % th)
    for label, d in (("single", False), ("against the other checkpoint", True)):
        jobs = [(arr[k], w, ref[k] if d else None) for k in keys]
        pay, te = best(lambda: [bytes(p) for p in mlcodec._encode_stream(jobs, th, LEVEL)])
        _, td = best(lambda: list(mlcodec._decode_stream([(np.frombuffer(p, np.uint8), np.empty(arr[k].shape, arr[k].dtype), ref[k] if d else None) for p, k in zip(pay, keys)], th)))
        size = sum(len(p) for p in pay)
        (fs, _), ts = best(lambda: mlcodec.save_state(tmp, {k: new[k] for k in keys}, prev=old if d else None, threads=th, level=LEVEL)); g, tl = best(lambda: mlcodec.load_state(tmp, prev=old if d else None, threads=th))
        ok = all(mlcodec._as_numpy(g[k])[0].tobytes() == arr[k].tobytes() for k in keys)
        line = "    %-29s mlcodec %6.2f%%  in memory %5.0f / %5.0f   save_state / load_state on a RAM disk %5.0f / %5.0f (exact: %s)" % (label, 100 * size / raw, mb / te, mb / td, mb / ts, mb / tl, ok)
        if ZipNN:
            try:
                dt = "float32" if w == 32 else "float16"
                z = ZipNN(bytearray_dtype=dt, threads=th, delta_compressed_type="byte") if d else ZipNN(bytearray_dtype=dt, threads=th)
                def zc():
                    ins = [(bytearray(arr[k].tobytes()), bytearray(ref[k].tobytes()) if d else None) for k in keys]; t0 = time.perf_counter()
                    out = [z.compress(a, delta_second_data=r) if d else z.compress(a) for a, r in ins]; return out, time.perf_counter() - t0
                def zd(cs):
                    rs = [bytearray(ref[k].tobytes()) if d else None for k in keys]; t0 = time.perf_counter()
                    out = [z.decompress(c, delta_second_data=r) if d else z.decompress(c) for c, r in zip(cs, rs)]; return out, time.perf_counter() - t0
                cs, te2 = min((zc() for _ in range(3)), key=lambda x: x[1]); ds, td2 = min((zd(cs) for _ in range(3)), key=lambda x: x[1])
                okz = all(bytes(x) == arr[k].tobytes() for x, k in zip(ds, keys))
                line += "   | ZipNN, one call per tensor %6.2f%%  %5.0f / %5.0f (exact: %s)" % (100 * sum(len(c) for c in cs) / raw, mb / te2, mb / td2, okz)
            except Exception as e: line += "   | ZipNN failed: %r" % (repr(e)[:90],)
        print(line, flush=True)
