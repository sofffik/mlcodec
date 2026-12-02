"""One-command benchmark: mlcodec against reference codecs on a Safetensors file, on this machine.

    python bench.py                                   # synthetic 32 MB BF16 file (smoke test, not a real model)
    python bench.py model.safetensors                 # your model
    python bench.py fine.safetensors --base base.safetensors   # a fine-tune or checkpoint against its reference
    python bench.py model.safetensors --threads 4

Works the same on Windows, Linux and macOS (no make, no shell). Reference codecs run when installed:
zstd -19 (`pip install zstandard`) and ZipNN (`pip install zipnn`); missing ones are listed as skipped.
Every codec is timed in memory on the same float tensors (F32 / F16 / BF16), one tensor at a time; other tensors
count as stored raw for all codecs. Each round trip is checked bit for bit, and mlcodec's file round trip is checked
by SHA-256. Prints a Markdown table: size as % of the file, encode / decode MB/s of raw float data.
"""
import argparse, hashlib, json, os, struct, sys, tempfile, time
import numpy as np
import mlcodec

DT = {"F32": ("float32", "<u4"), "F16": ("float16", "<u2"), "BF16": ("bfloat16", "<u2")}


def read_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); data = f.read()
    h.pop("__metadata__", None)
    return {k: (v["dtype"], tuple(v["shape"]), data[v["data_offsets"][0]:v["data_offsets"][1]]) for k, v in h.items()}


def synthetic(path, mb=32, seed=0):
    """BF16 values shaped like trained weights (normal, std 0.02, rounded from float32). Not a real model."""
    rng, t, off = np.random.default_rng(seed), {}, 0
    for i in range(mb // 2):
        u = (rng.standard_normal(1 << 20).astype(np.float32) * np.float32(0.02)).view(np.uint32).astype(np.uint64)
        raw = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()
        t["layer%d.weight" % i] = ("BF16", (1024, 1024), raw)
    hdr = {k: {"dtype": d, "shape": list(s), "data_offsets": [0, 0]} for k, (d, s, _) in t.items()}
    for k, (_, _, raw) in t.items():
        hdr[k]["data_offsets"] = [off, off + len(raw)]; off += len(raw)
    hb = json.dumps(hdr).encode(); hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for _, _, raw in t.values(): f.write(raw)


def as_input(dtype, raw, shape):
    a = np.frombuffer(raw, DT[dtype][1]).reshape(shape)
    return mlcodec.as_bf16(a) if dtype == "BF16" else a.view(DT[dtype][0])


def raw_of(x):
    if hasattr(x, "detach"):
        import torch
        return x.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return np.ascontiguousarray(x).tobytes()


def codecs(threads, have_base):
    out = {}
    for name, lv in (("mlcodec fast", 0), ("mlcodec compact", 1)):
        out[name] = (lambda d, s, raw, ref, lv=lv: mlcodec.compress(as_input(d, raw, s), None if ref is None else as_input(d, ref, s), threads, lv),
                     lambda b, d, s, ref, lv=lv: raw_of(mlcodec.decompress(b, DT[d][0], s, None if ref is None else as_input(d, ref, s), threads)))
    try:
        import zstandard
        c, dz = zstandard.ZstdCompressor(level=19, threads=0 if threads == 1 else threads), zstandard.ZstdDecompressor()
        out["zstd -19" + (" (no base)" if have_base else "")] = (lambda d, s, raw, ref: c.compress(raw), lambda b, d, s, ref: dz.decompress(b))
    except ImportError:
        out["zstd -19"] = None
    try:
        from zipnn import ZipNN
        z = {}
        def zn(d, delta):
            k = (d, delta)
            if k not in z:
                kw = {"delta_compressed_type": "byte"} if delta else {}
                z[k] = ZipNN(bytearray_dtype=DT[d][0], threads=threads, **kw)
            return z[k]
        out["ZipNN"] = (lambda d, s, raw, ref: zn(d, ref is not None).compress(bytearray(raw), **({} if ref is None else {"delta_second_data": bytearray(ref)})),
                        lambda b, d, s, ref: bytes(zn(d, ref is not None).decompress(b, **({} if ref is None else {"delta_second_data": bytearray(ref)}))))
    except ImportError:
        out["ZipNN"] = None
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="mlcodec benchmark")
    p.add_argument("model", nargs="?"); p.add_argument("--base"); p.add_argument("--threads", type=int, default=1)
    a = p.parse_args(argv)
    tmp = tempfile.mkdtemp(prefix="mlcodec_bench_")
    src = a.model
    if src is None:
        src = os.path.join(tmp, "synthetic_bf16.safetensors"); synthetic(src)
    t, base = read_st(src), (read_st(a.base) if a.base else {})
    size = os.path.getsize(src)
    floats = [(k, d, s, raw) for k, (d, s, raw) in t.items() if d in DT and raw]
    fraw = sum(len(r) for *_, r in floats)
    print("file: %s (%.1f MB, %d tensors, %.1f MB float data)%s; threads %d; mlcodec %s; Python %s"
          % (os.path.basename(src), size / 1e6, len(t), fraw / 1e6, " vs base " + os.path.basename(a.base) if a.base else "",
             a.threads, mlcodec.__version__, sys.version.split()[0]))
    if a.model is None: print("NOTE: synthetic data, not a real model - use it to check the setup, not to quote results.")
    print("\n| codec | size, % of file | encode MB/s | decode MB/s | bit-exact |\n|---|---|---|---|---|")
    for name, fns in codecs(a.threads, bool(base)).items():
        if fns is None:
            print("| %s | skipped (not installed) | | | |" % name); continue
        enc, dec = fns; coded = te = td = 0; exact = True
        k, d, s, raw = floats[0]; dec(enc(d, s, raw, None), d, s, None)   # untimed warm-up (lazy imports, tables)
        for k, d, s, raw in floats:
            b = base.get(k); ref = b[2] if b and b[0] == d and b[1] == s else None
            t0 = time.perf_counter(); blob = enc(d, s, raw, ref); t1 = time.perf_counter()
            back = dec(blob, d, s, ref); t2 = time.perf_counter()
            coded += len(blob); te += t1 - t0; td += t2 - t1; exact &= bytes(back) == raw
        total = coded + size - fraw
        print("| %s | %.2f%% | %.0f | %.0f | %s |" % (name, 100 * total / size, fraw / 1e6 / te, fraw / 1e6 / td, "yes" if exact else "NO"))
    dst, back = os.path.join(tmp, "x.fdlt"), os.path.join(tmp, "x.safetensors")
    mlcodec.compress_file(src, dst, base=a.base); mlcodec.decompress_file(dst, back, base=a.base)
    h = [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in (src, back)]
    print("\nmlcodec file round trip: SHA-256 %s %s" % (h[0], "identical" if h[0] == h[1] else "DIFFERENT: " + h[1]))
    for f in (dst, back) + ((src,) if a.model is None else ()): os.remove(f)
    os.rmdir(tmp)
    return 0 if h[0] == h[1] else 1


if __name__ == "__main__":
    sys.exit(main())
