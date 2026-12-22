"""Lossless size and single-thread speed of numeric robot arrays, every codec on the same bytes.

    python bench_cpu.py size  DATA_DIR NAME OUT.json     # all sizes, every decode checked bit for bit
    python bench_cpu.py speed DATA_DIR NAME OUT.json     # speeds, codecs measured in turn, best of the rounds

Layouts
  recording  one payload per field for the whole selection. Smallest, but one episode cannot be read alone.
  episode    one payload per episode with all fields together. Every episode decodes alone.
Every codec gets the array channel by channel (channel-major), the layout that suits all of them.
Sensor streams without episodes (grandtour) use blocks of 4,096 rows as "episodes".
"""
import json, os, platform, sys, time
for v in ("OMP_NUM_THREADS", "BLOSC_NTHREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from pathlib import Path

BLOCK = 4096


def load(data, name):
    z = np.load(Path(data) / f"{name}.npz"); info = json.loads((Path(data) / f"{name}.json").read_text())
    arrays = [z[f"f{i}"] for i in range(len(info["fields"]))]
    return arrays, (z["ids"] if "ids" in z.files else None), info


def payloads(arrays, ids):
    """{'recording': [...], 'episode': [...]} of C-contiguous (channels, rows) arrays."""
    rec = [np.ascontiguousarray(a.T) for a in arrays]
    if ids is None:
        ep = [np.ascontiguousarray(a[i:i + BLOCK].T) for a in arrays for i in range(0, len(a), BLOCK)]
    else:
        edge = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
        same = len({a.dtype for a in arrays}) == 1
        both = [np.concatenate(arrays, axis=1)] if same else arrays
        ep = [np.ascontiguousarray(b[s:e].T) for s, e in zip(edge[:-1], edge[1:]) for b in both]
    return {"recording": rec, "episode": ep}


# ---------------------------------------------------------------- codecs: enc(x) -> object, dec(object, x) -> array
def split(x):   # byte-stream split
    return x.reshape(-1).view(np.uint8).reshape(-1, x.itemsize).T.tobytes()


def unsplit(b, x):
    return np.frombuffer(b, np.uint8).reshape(x.itemsize, -1).T.copy().reshape(-1).view(x.dtype).reshape(x.shape)


def bits(x):
    return x.view(np.uint32 if x.itemsize == 4 else np.uint64)


def delta(x):   # difference of the bit patterns along time, per channel
    u = bits(x); d = u.copy(); d[:, 1:] -= u[:, :-1]; return d


def undelta(d, x):
    return np.cumsum(d, axis=1, dtype=d.dtype).view(x.dtype)


def codecs():
    import zstandard as zs, pcodec, fpzip, blosc2
    from pcodec import standalone, ChunkConfig
    from mlcodec import rules
    blosc2.set_nthreads(1)
    C19, C3, D = zs.ZstdCompressor(level=19), zs.ZstdCompressor(level=3), zs.ZstdDecompressor()
    raw = lambda b, x: np.frombuffer(b, x.dtype).reshape(x.shape)
    out = {}
    out["mlcodec.rules"] = (lambda x: rules.encode_each(x, threads=1), lambda b, x: rules.decode_each(b, threads=1), len)
    out["mlcodec.rules ranks only"] = (lambda x: rules.encode_each(x, threads=1, forms=("ranks",)), lambda b, x: rules.decode_each(b, threads=1), len)
    for lv in (8, 12):
        cfg = ChunkConfig(compression_level=lv)
        out[f"pcodec {lv}"] = (lambda x, cfg=cfg: [standalone.simple_compress(c, cfg) for c in x],
                               lambda b, x: np.stack([standalone.simple_decompress(c) for c in b]), lambda b: sum(map(len, b)))
    def fp_enc(x):
        a = fpzip.compress(x, precision=0, order="C"); b = [fpzip.compress(c, precision=0, order="C") for c in x]
        return a if len(a) <= sum(map(len, b)) else b
    def fp_dec(b, x):
        parts = [b] if isinstance(b, bytes) else b
        return np.concatenate([fpzip.decompress(p, order="C").reshape(-1) for p in parts]).reshape(x.shape)
    out["fpzip"] = (fp_enc, fp_dec, lambda b: len(b) if isinstance(b, bytes) else sum(map(len, b)))
    for nm, flt in (("shuffle", blosc2.Filter.SHUFFLE), ("bitshuffle", blosc2.Filter.BITSHUFFLE)):
        out[f"blosc2 {nm}+zstd9"] = (lambda x, f=flt: blosc2.compress2(x.tobytes(), typesize=x.itemsize, clevel=9, codec=blosc2.Codec.ZSTD, filters=[f], nthreads=1),
                                     lambda b, x: raw(blosc2.decompress2(b, nthreads=1), x), len)
    out["zstd 3"] = (lambda x: C3.compress(x), lambda b, x: raw(D.decompress(b), x), len)
    out["zstd 19"] = (lambda x: C19.compress(x), lambda b, x: raw(D.decompress(b), x), len)
    out["split+zstd 19"] = (lambda x: C19.compress(split(x)), lambda b, x: unsplit(D.decompress(b), x), len)
    out["delta+split+zstd 19"] = (lambda x: C19.compress(split(delta(x))),
                                  lambda b, x: undelta(bits(unsplit(D.decompress(b), x)), x), len)
    return out


def parquet_size(payload_groups, how, tmp):
    """One flat column per channel; one row group per payload. Returns the file size, footer included."""
    import pyarrow as pa, pyarrow.parquet as pq
    kw = dict(compression="zstd", compression_level=19)
    kw.update(dict(use_dictionary=True) if how == "dict" else dict(use_dictionary=False, use_byte_stream_split=True))
    p = f"{tmp}.{how}.parquet"; w = None; total = 0
    for x in payload_groups:
        t = pa.table({f"c{i}": c for i, c in enumerate(x)})
        if w is None or t.schema != w.schema:
            if w: w.close(); total += os.path.getsize(p)
            w = pq.ParquetWriter(p, t.schema, **kw)
        w.write_table(t, row_group_size=max(1, len(t)))
    w.close(); total += os.path.getsize(p)
    f = pq.ParquetFile(p).read_row_group(pq.ParquetFile(p).metadata.num_row_groups - 1)
    assert np.stack([f[i].to_numpy() for i in range(f.num_columns)]).tobytes() == payload_groups[-1].tobytes()
    os.remove(p); return total


def size(data, name, out):
    arrays, ids, info = load(data, name); P = payloads(arrays, ids); res = {"info": info, "size": {}, "payloads": {}}
    fns = codecs()
    for lay, xs in P.items():
        res["payloads"][lay] = len(xs); row = {"raw": sum(x.nbytes for x in xs)}
        for c, (enc, dec, ln) in fns.items():
            total = 0
            for x in xs:
                b = enc(x); y = np.asarray(dec(b, x)); total += ln(b)
                if y.dtype != x.dtype or y.shape != x.shape or y.tobytes() != x.tobytes():
                    raise RuntimeError(f"{name} {lay} {c}: decode is not bit-exact")
            row[c] = total
        for how in ("dict", "split"):
            row[f"parquet {how}+zstd 19"] = parquet_size(xs, how, out)
        res["size"][lay] = row
        rivals = {k: v for k, v in row.items() if k != "raw" and not k.startswith("mlcodec")}
        best = min(rivals, key=rivals.get)
        print(f"SIZE {name:14s} {lay:9s} raw {row['raw']:>9d} rules {row['mlcodec.rules']:>9d} best rival {best} {rivals[best]:>9d} "
              f"rules vs it {100 * (row['mlcodec.rules'] / rivals[best] - 1):+.1f}% zstd19 {row['zstd 19']}", flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


def speed(data, name, out, budget=8_000_000, rounds=5):
    arrays, ids, info = load(data, name)
    P = payloads(arrays, ids); fns = codecs(); res = {"cpu": cpu(), "rounds": rounds, "speed": {}}
    for lay, xs in P.items():
        pick, n = [], 0                                    # up to 8 MB of payloads, at least one
        for x in xs:
            if n and n + x.nbytes > budget: continue
            if x.nbytes > budget: x = np.ascontiguousarray(x[:, : budget // (x.shape[0] * x.itemsize)])
            pick.append(x); n += x.nbytes
        best = {c: [9e9, 9e9] for c in fns}; blobs = {}
        for r in range(rounds):                            # in turn: every codec once per round
            for c, (enc, dec, _) in fns.items():
                if r < 2:                                   # encoding twice is enough and keeps the run short
                    t = time.perf_counter(); blobs[c] = [enc(x) for x in pick]; best[c][0] = min(best[c][0], time.perf_counter() - t)
                t = time.perf_counter()
                for b, x in zip(blobs[c], pick): dec(b, x)
                best[c][1] = min(best[c][1], time.perf_counter() - t)
        res["speed"][lay] = {"raw_bytes": n, "payloads": len(pick), **{c: {"encode_MBps": round(n / e / 1e6, 1), "decode_MBps": round(n / d / 1e6, 1),
                             "decode_us_per_payload": round(1e6 * d / len(pick), 1)} for c, (e, d) in best.items()}}
        s = res["speed"][lay]
        print(f"SPEED {name:14s} {lay:9s} n={len(pick)}", " | ".join(f"{c} {s[c]['encode_MBps']}/{s[c]['decode_MBps']}" for c in fns), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


def cpu():
    try: return next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l)
    except Exception: return platform.processor()


if __name__ == "__main__":
    {"size": size, "speed": speed}[sys.argv[1]](*sys.argv[2:])
