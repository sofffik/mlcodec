"""How the codec is used in ML and what it gives, measured on a server.
A. Checkpoint save / load through the Python module (mlcodec) against plain writing and ZipNN.
B. Model-hub case: a fine-tuned model stored against its base model.
C. Embedding vectors (vector stores)."""
import os, sys, json, struct, time, platform, subprocess, urllib.request
import numpy as np
import mlcodec
NP = os.cpu_count(); ARM = platform.machine() in ("aarch64", "arm64"); ZipNN = None
if not ARM:
    try:
        from zipnn import ZipNN
    except Exception as e: print("ZipNN not available:", e)
DT = {"F32": np.float32, "F16": np.float16, "BF16": np.int16, "I64": np.int64, "I32": np.int32, "U8": np.uint8, "BOOL": np.bool_, "F64": np.float64, "I8": np.int8, "I16": np.int16}
def fetch(url, path):
    if not os.path.exists(path): subprocess.run(["curl", "-sL", "--fail", "-o", path, url], check=True)
    return path
def load_st(path):
    b = np.fromfile(path, np.uint8); n = int(b[:8].view("<u8")[0]); h = json.loads(bytes(b[8:8 + n])); base = 8 + n; out = {}
    for k in sorted(h):
        if k == "__metadata__": continue
        a, e = h[k]["data_offsets"]; arr = b[base + a:base + e].copy().view(DT[h[k]["dtype"]]).reshape(h[k]["shape"])
        out[k] = mlcodec.as_bf16(arr) if h[k]["dtype"] == "BF16" else arr
    return out
def nbytes(st): return sum(np.asarray(v).nbytes for v in st.values())
def drop():
    subprocess.run("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null", shell=True)
def raw_save(path, st):
    with open(path, "wb") as f:
        for v in st.values(): f.write(memoryview(np.ascontiguousarray(v)).cast("B"))
        f.flush(); os.fsync(f.fileno())
def tm(f):
    t0 = time.perf_counter(); r = f(); return r, time.perf_counter() - t0
def same(a, b): return all(mlcodec._as_numpy(a[k])[0].tobytes() == mlcodec._as_numpy(b[k])[0].tobytes() for k in b)
def zipnn_state(new, old, th):
    """ZipNN on the float tensors, one call per tensor (how its own examples use it); returns (bytes, encode s, decode s)"""
    tot = 0; te = td = 0.0
    for k, v in new.items():
        a = np.ascontiguousarray(v).view(np.ndarray); dt = {"float32": "float32", "float16": "float16", "int16": "float16"}.get(str(a.dtype))
        if dt is None or a.size == 0: tot += a.nbytes; continue
        tb = a.tobytes()
        if old is not None and k in old:
            rb = np.ascontiguousarray(old[k]).view(np.ndarray).tobytes(); z = ZipNN(bytearray_dtype=dt, threads=th, delta_compressed_type="byte"); b1 = bytearray(tb); r1 = bytearray(rb); r2 = bytearray(rb)
            c, t1 = tm(lambda: z.compress(b1, delta_second_data=r1)); d, t2 = tm(lambda: z.decompress(c, delta_second_data=r2))
        else:
            z = ZipNN(bytearray_dtype=dt, threads=th); b1 = bytearray(tb); c, t1 = tm(lambda: z.compress(b1)); d, t2 = tm(lambda: z.decompress(c))
        assert bytes(d) == tb; tot += len(c); te += t1; td += t2
    return tot, te, td
print("machine: %d threads; %s" % (NP, platform.processor() or platform.machine()), flush=True)
# disk speed for context
blob = np.random.default_rng(0).integers(0, 255, 1 << 29, dtype=np.uint8)
def wr():
    with open("disk.tmp", "wb") as f: f.write(memoryview(blob)); f.flush(); os.fsync(f.fileno())
_, t = tm(wr); drop(); _, t2 = tm(lambda: np.fromfile("disk.tmp", np.uint8)); os.remove("disk.tmp"); del blob
print("this server's disk: write %.0f MB/s, read %.0f MB/s (512 MB of random bytes, synced)" % (512 / t * 1.048576, 512 / t2 * 1.048576), flush=True)

print("\n=== A. Checkpoint save and load (Pythia-410m, steps 100000 -> 101000, 1.6 GB as stored) ===", flush=True)
H = "https://huggingface.co/"
old = load_st(fetch(H + "EleutherAI/pythia-410m/resolve/step100000/model.safetensors", "a_old.st")); new = load_st(fetch(H + "EleutherAI/pythia-410m/resolve/step101000/model.safetensors", "a_new.st"))
os.remove("a_old.st"); os.remove("a_new.st"); raw = nbytes(new)
def report(name, size, ts, tl, extra=""):
    print("  %-46s file %7.1f MB (%5.1f%%) | save %5.2f s | load %5.2f s %s" % (name, size / 1e6, 100 * size / raw, ts, tl, extra), flush=True)
_, ts = tm(lambda: raw_save("c.raw", new)); drop(); _, tl = tm(lambda: np.fromfile("c.raw", np.uint8)); report("plain write (no compression)", os.path.getsize("c.raw"), ts, tl); os.remove("c.raw")
for label, prev in (("mlcodec, single file", None), ("mlcodec, against previous (copy in memory)", old)):
    (size, _), ts = tm(lambda: mlcodec.save_state("c.fdls", new, prev=prev, fsync=True)); drop(); g, tl = tm(lambda: mlcodec.load_state("c.fdls", prev=prev)); report(label, size, ts, tl, "| exact: %s" % same(g, new)); os.remove("c.fdls"); del g
(size, _), ts1 = tm(lambda: mlcodec.save_state("c.fdls", new, prev=old, threads=1, fsync=True)); drop(); g, tl1 = tm(lambda: mlcodec.load_state("c.fdls", prev=old, threads=1)); report("mlcodec, against previous, 1 thread", size, ts1, tl1); os.remove("c.fdls"); del g
if ZipNN:
    for label, prev in (("ZipNN, single file", None), ("ZipNN, against previous", old)):
        for th in sorted({1, NP}):
            try:
                size, te, td = zipnn_state(new, prev, th); print("  %-46s size %7.1f MB (%5.1f%%) | compress %5.2f s | decompress %5.2f s (in memory, no disk)" % ("%s, %d thread(s)" % (label, th), size / 1e6, 100 * size / raw, te, td), flush=True)
            except Exception as e: print("  %s failed: %r" % (label, e))
    _, te = tm(lambda: [mlcodec.compress(v, old.get(k)) for k, v in new.items() if str(np.asarray(v).dtype) in ("float32", "float16")])
    print("  %-46s compress %5.2f s (in memory, no disk, %d threads) for comparison with the ZipNN lines" % ("mlcodec, against previous", te, NP), flush=True)
del old, new

print("\n=== B. Model hub: a fine-tuned model stored against its base ===", flush=True)
for title, base, ft in (("SmolLM2-360M -> SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct"), ("Qwen2.5-0.5B -> Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct")):
    try:
        b = load_st(fetch(H + base + "/resolve/main/model.safetensors", "b_base.st")); f = load_st(fetch(H + ft + "/resolve/main/model.safetensors", "b_ft.st")); os.remove("b_base.st"); os.remove("b_ft.st")
    except Exception as e: print("  %s: download failed %r" % (title, e)); continue
    raw = nbytes(f); kinds = sorted({("bfloat16" if isinstance(v, mlcodec.Bf16Array) else str(v.dtype)) for v in f.values()}); match = sum(1 for k in f if k in b and np.asarray(b[k]).shape == np.asarray(f[k]).shape)
    unchanged = sum(np.asarray(f[k]).nbytes for k in f if k in b and np.asarray(b[k]).shape == np.asarray(f[k]).shape and np.asarray(f[k]).tobytes() == np.asarray(b[k]).tobytes())
    print("  %s: %.0f MB, formats %s, %d of %d tensors have a partner in the base, %.1f%% of bytes identical to the base" % (title, raw / 1e6, kinds, match, len(f), 100 * unchanged / raw), flush=True)
    (s1, _), t1 = tm(lambda: mlcodec.save_state("d.fdls", f)); (s2, _), t2 = tm(lambda: mlcodec.save_state("d.fdls", f, prev=b)); g = mlcodec.load_state("d.fdls", prev=b); ok = same(g, f); os.remove("d.fdls"); del g
    line = "      mlcodec: single file %.1f%% | against the base %.1f%% (exact: %s)" % (100 * s1 / raw, 100 * s2 / raw, ok)
    if ZipNN:
        try: z1 = zipnn_state(f, None, NP)[0]; z2 = zipnn_state(f, b, NP)[0]; line += " | ZipNN: single %.1f%%, against the base %.1f%%" % (100 * z1 / raw, 100 * z2 / raw)
        except Exception as e: line += " | ZipNN failed %r" % (e,)
    print(line, flush=True); del b, f

print("\n=== C. Embedding vectors (vector stores) ===", flush=True)
for ds in ("KShivendu/dbpedia-entities-openai-1M", "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M"):
    try:
        import pyarrow as pa, pyarrow.parquet as pq, zstandard
        api = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/%s/tree/main/data" % ds, timeout=60)); name = sorted(x["path"] for x in api if x["path"].endswith(".parquet"))[0]
        fetch(H + "datasets/%s/resolve/main/%s" % (ds, name), "e.parquet"); pf = pq.ParquetFile("e.parquet")
        colname = [f.name for f in pf.schema_arrow if pa.types.is_list(f.type) or pa.types.is_large_list(f.type) or pa.types.is_fixed_size_list(f.type)][0]
        col = pf.read(columns=[colname]).column(colname).combine_chunks(); stored = str(col.type); flat = np.asarray(col.flatten()); E64 = flat.reshape(len(col), -1); on_disk = os.path.getsize("e.parquet"); os.remove("e.parquet")
        E = E64.astype(np.float32); exact32 = bool((E.astype(E64.dtype) == E64).all()); raw = E.nbytes
        print("  %s: %d vectors x %d numbers, stored as %s (%.0f MB parquet incl. text); every value is exactly a float32: %s; as float32 %.0f MB" % (ds, E.shape[0], E.shape[1], stored, on_disk / 1e6, exact32, raw / 1e6), flush=True)
        c, te = tm(lambda: mlcodec.compress(E)); d, td = tm(lambda: mlcodec.decompress(c, "float32", E.shape)); ok = d.tobytes() == E.tobytes()
        zs = len(zstandard.ZstdCompressor(level=3).compress(E.tobytes())); zs19 = len(zstandard.ZstdCompressor(level=19, threads=-1).compress(E.tobytes()))
        line = "      mlcodec %.1f%% (exact: %s, %.0f / %.0f MB/s on %d threads) | zstd-3 %.1f%%, zstd-19 %.1f%%" % (100 * len(c) / raw, ok, raw / 1e6 / te, raw / 1e6 / td, NP, 100 * zs / raw, 100 * zs19 / raw)
        if ZipNN:
            z = ZipNN(bytearray_dtype="float32", threads=NP); line += " | ZipNN %.1f%%" % (100 * len(z.compress(bytearray(E.tobytes()))) / raw)
        print(line, flush=True)
        h = E.astype(np.float16); print("      share of values that are exactly 16-bit floats: %.2f%%; distinct values %d of %d" % (100 * np.mean(h.astype(np.float32) == E), len(np.unique(E[:20000])), E[:20000].size), flush=True)
        del E, E64, flat, col
    except Exception as e: print("  %s: test failed: %r" % (ds, e))
print("\nALL DONE")
