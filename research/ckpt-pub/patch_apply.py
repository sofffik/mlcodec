p = "C:/tmp/ckpt-pub/payload/apply_bench.py"; s = open(p).read()
a = s.index('print("\\n=== C. Embedding vectors (vector stores) ===", flush=True)'); b = s.index('print("\\nALL DONE")')
new = '''print("\\n=== C. Embedding vectors (vector stores) ===", flush=True)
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
'''
s = s[:a] + new + s[b:]
open(p, "w").write(s); print("ok")
