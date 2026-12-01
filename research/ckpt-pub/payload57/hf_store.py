"""Round 57 test 1: storage of Hub files, ours vs what Hugging Face's Xet storage runs (docs/xet/xorb):
content-defined 64 KiB chunks (gearhash, 8-128 KiB), each chunk stored as the best of None / LZ4 frame / ByteGrouping4
(byte i of every 4-byte word -> group i mod 4, groups concatenated) + LZ4 frame, plus the 8-byte chunk header.
Brute force per chunk = at least as small as Xet's own predictor. zstd -19, ZipNN (safetensors), ours fast / compact.
Speeds: one thread, MB/s of raw. GGUF: ours codes only float tensors (blocks stored as is); a GGUF-aware mode is
ESTIMATED from order-0 entropies of the separated block fields (scales, mins, nibbles, high bits, int8 weights).
usage: hf_store.py   (reads the file lists below; downloads each file, measures, deletes it)"""
import os, sys, time, json, subprocess, hashlib, glob, shutil
import numpy as np, lz4.frame, zstandard
from huggingface_hub import hf_hub_download, list_repo_files, HfApi
import mlcodec, mlcodec.st as st
TABLE = os.path.abspath("gear_table.txt"); GEAR = os.path.abspath("gear"); DL = "/tmp/dl"
def tm(f):
    t0 = time.perf_counter(); r = f(); return r, time.perf_counter() - t0
def chunks(path):
    ends = [int(x) for x in subprocess.run([GEAR, TABLE, path], capture_output=True, text=True).stdout.split()]
    return [0] + ends
def bg4(c): return b"".join(c[j::4] for j in range(4))
def unbg4(g, n):
    out = bytearray(n); o = 0
    for j in range(4):
        k = (n - j + 3) // 4; out[j::4] = g[o:o + k]; o += k
    return bytes(out)
def xet(path):
    b = np.memmap(path, np.uint8, "r"); cut = chunks(path); n = b.size; total = 0; kinds = [0, 0, 0]; enc = dec = 0.0
    for a, z in zip(cut[:-1], cut[1:]):
        c = bytes(b[a:z]); l1 = lz4.frame.compress(c)
        t0 = time.perf_counter(); g = lz4.frame.compress(bg4(c)); enc += time.perf_counter() - t0
        t0 = time.perf_counter(); r = unbg4(lz4.frame.decompress(g), len(c)); dec += time.perf_counter() - t0
        assert r == c
        s = [len(c), len(l1), len(g)]; k = int(np.argmin(s)); kinds[k] += 1; total += 8 + s[k]
    return total, n / enc / 1e6, n / dec / 1e6, len(cut) - 1, kinds
def zstd19(path):
    n = os.path.getsize(path)
    with open(path, "rb") as f, open("/tmp/z.zst", "wb") as o: zstandard.ZstdCompressor(level=19, threads=4).copy_stream(f, o)
    size = os.path.getsize("/tmp/z.zst"); os.remove("/tmp/z.zst")
    with open(path, "rb") as f: s = f.read(64 << 20)
    c, te = tm(lambda: zstandard.ZstdCompressor(level=19).compress(s)); d, td = tm(lambda: zstandard.ZstdDecompressor().decompress(c)); assert d == s
    return size, len(s) / te / 1e6, len(s) / td / 1e6
def zipnn(path):
    try:
        from zipnn import ZipNN
        data = open(path, "rb").read(); z = ZipNN(bytearray_dtype="bfloat16", threads=1)
        c, te = tm(lambda: z.compress(bytearray(data))); d, td = tm(lambda: z.decompress(c)); assert bytes(d) == data
        return len(c), len(data) / te / 1e6, len(data) / td / 1e6
    except Exception as e:
        print("   ZipNN failed:", repr(e)[:120]); return None
def ours(path, level):
    n = os.path.getsize(path); dst = "/tmp/o.fdlt"
    _, te = tm(lambda: st.compress_file(path, dst, threads=1, level=level)); size = os.path.getsize(dst)
    _, td = tm(lambda: st.decompress_file(dst, "/tmp/o.st", threads=1))
    ok = st.sha256("/tmp/o.st") == st.sha256(path); os.remove(dst); os.remove("/tmp/o.st")
    return size, n / te / 1e6, n / td / 1e6, ok
def H(sym, k):                                       # order-0 entropy in bytes of a symbol array with k symbols
    c = np.bincount(sym.reshape(-1), minlength=k).astype(np.float64); p = c[c > 0] / c.sum(); return float(-(c[c > 0] * np.log2(p)).sum() / 8)
def nib(a): return H(a & 15, 16) + H(a >> 4, 16)
def u16(a): return np.ascontiguousarray(a).view(np.uint16)
FIELDS = {   # block bytes -> list of (name, slice, how)
    "Q8_0": (34, [("d", slice(0, 2), "f16"), ("qs", slice(2, 34), "byte")]),
    "Q4_K": (144, [("d", slice(0, 2), "f16"), ("dmin", slice(2, 4), "f16"), ("scales", slice(4, 16), "byte"), ("qs", slice(16, 144), "nib")]),
    "Q5_K": (176, [("d", slice(0, 2), "f16"), ("dmin", slice(2, 4), "f16"), ("scales", slice(4, 16), "byte"), ("qh", slice(16, 48), "byte"), ("qs", slice(48, 176), "nib")]),
    "Q6_K": (210, [("ql", slice(0, 128), "nib"), ("qh", slice(128, 192), "byte"), ("scales", slice(192, 208), "byte"), ("d", slice(208, 210), "f16")]),
}
def gguf_eval(path):
    from gguf import GGUFReader
    r = GGUFReader(path); n = os.path.getsize(path); tens = 0; ours_b = 0; est_b = 0; bytype = {}; ok = True
    for t in r.tensors:
        name = t.tensor_type.name; raw = np.asarray(t.data).view(np.uint8).reshape(-1); nb = raw.size; tens += nb
        e = bytype.setdefault(name, [0, 0])
        if name in ("F32", "F16", "BF16"):
            dt = {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}[name]
            a = raw.view(np.float32) if name == "F32" else raw.view(np.float16) if name == "F16" else mlcodec.as_bf16(raw.view(np.int16))
            c = mlcodec.compress(a, level=1); d = np.asarray(mlcodec.decompress(c, dt, a.shape)); ok &= bool(np.array_equal(d.view(np.uint8), raw))
            ours_b += len(c); est_b += len(c); e[0] += nb; e[1] += len(c)
        elif name in FIELDS:
            bs, fl = FIELDS[name]; blk = raw.reshape(-1, bs); s = 0.0
            for fn, sl, how in fl:
                x = np.ascontiguousarray(blk[:, sl])
                s += H(u16(x), 65536) if how == "f16" else nib(x) if how == "nib" else H(x, 256)
            ours_b += nb; est_b += s; e[0] += nb; e[1] += s
        else:
            ours_b += nb; est_b += nb; e[0] += nb; e[1] += nb
    other = n - tens
    return other + ours_b, other + est_b, ok, {k: "%s %.1f%% of %.0f MB" % (k, 100 * v[1] / v[0], v[0] / 1e6) for k, v in bytype.items()}
SAFE = ["Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B-Instruct", "numind/NuExtract-1.5-tiny",
        "HuggingFaceTB/SmolLM2-360M-Instruct", "saheedniyi/YarnGPT2", "ShadyAdham0/smol-sft-test", "adiitya0929/SmolLM2-360M-WikiSQL-baseline",
        "trantam31/smollm2-360m-e2-pilot-lr1e-5", "trantam31/smollm2-360m-e2-pilot-lr1e-4", "trantam31/smollm2-360m-e2-pilot-lr5e-5", "Qwen/Qwen2.5-1.5B-Instruct"]
GGUF = [("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "q8_0.gguf"), ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "q4_k_m.gguf"), ("bartowski/Llama-3.2-1B-Instruct-GGUF", "Q8_0.gguf"),
        ("bartowski/Llama-3.2-3B-Instruct-GGUF", "Q4_K_M.gguf"), ("bartowski/Llama-3.2-3B-Instruct-GGUF", "Q5_K_M.gguf"), ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Q4_K_M.gguf"),
        ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "q5_k_m.gguf")]
ROWS = []
def pct(x, n): return "%6.2f%%" % (100.0 * x / n)
print("######## bf16 safetensors: % of raw | BG4-LZ4 (Xet) | zstd -19 | ZipNN | ours fast | ours compact; then MB/s encode/decode, 1 thread")
done = 0
for repo in SAFE:
    if done >= 10: break
    try: p = hf_hub_download(repo, "model.safetensors", cache_dir=DL)
    except Exception as e: print("  %s: no single model.safetensors (%s)" % (repo, type(e).__name__)); continue
    hdr = json.loads(open(p, "rb").read(8 + int.from_bytes(open(p, "rb").read(8), "little"))[8:])
    dts = sorted({v["dtype"] for k, v in hdr.items() if k != "__metadata__"})
    if dts != ["BF16"]: print("  %s: stored as %s, not bf16 - skipped" % (repo, dts)); shutil.rmtree(DL, ignore_errors=True); continue
    n = os.path.getsize(p); x = xet(p); z = zstd19(p); zn = zipnn(p); o0 = ours(p, 0); o1 = ours(p, 1); done += 1
    print("  %-44s %6.0f MB | %s | %s | %s | %s | %s   speeds: Xet %.0f/%.0f zstd %.1f/%.0f ZipNN %s ours fast %.0f/%.0f compact %.0f/%.0f; exact %s %s; chunks %d (none/LZ4/BG4 %s)" % (
        repo, n / 1e6, pct(x[0], n), pct(z[0], n), pct(zn[0], n) if zn else "   -  ", pct(o0[0], n), pct(o1[0], n), x[1], x[2], z[1], z[2],
        "%.0f/%.0f" % (zn[1], zn[2]) if zn else "-", o0[1], o0[2], o1[1], o1[2], o0[3], o1[3], x[3], x[4]), flush=True)
    ROWS.append({"kind": "bf16", "repo": repo, "mb": n / 1e6, "xet": x[0] / n, "zstd19": z[0] / n, "zipnn": zn[0] / n if zn else None, "ours_fast": o0[0] / n, "ours_compact": o1[0] / n})
    shutil.rmtree(DL, ignore_errors=True)
print("######## GGUF: % of raw | BG4-LZ4 (Xet) | zstd -19 | ours (floats coded, blocks as is) | GGUF-aware ESTIMATE (order-0 per field)")
for repo, suf in GGUF:
    try:
        fs = [f for f in list_repo_files(repo) if f.lower().endswith(suf.lower()) and "/" not in f]
        p = hf_hub_download(repo, fs[0], cache_dir=DL)
    except Exception as e: print("  %s *%s: not found (%s)" % (repo, suf, type(e).__name__)); continue
    n = os.path.getsize(p); x = xet(p); z = zstd19(p); g = gguf_eval(p)
    print("  %-58s %6.0f MB | %s | %s | %s | %s   speeds: Xet %.0f/%.0f zstd %.1f/%.0f; floats exact %s; by type: %s" % (
        fs[0], n / 1e6, pct(x[0], n), pct(z[0], n), pct(g[0], n), pct(g[1], n), x[1], x[2], z[1], z[2], g[2], "; ".join(g[3].values())), flush=True)
    ROWS.append({"kind": "gguf", "file": fs[0], "mb": n / 1e6, "xet": x[0] / n, "zstd19": z[0] / n, "ours": g[0] / n, "gguf_est": g[1] / n})
    shutil.rmtree(DL, ignore_errors=True)
json.dump(ROWS, open("store_rows.json", "w"), indent=1); print("STORE JSON " + json.dumps(ROWS))
