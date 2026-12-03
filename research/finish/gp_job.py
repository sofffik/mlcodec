"""Head to head with ggufpacker on the same repository, same runner, same files. PREDICTION_ggufpacker.md
usage: gp_job.py <case>

For one Hub repository of GGUF quants this job
  1. downloads every GGUF file and the importance matrix, checks each against the sha256 the Hub publishes;
  2. packs with ggufpacker (installed on the runner by run_codec.sh) using the llama-quantize of the release the
     uploader names, rebuilds every file from the pack, compares sha256;
  3. packs with mlcodec.gguf_repo twice - the float file inside the container, and the upstream safetensors named
     outside - rebuilds every file, compares sha256;
  4. measures what the float file costs under three coders (ours, zstd, ours after reading the values as bfloat16).
Every line that starts with GP is a result line; a jsonl file holds the per-file records."""
import hashlib, json, os, shutil, subprocess, sys, time, zipfile, urllib.request

CASES = {   # repository, file tags (None = every GGUF file), upstream repository with the same safetensors, matrix file, llama.cpp release
    0: ("bartowski/Llama-3.2-1B-Instruct-GGUF", ["f16", "Q8_0", "Q4_K_M"], "unsloth/Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct.imatrix", "b3821"),   # smoke
    1: ("bartowski/Llama-3.2-1B-Instruct-GGUF", None, "unsloth/Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct.imatrix", "b3821"),
    2: ("bartowski/Qwen2.5-1.5B-Instruct-GGUF", None, "Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct.imatrix", "b3772"),
}
W = os.environ.get("WORK", "/mnt/work")
REC = None


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def rec(**kw):
    REC.write(json.dumps(kw) + "\n"); REC.flush()


def tree_bytes(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def quantizer(tag, f16, probe_out):
    """llama-quantize of the release the uploader names: the official Linux x64 build; built from source at the same
    tag if that binary does not run on this CPU. Returns (path, how it was obtained)."""
    d = os.path.join(W, "llama-" + tag); os.makedirs(d, exist_ok=True); z = os.path.join(d, "bin.zip")
    how = "official release binary llama-%s-bin-ubuntu-x64.zip" % tag
    try:
        urllib.request.urlretrieve("https://github.com/ggml-org/llama.cpp/releases/download/%s/llama-%s-bin-ubuntu-x64.zip" % (tag, tag), z)
        zipfile.ZipFile(z).extractall(d); os.remove(z)
        q = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f == "llama-quantize"][0]
        os.chmod(q, 0o755); os.environ["LD_LIBRARY_PATH"] = os.path.dirname(q) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        t0 = time.time(); p = subprocess.run([q, f16, probe_out, "Q8_0"], capture_output=True, text=True)
        if p.returncode == 0 and os.path.exists(probe_out):
            print("llama-quantize %s: official binary runs here (probe Q8_0 in %.0f s)" % (tag, time.time() - t0), flush=True); os.remove(probe_out); return q, how
        print("official binary failed here (exit %d): %s" % (p.returncode, (p.stdout + p.stderr)[-300:].replace("\n", " | ")), flush=True)
    except Exception as e:
        print("official binary not usable: %r" % (e,), flush=True)
    src = os.path.join(W, "llama-src-" + tag); t0 = time.time()
    cmds = [["git", "clone", "-q", "--depth", "1", "--branch", tag, "https://github.com/ggml-org/llama.cpp", src],
            ["cmake", "-S", src, "-B", src + "/build", "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF", "-DBUILD_SHARED_LIBS=OFF"],
            ["cmake", "--build", src + "/build", "--target", "llama-quantize", "-j", str(os.cpu_count())]]
    for c in cmds:
        p = subprocess.run(c, capture_output=True, text=True)
        if p.returncode: raise SystemExit("building llama-quantize %s failed at %s: %s" % (tag, c[0:2], (p.stdout + p.stderr)[-600:]))
    q = [os.path.join(r, f) for r, _, fs in os.walk(src + "/build") for f in fs if f == "llama-quantize"][0]
    print("llama-quantize %s built from source here in %.0f s" % (tag, time.time() - t0), flush=True)
    return q, "built on the runner from tag %s (default flags, gcc)" % tag


def run(cmd, **kw):
    t0 = time.time(); p = subprocess.run(cmd, capture_output=True, text=True, **kw); return p, time.time() - t0


def gp_side(case, d, paths, names, shas, tot, q):
    """ggufpacker: pack the directory, rebuild every file one by one, compare sha256"""
    pk = os.path.join(W, "gp.ggufpack")
    p, tp = run(["ggufpacker", "pack", d, "-o", pk, "--llama-quantize", q])
    if p.returncode or not os.path.isdir(pk):
        print("GP case %d ggufpacker pack FAILED (exit %d) after %.0f s: %s" % (case, p.returncode, tp, (p.stdout + p.stderr)[-1500:]), flush=True); return None
    nb = tree_bytes(pk)
    st, _ = run(["ggufpacker", "stats", pk])
    print("ggufpacker stats:\n" + "\n".join(l[:200] for l in (st.stdout + st.stderr).splitlines()[:70]), flush=True)
    big = sorted(((os.path.getsize(os.path.join(r, f)), os.path.relpath(os.path.join(r, f), pk)) for r, _, fs in os.walk(pk) for f in fs), reverse=True)[:6]
    print("largest pack members: " + "; ".join("%s %.1f MB" % (n, s / 1e6) for s, n in big), flush=True)
    out = os.path.join(W, "gp_out"); os.makedirs(out, exist_ok=True); tu = 0.0; ok = 0
    for n in names:
        o = os.path.join(out, n); p, t = run(["ggufpacker", "unpack", pk, n, "-o", o, "--llama-quantize", q]); tu += t
        got = sha(o) if os.path.exists(o) else None; same = got == shas[n]; ok += same
        rec(case=case, tool="ggufpacker", file=n, bytes=os.path.getsize(os.path.join(d, n)), sha256_original=shas[n], sha256_rebuilt=got, identical=same, rebuild_sec=round(t, 1))
        if not same: print("  ggufpacker rebuild of %s: %s | %s" % (n, "MISMATCH" if got else "no file", (p.stdout + p.stderr)[-300:].replace("\n", " | ")), flush=True)
        if os.path.exists(o): os.remove(o)
    shutil.rmtree(out, ignore_errors=True); shutil.rmtree(pk, ignore_errors=True)
    print("GP case %d ggufpacker %s: %d files %.3f GB -> %.3f GB = %.2f %% | pack %.0f s (%.0f MB/s), rebuild %.0f s (%.0f MB/s) | sha256-identical %d of %d"
          % (case, subprocess.run(["ggufpacker", "--version"], capture_output=True, text=True).stdout.strip(), len(names), tot / 1e9, nb / 1e9, 100.0 * nb / tot, tp, tot / 1e6 / tp, tu, tot / 1e6 / tu, ok, len(names)), flush=True)
    return nb


def our_side(case, label, paths, imp, ext, shas, tot, mx):
    """mlcodec.gguf_repo: one container, rebuild everything, compare sha256. tot = bytes of the GGUF files + the matrix."""
    from mlcodec import gguf_repo as G
    box = os.path.join(W, "ours.fdlg"); out = os.path.join(W, "ours_out")
    t0 = time.time(); r = G.pack(paths, box, log=lambda s: None, external=ext, imatrix=imp); tp = time.time() - t0; nb = os.path.getsize(box)
    with open(box, "rb") as fh: man = G._manifest(fh)
    inside = "the matrix is inside the container (%d bytes of it)" % man["imatrix"]["size"] if man.get("imatrix") else "NO matrix in the container"
    t0 = time.time(); G.unpack(box, out, log=lambda s: None, external=ext); tu = time.time() - t0; ok = 0
    pct = {x["file"]: x["pct"] for x in r["files"]}
    for p in paths:
        n = os.path.basename(p); o = os.path.join(out, n); got = sha(o) if os.path.exists(o) else None; same = got == shas[n]; ok += same
        rec(case=case, tool="mlcodec " + label, file=n, bytes=os.path.getsize(p), sha256_original=shas[n], sha256_rebuilt=got, identical=same, pct_of_file=pct.get(n))
        if not same: print("  mlcodec rebuild of %s: %s" % (n, "MISMATCH" if got else "no file"), flush=True)
    shutil.rmtree(out, ignore_errors=True); os.remove(box)
    fl = [(n, v) for n, v in pct.items() if "f16" in n.lower() or "bf16" in n.lower()]
    print("GP case %d mlcodec %s: %d files %.3f GB -> %.3f GB = %.2f %% | pack %.0f s (%.0f MB/s), rebuild %.0f s (%.0f MB/s) | sha256-identical %d of %d | %s | float file at %s %% of itself"
          % (case, label, len(paths), tot / 1e9, nb / 1e9, 100.0 * nb / tot, tp, tot / 1e6 / tp, tu, tot / 1e6 / tu, ok, len(paths), inside, ", ".join("%.2f" % v for _, v in fl) or "-"), flush=True)
    return nb


def float_file(case, f16, tot):
    """What the float file costs: our 16-bit coder as it is, zstd, and our coder after reading each IEEE-half value as
    the bfloat16 value it equals (COMPUTED for the format: the transform runs here in numpy, it is not in the format)."""
    import numpy as np, zstandard, mlcodec
    from mlcodec import gguf_repo as G
    import mmap
    with open(f16, "rb") as fh: mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    raw = ours = bf = zs = 0; nval = nbad = nlow3 = 0; te = td = 0.0; zc = zstandard.ZstdCompressor(level=19, threads=os.cpu_count())
    for t in G._tensors(f16) or []:
        ty, off, nb = t[1], t[3], t[4]
        if ty != "F16": continue
        a = np.frombuffer(mm, np.uint16, nb // 2, off); raw += nb; nval += a.size
        t0 = time.time(); ours += len(mlcodec.compress(a.view(np.float16), level=1)); te += time.time() - t0
        zs += len(zc.compress(a.tobytes()))
        u = a.view(np.float16).astype(np.float32).view(np.uint32); okv = (u & 0xFFFF) == 0; nbad += int(a.size - okv.sum()); nlow3 += int(((a & 7) == 0).sum())
        b16 = (u >> 16).astype(np.uint16)
        blob = mlcodec.compress(mlcodec.as_bf16(b16.view(np.int16)), level=1); bf += len(blob) + 6 * int(a.size - okv.sum())    # 6 bytes an exception: position and value
        t0 = time.time(); back = mlcodec.decompress(blob, "bfloat16", b16.shape); td += time.time() - t0
        assert np.array_equal(np.asarray(back).view(np.uint16), b16)
        del a, u, b16, okv
    if not raw: print("GP case %d float file: no F16 tensors" % case); return
    print("GP case %d float file F16 tensors %.3f GB: ours, this build %.2f %% | zstd -19 %.2f %% | ours on the same values read as bfloat16 %.2f %% (computed for the format; %.4f %% of values are not bfloat16 values and are charged 6 bytes each) | low three bits zero in %.2f %% of values | compact encode %.0f MB/s"
          % (case, raw / 1e9, 100.0 * ours / raw, 100.0 * zs / raw, 100.0 * bf / raw, 100.0 * nbad / max(nval, 1), 100.0 * nlow3 / max(nval, 1), raw / 1e6 / te), flush=True)
    print("GP case %d float file: the change would move the whole repository by %.2f points of raw" % (case, 100.0 * (ours - bf) / tot), flush=True)


def main(case):
    global REC
    import mlcodec
    from huggingface_hub import HfApi, hf_hub_download
    repo, tags, up, imf, tag = CASES[case]; REC = open("gp_case%d.jsonl" % case, "w")
    info = HfApi().model_info(repo, files_metadata=True); pub = {s.rfilename: (s.lfs or {}).get("sha256") if s.lfs else None for s in info.siblings}
    names = [n for n in pub if n.lower().endswith(".gguf") and "mmproj" not in n.lower()]
    if tags is not None:
        pick = []
        for t in tags:
            m = [n for n in names if n.lower().endswith("-" + t.lower() + ".gguf")]
            if len(m) != 1: raise SystemExit("case %d: tag %s matches %d files of %s (%s) - stopped" % (case, t, len(m), repo, m))
            pick.append(m[0])
        names = pick
    if imf not in pub: raise SystemExit("case %d: no file %s in %s - stopped" % (case, imf, repo))
    d = os.path.join(W, "repo"); os.makedirs(d, exist_ok=True); t0 = time.time()
    for n in names + [imf]: hf_hub_download(repo, n, local_dir=d)
    shutil.rmtree(os.path.join(d, ".cache"), ignore_errors=True)                      # the directory must hold only the repository's files
    left = sorted(os.listdir(d))
    if left != sorted(names + [imf]): raise SystemExit("case %d: directory holds %s, expected %s - stopped" % (case, left, sorted(names + [imf])))
    paths = [os.path.join(d, n) for n in names]; imp = os.path.join(d, imf); shas = {}; bad = 0
    for n in names + [imf]:
        shas[n] = sha(os.path.join(d, n)); bad += pub[n] is not None and pub[n] != shas[n]
        rec(case=case, tool="download", file=n, bytes=os.path.getsize(os.path.join(d, n)), sha256_original=shas[n], sha256_hub=pub[n])
    tot = sum(os.path.getsize(os.path.join(d, n)) for n in names + [imf])
    print("case %d: %s | %d GGUF files + the matrix, %d bytes = %.3f GB, downloaded in %.0f s | %d files differ from the Hub's sha256 (must be 0) | mlcodec %s | %d cpus"
          % (case, repo, len(names), tot, tot / 1e9, time.time() - t0, bad, mlcodec.__version__, os.cpu_count()), flush=True)
    if bad: raise SystemExit("download does not match the Hub - stopped")
    f16 = [p for p in paths if p.lower().endswith("-f16.gguf")]
    if len(f16) != 1: raise SystemExit("case %d: %d float files - stopped" % (case, len(f16)))
    ups = [s.rfilename for s in HfApi().model_info(up).siblings if s.rfilename.endswith(".safetensors") and "adapter" not in s.rfilename.lower()]
    if not ups: raise SystemExit("no safetensors file in %s" % up)
    ext = [hf_hub_download(up, n, local_dir=os.path.join(W, "up")) for n in ups]
    for e in ext: rec(case=case, tool="outside reference", file=up + "/" + os.path.basename(e), bytes=os.path.getsize(e), sha256_original=sha(e))
    q, how = quantizer(tag, f16[0], os.path.join(W, "probe.gguf")); print("llama-quantize: %s | sha256 %s" % (how, sha(q)[:16]), flush=True)
    try: g = gp_side(case, d, paths, names + [imf], shas, tot, q)
    except Exception as e: g = None; print("GP case %d ggufpacker side raised %r" % (case, e), flush=True)
    a = our_side(case, "float file inside", paths, imp, [], shas, tot, imf)
    b = our_side(case, "upstream safetensors named outside", paths, imp, ext, shas, tot, imf)
    try: float_file(case, f16[0], tot)
    except Exception as e: print("GP case %d float-file measurement raised %r" % (case, e), flush=True)
    print("GP case %d SUMMARY %s, %.3f GB: ggufpacker %s | mlcodec float inside %.2f %% | mlcodec upstream outside %.2f %%"
          % (case, repo, tot / 1e9, "%.2f %%" % (100.0 * g / tot) if g else "failed", 100.0 * a / tot, 100.0 * b / tot), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
