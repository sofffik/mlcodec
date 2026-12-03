"""Codebook quant types on whole real files: this build against the build before it. PREDICTION_iqrepo.md
usage: iqrepo_job.py <case>          (this build; calls itself under the older build for the baseline)
       iqrepo_job.py base <out.json> <container> <file> ...     (run with PYTHONPATH = the older build)"""
import hashlib, json, os, shutil, subprocess, sys, time

CASES = {                                                          # repository, file tags (None = every GGUF file), upstream float repository or None
    0: ("unsloth/Qwen3.5-0.8B-GGUF", ["0.8B-BF16", "UD-IQ2_XXS", "UD-IQ2_M", "UD-IQ3_XXS", "UD-Q2_K_XL", "0.8B-IQ4_XS"], None),
    1: ("mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF", None, None),
    2: ("mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF", None, "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    4: ("mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF", ["i1-Q6_K", "i1-IQ2_XXS", "i1-IQ2_S", "i1-IQ3_XXS", "i1-IQ3_M", "i1-Q4_K_M"], "Qwen/Qwen2.5-Coder-0.5B-Instruct"),   # which reference?
    3: ("mradermacher/Falcon-H1-0.5B-Instruct-i1-GGUF", None, None),
    # with the repository's own importance matrix (a 4th field): the same pack without and with it
    5: ("mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF", None, "Qwen/Qwen2.5-Coder-0.5B-Instruct", "imatrix.dat"),
    6: ("mradermacher/Qwen2.5-Coder-1.5B-Instruct-i1-GGUF", None, "Qwen/Qwen2.5-Coder-1.5B-Instruct", "imatrix.dat"),
    7: ("mradermacher/SmolLM2-1.7B-Instruct-i1-GGUF", None, "HuggingFaceTB/SmolLM2-1.7B-Instruct", "imatrix.dat"),
    8: ("mradermacher/Qwen2.5-Coder-0.5B-Instruct-GGUF", None, None),                 # static quants, their f16 in the repository
    9: ("bartowski/Qwen2.5-1.5B-Instruct-GGUF", None, None, "Qwen2.5-1.5B-Instruct.imatrix"),   # another uploader, his f16 and his matrix in the repository
    11: ("bartowski/Qwen2.5-1.5B-Instruct-GGUF", None, "Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct.imatrix"),   # case 9 with the upstream weights named as well
    12: ("unsloth/Qwen3.5-0.8B-GGUF", None, "Qwen/Qwen3.5-0.8B", "imatrix_unsloth.gguf_file"),   # a third uploader: its matrix (GGUF format) and the upstream weights
    13: ("bartowski/Qwen2.5-0.5B-Instruct-GGUF", None, "Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct.imatrix"),          # two benchmark repositories with their matrix
    14: ("bartowski/SmolLM2-360M-Instruct-GGUF", None, "HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M-Instruct.imatrix"),
    10: ("bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF", None, None, "fabriciocarraro_LFM3-1.7B-BR-imatrix.gguf"),   # a repository of 2026-11: GGUF-format matrix, bf16 in the repository, another architecture
}
W = os.environ.get("WORK", "/mnt/work")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def base(argv):
    from mlcodec import gguf_repo as G
    out, box = argv[0], argv[1]; a = json.load(open(argv[2]))
    t0 = time.time(); r = G.pack(a["paths"], box, log=lambda s: None, external=a["external"]); sec = time.time() - t0
    json.dump({"sec": sec, "box": os.path.getsize(box), "cbook": hasattr(G, "CBOOK"), "files": {x["file"]: [x["pct"], x.get("parts", {})] for x in r["files"]}}, open(out, "w")); os.remove(box)


def main(case):
    import mlcodec
    from huggingface_hub import HfApi, hf_hub_download
    from mlcodec import gguf_repo as G, _ggufq as GQ
    repo, tags, up = CASES[case][:3]; imf = CASES[case][3] if len(CASES[case]) > 3 else None; names = [s.rfilename for s in HfApi().model_info(repo).siblings if s.rfilename.lower().endswith(".gguf") and "mmproj" not in s.rfilename.lower()]
    pick = list(names) if tags is None else []
    for t in tags or []:
        m = [n for n in names if n.lower().endswith(t.lower() + ".gguf")]
        if len(m) != 1: raise SystemExit("case %d: tag %s matches %d files of %s (%s) - stopped" % (case, t, len(m), repo, m))
        pick.append(m[0])
    dl = os.path.join(W, "dl"); os.makedirs(dl, exist_ok=True); paths = []
    t0 = time.time()
    for n in pick: paths.append(hf_hub_download(repo, n, local_dir=dl))
    ext = []
    if up:                                                           # every safetensors file of the upstream repository, whatever its name
        ups = [s_.rfilename for s_ in HfApi().model_info(up).siblings if s_.rfilename.endswith(".safetensors") and "adapter" not in s_.rfilename.lower()]
        if not ups: raise SystemExit("no safetensors file in %s" % up)
        ext = [hf_hub_download(up, n_, local_dir=os.path.join(W, "up")) for n_ in ups]
    imp = hf_hub_download(repo, imf, local_dir=os.path.join(W, "imx")) if imf else None; kw = {"imatrix": imp} if imp else {}; nomx = None
    tot = sum(os.path.getsize(p) for p in paths)
    where = {os.path.basename(p): p for p in paths}
    print("case %d: %s | %d files, %.2f GB, downloaded in %.0f s | build %s" % (case, repo, len(paths), tot / 1e9, time.time() - t0, mlcodec.__version__), flush=True)
    # tensor bytes by type, per file
    types = {}
    for p in paths:
        by = {}
        for t in G._tensors(p) or []: by[t[1]] = by.get(t[1], 0) + t[4]
        types[os.path.basename(p)] = by
    box = os.path.join(W, "new.fdlg")
    if imp:                                                            # the same build without the matrix first
        t0 = time.time(); r0 = G.pack(paths, box, log=lambda s: None, external=ext); nomx = {"sec": time.time() - t0, "box": os.path.getsize(box), "files": {x["file"]: x["pct"] for x in r0["files"]}}; os.remove(box)
    t0 = time.time(); lg = []; r = G.pack(paths, box, log=lg.append, external=ext, **kw); tp = time.time() - t0; nb = os.path.getsize(box)
    for l in lg:
        if "upstream weights" in l or "importance matrix" in l: print(l[:300], flush=True)
    with open(box, "rb") as fh: man = G._manifest(fh)
    kinds = {}                                                         # which reference did each predicted quant tensor get, and what did it cost
    for x in man["files"]:
        for sg in x["segs"]:
            if sg.get("k") != "q": continue
            rf = man["files"][sg["rf"]]; kind = ("outside float" if rf.get("ext") else "inside " + str(sg.get("rt"))) + (", matrix law" if sg.get("lawp") == 4 else "")
            cost = sum(man["blobs"][sg[key]][1] for key in ("law", "res", "sg", "ld") if key in sg)
            a = kinds.setdefault((sg["ty"], kind), [0, 0, 0]); a[0] += 1; a[1] += sg["len"]; a[2] += cost
    for (ty, kind), (cnt, ln, cost) in sorted(kinds.items()): print("  reference of %-8s tensors: %-16s %4d tensors, %7.1f MB -> %5.1f %% of themselves" % (ty, kind, cnt, ln / 1e6, 100.0 * cost / max(ln, 1)), flush=True)
    out = os.path.join(W, "out"); t0 = time.time(); G.unpack(box, out, log=lambda s: None, external=ext); tu = time.time() - t0
    same = [sha(p) == sha(os.path.join(out, os.path.basename(p))) for p in paths]; shutil.rmtree(out); os.remove(box)
    bj = os.path.join(W, "base.json"); env = dict(os.environ, PYTHONPATH=os.path.join(W, "oldsite"))
    aj = os.path.join(W, "args.json"); json.dump({"paths": paths, "external": ext}, open(aj, "w"))
    pr = subprocess.run([sys.executable, os.path.abspath(__file__), "base", bj, os.path.join(W, "old.fdlg"), aj], env=env, capture_output=True, text=True)
    old = json.load(open(bj)) if os.path.exists(bj) else None
    if old is None: print("baseline failed: %s" % pr.stderr[-600:])
    else: print("baseline build knows the codebook coder: %s (must be False)" % old["cbook"])
    agg = {}                                                           # per type over the case: tensor bytes, coded bytes now
    for x in r["files"]:
        if x["file"] not in where: continue                            # the outside file
        fn = x["file"]; sz = os.path.getsize(where[fn]); by = types.get(fn, {}); tb = max(sum(by.values()), 1)
        cb = {k: v for k, v in by.items() if k in G.CBOOK or k.startswith("IQ1")}
        cost = []
        for k in sorted(cb):                                           # cost of each codebook type's tensors as a share of their own size
            c = sum(v for kk, v in x.get("parts", {}).items() if kk.split(" ")[-1] == k and not kk.startswith("_")) * sz / 100.0
            cost.append("%s %.0f %% of the file -> %.1f %% of itself" % (k, 100.0 * cb[k] / tb, 100.0 * c / max(cb[k], 1)))
            a = agg.setdefault(k, [0, 0.0]); a[0] += cb[k]; a[1] += c
        o = old["files"].get(fn, [float("nan")])[0] if old else float("nan")
        mid = (" -> without the matrix %6.2f %%" % nomx["files"].get(fn, float("nan"))) if nomx else ""
        print("  %-58s %7.1f MB | before %6.2f %%%s -> now %6.2f %% | %s" % (fn[-58:], sz / 1e6, o, mid, x["pct"], "; ".join(cost) or "no codebook tensors"), flush=True)
    left = nb; print("  by type over the case: " + "; ".join("%s %.2f GB -> %.1f %% of itself (%.1f %% of the container)" % (k, v[0] / 1e9, 100.0 * v[1] / max(v[0], 1), 100.0 * v[1] / max(left, 1)) for k, v in sorted(agg.items())))
    if nomx: print("  the same build without the matrix: %.2f %%, pack %.0f MB/s" % (100.0 * nomx["box"] / tot, tot / 1e6 / nomx["sec"]))
    print("IQREPO case %d: %.2f GB | before %.2f %% (pack %.0f MB/s) -> now %.2f %% | pack %.0f MB/s, rebuild %.0f MB/s | byte-identical %d of %d | %d cpus"
          % (case, tot / 1e9, 100.0 * old["box"] / tot if old else float("nan"), tot / 1e6 / old["sec"] if old else float("nan"), 100.0 * nb / tot, tot / 1e6 / tp, tot / 1e6 / tu, sum(same), len(same), os.cpu_count()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "base": base(sys.argv[2:])
    else: main(int(sys.argv[1]))
