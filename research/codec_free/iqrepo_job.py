"""Codebook quant types on whole real files: this build against the build before it. PREDICTION_iqrepo.md
usage: iqrepo_job.py <case>          (this build; calls itself under the older build for the baseline)
       iqrepo_job.py base <out.json> <container> <file> ...     (run with PYTHONPATH = the older build)"""
import hashlib, json, os, shutil, subprocess, sys, time

CASES = {                                                          # repository, file tags (None = every GGUF file), upstream float repository or None
    0: ("unsloth/Qwen3.5-0.8B-GGUF", ["0.8B-BF16", "UD-IQ2_XXS", "UD-IQ2_M", "UD-IQ3_XXS", "UD-Q2_K_XL", "0.8B-IQ4_XS"], None),
    1: ("mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF", None, None),
    2: ("mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF", None, "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    3: ("mradermacher/Falcon-H1-0.5B-Instruct-i1-GGUF", None, None),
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
    repo, tags, up = CASES[case]; names = [s.rfilename for s in HfApi().model_info(repo).siblings if s.rfilename.lower().endswith(".gguf") and "mmproj" not in s.rfilename.lower()]
    pick = list(names) if tags is None else []
    for t in tags or []:
        m = [n for n in names if n.lower().endswith(t.lower() + ".gguf")]
        if len(m) != 1: raise SystemExit("case %d: tag %s matches %d files of %s (%s) - stopped" % (case, t, len(m), repo, m))
        pick.append(m[0])
    dl = os.path.join(W, "dl"); os.makedirs(dl, exist_ok=True); paths = []
    t0 = time.time()
    for n in pick: paths.append(hf_hub_download(repo, n, local_dir=dl))
    ext = [hf_hub_download(up, "model.safetensors", local_dir=os.path.join(W, "up"))] if up else []
    tot = sum(os.path.getsize(p) for p in paths)
    where = {os.path.basename(p): p for p in paths}
    print("case %d: %s | %d files, %.2f GB, downloaded in %.0f s | build %s" % (case, repo, len(paths), tot / 1e9, time.time() - t0, mlcodec.__version__), flush=True)
    # tensor bytes by type, per file
    types = {}
    for p in paths:
        by = {}
        for t in G._tensors(p) or []: by[t[1]] = by.get(t[1], 0) + t[4]
        types[os.path.basename(p)] = by
    box = os.path.join(W, "new.fdlg"); t0 = time.time(); r = G.pack(paths, box, log=lambda s: None, external=ext); tp = time.time() - t0; nb = os.path.getsize(box)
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
        print("  %-58s %7.1f MB | before %6.2f %% -> now %6.2f %% | %s" % (fn[-58:], sz / 1e6, o, x["pct"], "; ".join(cost) or "no codebook tensors"), flush=True)
    left = nb; print("  by type over the case: " + "; ".join("%s %.2f GB -> %.1f %% of itself (%.1f %% of the container)" % (k, v[0] / 1e9, 100.0 * v[1] / max(v[0], 1), 100.0 * v[1] / max(left, 1)) for k, v in sorted(agg.items())))
    print("IQREPO case %d: %.2f GB | before %.2f %% (pack %.0f MB/s) -> now %.2f %% | pack %.0f MB/s, rebuild %.0f MB/s | byte-identical %d of %d | %d cpus"
          % (case, tot / 1e9, 100.0 * old["box"] / tot if old else float("nan"), tot / 1e6 / old["sec"] if old else float("nan"), 100.0 * nb / tot, tot / 1e6 / tp, tot / 1e6 / tu, sum(same), len(same), os.cpu_count()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "base": base(sys.argv[2:])
    else: main(int(sys.argv[1]))
