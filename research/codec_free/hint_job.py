"""Whole repositories with and without the rebuild hint (pack(hints=True)): container size, pack and rebuild speed,
byte-identical rebuild. Cases of iqrepo_job.py (upstream weights and the repository's matrix named).
usage: hint_job.py <case>"""
import hashlib, os, shutil, sys, time
import iqrepo_job as Q
W = Q.W


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()


def main(case):
    import mlcodec
    from huggingface_hub import HfApi, hf_hub_download
    from mlcodec import gguf_repo as G, _ggufq as GQ
    repo, tags, up = Q.CASES[case][:3]; imf = Q.CASES[case][3] if len(Q.CASES[case]) > 3 else None
    names = [s.rfilename for s in HfApi().model_info(repo).siblings if s.rfilename.lower().endswith(".gguf") and "mmproj" not in s.rfilename.lower()]
    pick = names if tags is None else [n for t in tags for n in names if n.lower().endswith(t.lower() + ".gguf")]
    dl = os.path.join(W, "dl"); t0 = time.time(); paths = [hf_hub_download(repo, n, local_dir=dl) for n in pick]
    ext = []
    if up:
        ups = [s.rfilename for s in HfApi().model_info(up).siblings if s.rfilename.endswith(".safetensors") and "adapter" not in s.rfilename.lower()]
        ext = [hf_hub_download(up, n, local_dir=os.path.join(W, "up")) for n in ups]
    imp = hf_hub_download(repo, imf, local_dir=os.path.join(W, "imx")) if imf else None
    tot = sum(os.path.getsize(p) for p in paths); want = {os.path.basename(p): sha(p) for p in paths}
    cb = 0
    for p in paths:
        for t in G._tensors(p) or []:
            if t[1] in GQ.HINT: cb += t[4]
    print("HJ case %d: %s | %d files, %.2f GB (IQ2 / IQ3 tensors %.2f GB, %.0f %%) | downloaded in %.0f s | %d cpus | build %s"
          % (case, repo, len(paths), tot / 1e9, cb / 1e9, 100.0 * cb / tot, time.time() - t0, os.cpu_count(), mlcodec.__version__), flush=True)
    for hints in (False, True):
        box = os.path.join(W, "h%d.fdlg" % hints); t0 = time.time(); G.pack(paths, box, log=lambda s: None, external=ext, imatrix=imp, hints=hints); tp = time.time() - t0; nb = os.path.getsize(box)
        hb = 0
        if hints:
            with open(box, "rb") as fh: man = G._manifest(fh)
            hb = sum(man["blobs"][sg["hint"]][1] for x in man["files"] for sg in x["segs"] if "hint" in sg)
        out = os.path.join(W, "out"); shutil.rmtree(out, ignore_errors=True); t0 = time.time(); G.unpack(box, out, log=lambda s: None, external=ext); tu = time.time() - t0
        same = sum(sha(os.path.join(out, n)) == h for n, h in want.items()); shutil.rmtree(out, ignore_errors=True)
        print("HJ case %d hints=%s: container %.0f MB = %.3f %% of raw (hints %.1f MB = %.1f %% of the IQ2 / IQ3 tensors) | pack %.0f s = %.1f MB/s | rebuild %.0f s = %.1f MB/s | byte-identical %d of %d"
              % (case, hints, nb / 1e6, 100.0 * nb / tot, hb / 1e6, 100.0 * hb / max(cb, 1), tp, tot / 1e6 / tp, tu, tot / 1e6 / tu, same, len(want)), flush=True)
        os.remove(box)


if __name__ == "__main__":
    main(int(sys.argv[1]))
