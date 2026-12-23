# Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""Command line:
    mlcodec compress   model.safetensors [-b base.safetensors] [-o model.fdlt] [--compact | --storage MB/s] [-t threads]
    mlcodec decompress model.fdlt        [-b base.safetensors] [-o model.safetensors] [-t threads]
    mlcodec check      model.safetensors [-b base.safetensors]      compress, decompress, compare byte for byte, print size and speed
    mlcodec info       file.fdlt|file.fdls|checkpoint             show format, tensor counts and sizes
    mlcodec tensors    checkpoint                                 list tensor paths in a torch checkpoint
    mlcodec tensor     checkpoint --path model.w                 decode and hash one tensor (random access)
    mlcodec stream-compress raw.bin out.fdl4strm --dtype float32 --shape 1000x4096 [--ref base.bin]
    mlcodec stream-decompress in.fdl4strm raw.bin [--ref base.bin]
A repository of GGUF files as one container (every file is rebuilt byte for byte):
    mlcodec gguf-pack   out.fdlg a.gguf [b.gguf ...] [--external ref ...] [--imatrix imatrix.dat] [--laws fast] [--hints] [-t threads]
    mlcodec gguf-unpack in.fdlg out_dir [--name a.gguf ...] [--external ref ...] [--check-external first] [-t threads]
    mlcodec gguf-rank   a.gguf candidate.gguf [candidate.gguf ...]      which candidate is the nearest relative of a.gguf
    mlcodec gguf-info   in.fdlg                                         the files a container holds and the files it needs
Is a downloaded quant really made from the published weights? (exit code 0 exact, 1 differs, 2 incomplete, 3 error)
    mlcodec gguf-verify a.gguf --weights model.safetensors [...] | FOLDER | float.gguf [--imatrix M] [--json report.json]
Over the Hugging Face Hub (pip install "mlcodec[hub]"):
    mlcodec gguf-recipe out_dir a.gguf [...] --weights-repo ORG/NAME[@rev] [--imatrix M] [--no-hints]    a small folder to upload
    mlcodec gguf-pull   ORG/NAME | FOLDER [--to DIR] [--name a.gguf ...] [--gpu]     download it and the weights, rebuild the files
A whole folder of models (a lab's mirror), one container per model folder, originals never touched:
    mlcodec gguf-mirror  models_dir out_dir [--weights-dir D] [--laws fast] [--no-verify] [--no-find-weights] [-t threads]
        each model's float .safetensors are looked for elsewhere in the same folder (Hugging Face's cache keeps
        models--ORG--X-GGUF next to models--ORG--X); naming them takes a container from about 36 % to about 1 %.
        An importance matrix lying next to the quants (a file with "imatrix" in its name) is used by itself
    mlcodec gguf-restore out_dir --to DIR [--repo R] [--name a.gguf]     rebuild from the mirror, references supplied
--external names files the reader already has (a float GGUF or a quant of the base model from another repository, or
the model's original .safetensors files): they are used as references and are not stored in the container. A named
GGUF is also tried as the dictionary for the reference file's own header, which is what is left of a packed repo once
the weights are coded (18-32 % of the container): tokenizer tables are byte-identical across uploaders and across the
sizes of one family, and are nearly all of a header.
"""
import argparse, os, sys, time, tempfile
import numpy as np
from . import (st, __version__, torch_ckpt, _read_meta as _state_meta,
               stream_compress, stream_decompress, stream_info, _S_MAGIC)

def _info(path):
    with open(path, "rb") as f:
        magic = f.read(8)
    if magic == st.MAGIC:
        f, meta, hb = st._read_meta(path); f.close()
        raw = sum(t["len_raw"] for t in meta["tensors"])
        coded = sum(t["len"] for t in meta["tensors"])
        print("format: FDLT0001 (safetensors)")
        print("tensors: %d, base-relative: %s, raw: %.1f MB, coded: %.1f MB (%.1f%%)" %
              (len(meta["tensors"]), meta["base"], raw / 1e6, coded / 1e6, 100 * coded / raw if raw else 0))
    elif magic == b"FDLS0001":
        meta = _state_meta(path)
        print("format: FDLS0001 (state)")
        print("tensors: %d, delta tensors: %d" %
              (len(meta), sum(1 for e in meta if e.get("ref"))))
    elif magic == _S_MAGIC:
        d = stream_info(path)
        print("format: FDL4STRM version %d (streaming tensor)" % d["version"])
        print("dtype: %s, values: %d, block size: %d, blocks: %d, level: %d, reference: %s" %
              (d["dtype"], d["values"], d["block_size"], d["blocks"], d["level"], d["has_reference"]))
    elif magic == torch_ckpt.MAGIC:
        d = torch_ckpt.info(path)
        print("format: FDLT2CKP (torch checkpoint, version %d)" % d["version"])
        print("tensors: %d, delta tensors: %d, other values: %d" %
              (d["tensors"], d["delta_tensors"], d["other_values"]))
        print("raw: %.1f MB, coded: %.1f MB (%.1f%%)" %
              (d["raw_bytes"] / 1e6, d["coded_bytes"] / 1e6,
               100 * d["coded_bytes"] / d["raw_bytes"] if d["raw_bytes"] else 0))
    else:
        sys.exit("%s is not a recognised mlcodec file" % path)

class _VerifyParser(argparse.ArgumentParser):
    """wrong options end with 3: for gguf-verify 2 means INCOMPLETE"""
    def error(self, message):
        self.print_usage(sys.stderr); self.exit(3, "%s: error: %s\n" % (self.prog, message))


def _gguf(argv):
    """the gguf-* commands; returns the process exit code. A missing file or package and a damaged container are one line, not a traceback;
    gguf-verify then returns 3, so that 1 (DIFFERS) and 2 (INCOMPLETE) always are answers about the file"""
    import struct
    try: return _gguf_run(argv)
    except (ValueError, OSError, ImportError, struct.error) as e:
        print("error: %s" % e, file=sys.stderr); return 3 if argv[0] == "gguf-verify" else 1


def _gguf_run(argv):
    from . import gguf_repo as G
    cmd = argv[0]; q = (_VerifyParser if cmd == "gguf-verify" else argparse.ArgumentParser)(prog="mlcodec " + cmd)
    q.add_argument("-t", "--threads", type=int)
    if cmd == "gguf-pack":
        q.add_argument("out"); q.add_argument("files", nargs="+"); q.add_argument("--external", nargs="*", default=[]); q.add_argument("--imatrix", default=None)
        q.add_argument("--laws", choices=["predict", "fast"], default="predict", help="fast: a little larger, rebuilds without the quantiser's scale search")
        q.add_argument("--format2", action="store_true", help="allow container version 8 (not frozen): a little smaller on some files")
        q.add_argument("--hints", action="store_true", help="IQ2/IQ3 re-quantised tensors: store the winning scale candidates (3-11 %% of those tensors) for a 4-8x faster rebuild of them")
        a = q.parse_args(argv[1:]); t0 = time.time()
        r = G.pack(a.files, a.out, threads=a.threads, external=a.external, laws=a.laws, imatrix=a.imatrix, hints=a.hints, format2=a.format2)
        print("%d files, %.1f MB -> %.1f MB (%.2f %%) in %.1f s" % (len(r["files"]), r["total_in"] / 1e6, r["total_out"] / 1e6, 100.0 * r["total_out"] / max(r["total_in"], 1), time.time() - t0))
    elif cmd == "gguf-unpack":
        q.add_argument("container"); q.add_argument("out_dir"); q.add_argument("--name", nargs="*", default=None, help="only these files")
        q.add_argument("--external", nargs="*", default=[]); q.add_argument("--check-external", choices=["after", "first"], default="after")
        q.add_argument("--overwrite", action="store_true", help="replace a different file that has the same name; without it that is an error")
        q.add_argument("--gpu", action="store_true", help="run the law searches and code decode on an NVIDIA GPU (needs CuPy); the same bytes")
        a = q.parse_args(argv[1:])
        G.unpack(a.container, a.out_dir, names=a.name, threads=a.threads, external=a.external, check_external=a.check_external, gpu=a.gpu, overwrite=a.overwrite)
    elif cmd == "gguf-rank":
        q.add_argument("file"); q.add_argument("candidates", nargs="+"); a = q.parse_args(argv[1:])
        for share, c in G.rank_external(a.file, a.candidates, threads=a.threads): print("%.4f  %s" % (share, c))
    elif cmd == "gguf-info":
        q.add_argument("container"); a = q.parse_args(argv[1:])
        with open(a.container, "rb") as f: man = G._manifest(f)
        print("format: GGUF repository container, version %d, %d bytes" % (man["version"], os.path.getsize(a.container)))
        for x in man["files"]:
            if x.get("ext"): print("  needs  %-56s %14d bytes  sha256 %s  (not stored: supply it with --external)" % (x["name"], x["size"], x["sha256"]))
            else: print("  holds  %-56s %14d bytes  sha256 %s" % (x["name"], x["size"], x["sha256"]))
    elif cmd == "gguf-verify":
        q.add_argument("file", help="the .gguf under test"); q.add_argument("--weights", nargs="+", required=True, help="its float weights: .safetensors files, a folder of them, or a float .gguf")
        q.add_argument("--imatrix", default=None, help="the importance matrix (default: one lying next to the file)"); q.add_argument("--json", default=None, help="write the full report here")
        from .gguf_verify import main_verify
        return main_verify(q.parse_args(argv[1:]))
    elif cmd == "gguf-recipe":
        q.add_argument("out_dir"); q.add_argument("files", nargs="+"); q.add_argument("--weights-repo", required=True, help="the model on the Hugging Face Hub, ORG/NAME[@revision]")
        q.add_argument("--imatrix", default=None); q.add_argument("--no-hints", action="store_true", help="a smaller container for the IQ types, about half as fast to rebuild"); a = q.parse_args(argv[1:])
        from . import gguf_hub
        gguf_hub.recipe(a.out_dir, a.files, a.weights_repo, imatrix=a.imatrix, hints=not a.no_hints, threads=a.threads)
    elif cmd == "gguf-pull":
        q.add_argument("source", help="a Hub repository ORG/NAME[@revision] or a folder with mlcodec.json"); q.add_argument("--to", default="."); q.add_argument("--name", nargs="*", default=None)
        q.add_argument("--gpu", action="store_true"); q.add_argument("--overwrite", action="store_true", help="replace a different file that has the same name; without it that is an error"); a = q.parse_args(argv[1:])
        from . import gguf_hub
        gguf_hub.pull(a.source, a.to, names=a.name, gpu=a.gpu, threads=a.threads, overwrite=a.overwrite)
    elif cmd == "gguf-mirror":
        q.add_argument("models_dir"); q.add_argument("out_dir")
        q.add_argument("--weights-dir", default=None, help="where the models' float .safetensors live, as <weights-dir>/<model folder>/")
        q.add_argument("--laws", choices=["predict", "fast"], default="predict")
        q.add_argument("--format2", action="store_true", help="allow container version 8 (not frozen): a little smaller on some files")
        q.add_argument("--no-verify", action="store_true", help="skip the rebuild-and-compare pass (it doubles the time, and it is the whole trust question)")
        q.add_argument("--no-find-weights", action="store_true", help="do not look for each model's float .safetensors elsewhere in the folder")
        a = q.parse_args(argv[1:]); return _mirror(G, a)
    elif cmd == "gguf-restore":
        q.add_argument("out_dir"); q.add_argument("--to", required=True); q.add_argument("--repo", default=None); q.add_argument("--name", nargs="*", default=None); q.add_argument("--overwrite", action="store_true", help="replace a different file that has the same name; without it that is an error")
        a = q.parse_args(argv[1:]); return _restore(G, a)
    else:
        print("unknown command %s" % cmd, file=sys.stderr); return 2
    return 0


def _groups(models_dir):
    """every folder that directly holds .gguf files -> (name, root, [gguf paths], [.safetensors paths in the same tree])"""
    out = []
    for root, dirs, names in os.walk(models_dir):
        dirs.sort()
        g = sorted(os.path.join(root, n) for n in sorted(names) if n.endswith(".gguf"))
        if not g: continue
        st = []
        for r2, _d2, n2 in os.walk(root):
            st += sorted(os.path.join(r2, n) for n in sorted(n2) if n.endswith(".safetensors"))
        rel = os.path.relpath(root, models_dir)
        out.append((("." if rel == "." else rel).replace(os.sep, "__"), root, g, st))
    return out


def _model_name(path, models_dir):
    """the model's own name from a folder of quants: Hugging Face's cache folder models--ORG--NAME, else the
    folder name; the -GGUF that uploaders add to a quant repository is dropped"""
    parts = os.path.relpath(path, models_dir).split(os.sep)
    name = next((q.split("--")[-1] for q in parts if q.startswith("models--") and "--" in q[8:]), None)
    if name is None:
        name = next((q for q in parts if q not in (".", "snapshots") and not _looks_sha(q)), None)
    if not name: return None
    low = name.lower()
    for suf in ("-gguf", ".gguf", "-gguf-quants"):
        if low.endswith(suf): name = name[: -len(suf)]; break
    return name or None


def _looks_sha(q):
    return len(q) >= 32 and all(c in "0123456789abcdef" for c in q.lower())


def _find_weights(models_dir, group_root, want):
    """the float .safetensors of model `want`, in another folder of the same mirror. Hugging Face's cache keeps a
    quant repository and its base model side by side under different names (models--bartowski--X-GGUF next to
    models--ORG--X), so the weights that take a container from ~36 % to ~1 % are one folder away and were being
    missed. Only an exact name match counts; of several uploaders the largest set of weights wins."""
    cands = {}
    for root, dirs, names in os.walk(models_dir):
        dirs.sort()
        if os.path.abspath(root).startswith(os.path.abspath(group_root)): continue
        st = sorted(os.path.join(root, n) for n in sorted(names) if n.endswith(".safetensors"))
        if not st: continue
        nm = _model_name(root, models_dir)
        if nm and nm.lower() == want.lower():
            key = os.path.abspath(root)
            cands[key] = cands.get(key, []) + st
    if not cands: return [], None
    best = max(cands, key=lambda k: sum(os.path.getsize(p) for p in cands[k]))
    return cands[best], best


def _find_matrix(root):
    """the importance-matrix file next to a folder's quants (imatrix.dat, *.imatrix, *imatrix*.gguf, unsloth's *.gguf_file), or
    None. Of several, the one with the most tensors; a file that does not parse as a matrix is passed over"""
    from . import imatrix
    best = None
    for n in sorted(os.listdir(root)):
        p = os.path.join(root, n)
        if "imatrix" not in n.lower() or not os.path.isfile(p) or os.path.getsize(p) > 1 << 30: continue
        with open(p, "rb") as f: m = imatrix.parse(f.read())
        if m and (best is None or len(m) > best[0]): best = (len(m), p)
    return best and best[1]


def _mirror(G, a):
    """pack every model folder into its own container, verify it, and record what each container leans on"""
    import hashlib, json, shutil, tempfile
    groups = _groups(a.models_dir)
    if not groups: print("no .gguf files under %s" % a.models_dir, file=sys.stderr); return 1
    os.makedirs(a.out_dir, exist_ok=True)
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
        return h.hexdigest()
    man = {"version": 1, "models_dir": os.path.abspath(a.models_dir), "repos": {}}
    tot_in = tot_out = 0; bad = 0
    print("%-34s %12s %12s %7s %8s %8s" % ("model folder", "raw MB", "container", "%", "pack s", "check s"))
    for name, root, files, st in groups:
        ext = list(st)
        want = _model_name(root, a.models_dir)
        if want and not a.no_find_weights:
            found, where = _find_weights(a.models_dir, root, want)
            if found:
                ext += found
                print("   %s: float weights found in %s (%d file(s))" % (want, os.path.relpath(where, a.models_dir), len(found)))
        if a.weights_dir:
            d = os.path.join(a.weights_dir, name.replace("__", os.sep))
            if os.path.isdir(d):
                for r2, _d2, n2 in os.walk(d):
                    ext += sorted(os.path.join(r2, n) for n in sorted(n2) if n.endswith(".safetensors"))
        ext = [p for p in dict.fromkeys(ext) if p not in files]
        box = os.path.join(a.out_dir, name + ".fdlg")
        imx = _find_matrix(root)
        if imx: print("   %s: importance matrix %s" % (name, os.path.basename(imx)))
        t0 = time.time()
        try:
            r = G.pack(files, box, threads=a.threads, external=ext, laws=a.laws, imatrix=imx, format2=a.format2)
        except Exception as e:
            print("%-34s  PACK FAILED: %s" % (name[:34], e), file=sys.stderr); bad += 1; continue
        t_pack = time.time() - t0; t_chk = 0.0; ok = None
        if not a.no_verify:
            t1 = time.time(); tmp = tempfile.mkdtemp(prefix="mlcmirror")
            try:
                G.unpack(box, tmp, threads=a.threads, external=ext)
                ok = all(sha(os.path.join(tmp, os.path.basename(p))) == sha(p) for p in files)
            except Exception as e:
                ok = False; print("  %s: rebuild failed: %s" % (name, e), file=sys.stderr)
            finally: shutil.rmtree(tmp, ignore_errors=True)
            t_chk = time.time() - t1
            if not ok:
                bad += 1; print("%-34s  REBUILD NOT BYTE-IDENTICAL - container kept for inspection" % name[:34], file=sys.stderr); continue
        tot_in += r["total_in"]; tot_out += r["total_out"]
        man["repos"][name] = {"container": os.path.basename(box), "files": [os.path.basename(p) for p in files],
                              "needs": [{"path": os.path.abspath(p), "sha256": sha(p)} for p in ext],
                              "raw": r["total_in"], "stored": r["total_out"], "verified": bool(ok)}
        print("%-34s %12.1f %12.1f %6.2f%% %8.1f %8.1f" % (name[:34], r["total_in"] / 1e6, r["total_out"] / 1e6,
              100.0 * r["total_out"] / max(r["total_in"], 1), t_pack, t_chk))
    with open(os.path.join(a.out_dir, "MIRROR.json"), "w") as f: json.dump(man, f, indent=1)
    need = sorted({n["path"] for v in man["repos"].values() for n in v["needs"]})
    print(os.linesep + "%d model folders, %.1f MB -> %.1f MB (%.2f %%)" % (len(man["repos"]), tot_in / 1e6, tot_out / 1e6, 100.0 * tot_out / max(tot_in, 1)))
    if need:
        print("KEEP THESE %d reference files, or the containers cannot be unpacked (they are NOT stored inside):" % len(need))
        for p in need[:10]: print("   %s" % p)
        if len(need) > 10: print("   ... and %d more, all listed in %s" % (len(need) - 10, os.path.join(a.out_dir, "MIRROR.json")))
    print("Your .gguf files were not touched or deleted. Delete them only after you have restored and checked a container yourself.")
    if bad: print("%d model folders did NOT come back byte-identical and are not in MIRROR.json" % bad, file=sys.stderr)
    return 1 if bad else 0


def _restore(G, a):
    """rebuild files from a mirror, supplying each container's recorded reference files"""
    import json
    mp = os.path.join(a.out_dir, "MIRROR.json")
    if not os.path.exists(mp): print("no MIRROR.json in %s" % a.out_dir, file=sys.stderr); return 1
    with open(mp) as f: man = json.load(f)
    if a.repo and a.repo not in man["repos"]: print("mirror has no model folder %r" % a.repo, file=sys.stderr); return 1
    repos = {a.repo: man["repos"][a.repo]} if a.repo else man["repos"]
    rc = 0; lost = sorted(set(a.name or ()) - {f for v in repos.values() for f in v["files"]})
    if lost: print("the mirror does not hold %s" % ", ".join(lost), file=sys.stderr); return 1
    for name, v in repos.items():
        names = [f for f in a.name if f in v["files"]] if a.name else None
        if names == []: continue
        miss = [n["path"] for n in v["needs"] if not os.path.exists(n["path"])]
        if miss:
            print("%s: missing reference file(s), cannot rebuild:" % name, file=sys.stderr)
            for p in miss: print("   %s" % p, file=sys.stderr)
            rc = 1; continue
        try:
            G.unpack(os.path.join(a.out_dir, v["container"]), a.to, names=names, threads=a.threads, overwrite=a.overwrite,
                     external=[n["path"] for n in v["needs"]])
            print("%s -> %s" % (name, a.to))
        except (ValueError, FileExistsError) as e:
            print("%s: %s" % (name, e), file=sys.stderr); rc = 1
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("gguf-"):
        code = _gguf(argv)
        if code: sys.exit(code)
        return
    p = argparse.ArgumentParser(prog="mlcodec", description="lossless codec for machine-learning tensors (version %s)" % __version__)
    p.add_argument("command", choices=["compress", "decompress", "check", "info", "tensors", "tensor",
                                       "stream-compress", "stream-decompress"]); p.add_argument("file"); p.add_argument("out", nargs="?")
    p.add_argument("-b", "--base", help="safetensors file of the base model / previous checkpoint"); p.add_argument("-o", "--output")
    p.add_argument("--path", help="tensor path for the 'tensor' command, e.g. model.w or optimizer.m.0")
    p.add_argument("--dtype", help="streaming tensor dtype: float32, float16 or bfloat16")
    p.add_argument("--shape", help="streaming tensor shape, e.g. 4096x4096 (or a single value)")
    p.add_argument("--block-values", type=int, help="streaming block size in values (default 1048576)")
    p.add_argument("--ref", help="raw reference file for streaming delta compression/decompression")
    p.add_argument("-t", "--threads", type=int); p.add_argument("--compact", action="store_true", help="smaller files, slower decoding")
    p.add_argument("--storage", type=float, metavar="MB_PER_S", help="profile auto: per block, whichever of fast / compact loads faster from storage of this speed")
    a = p.parse_args(argv); level = 1 if a.compact else 0
    if a.storage is not None:
        if a.compact: p.error("--storage and --compact exclude each other")
        if a.command.startswith("stream"): p.error("--storage is not available for stream-compress")
        level = "auto:%g" % a.storage
    if a.command == "compress":
        out = a.output or os.path.splitext(a.file)[0] + ".fdlt"; t0 = time.perf_counter(); size, raw = st.compress_file(a.file, out, a.base, a.threads, level); dt = time.perf_counter() - t0
        print("%s: %.1f MB -> %.1f MB (%.1f%%) in %.2f s (%.0f MB/s)" % (out, raw / 1e6, size / 1e6, 100 * size / raw, dt, raw / 1e6 / dt))
    elif a.command == "decompress":
        out = a.output or os.path.splitext(a.file)[0] + ".safetensors"
        if os.path.exists(out) and not a.output: sys.exit("%s exists; give -o to choose the output name" % out)
        t0 = time.perf_counter(); size = st.decompress_file(a.file, out, a.base, a.threads); dt = time.perf_counter() - t0
        print("%s: %.1f MB in %.2f s (%.0f MB/s)" % (out, size / 1e6, dt, size / 1e6 / dt))
    elif a.command == "info":
        _info(a.file)
    elif a.command == "tensors":
        for t in torch_ckpt.list_tensors(a.file):
            print("%s  %s  %s  %s" % (".".join(str(x) for x in t["path"]), t["dtype"],
                                      "x".join(str(x) for x in t["shape"]),
                                      "delta" if t["delta"] else "single"))
    elif a.command == "tensor":
        if not a.path:
            sys.exit("tensor needs --path; run 'mlcodec tensors FILE' first")
        t = torch_ckpt.load_tensor(a.file, a.path)
        import hashlib
        a2 = torch_ckpt._as_numpy(t)[0]
        print("%s: %s %s, %d bytes, blake2b=%s" % (a.path, a2.dtype, a2.shape, a2.nbytes,
              hashlib.blake2b(memoryview(np.ascontiguousarray(a2)).cast("B"), digest_size=8).hexdigest()))
    elif a.command == "stream-compress":
        if not a.dtype or not a.shape:
            sys.exit("stream-compress needs --dtype and --shape")
        shape = tuple(int(x) for x in a.shape.replace("x", ",").replace(",", " ").split())
        if not shape or any(x < 1 for x in shape):
            sys.exit("--shape must be positive dimensions, e.g. 4096x4096")
        out = a.output or a.out or a.file + ".fdl4strm"
        block = a.block_values if a.block_values is not None else None
        t0 = time.perf_counter()
        kwargs = {"ref": a.ref, "level": level}
        if block is not None: kwargs["block_values"] = block
        coded, raw = stream_compress(a.file, out, a.dtype, shape, **kwargs)
        dt = time.perf_counter() - t0
        print("%s: %.1f MB -> %.1f MB (%.1f%%) in %.2f s (%.0f MB/s)" %
              (out, raw / 1e6, coded / 1e6, 100 * coded / raw, dt, raw / 1e6 / dt))
    elif a.command == "stream-decompress":
        info = stream_info(a.file)
        out = a.output or a.out or os.path.splitext(a.file)[0] + ".bin"
        if os.path.exists(out) and not a.output:
            sys.exit("%s exists; give -o to choose the output name" % out)
        t0 = time.perf_counter()
        size, coded = stream_decompress(a.file, out, info["dtype"], (info["values"],), a.ref)
        dt = time.perf_counter() - t0
        print("%s: %.1f MB in %.2f s (%.0f MB/s)" % (out, size / 1e6, dt, size / 1e6 / dt))
    else:
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "c.fdlt"); r = os.path.join(d, "r.safetensors")
            t0 = time.perf_counter(); size, raw = st.compress_file(a.file, c, a.base, a.threads, level); t1 = time.perf_counter(); st.decompress_file(c, r, a.base, a.threads); t2 = time.perf_counter()
            same = st.sha256(r) == st.sha256(a.file)
            print("%.1f MB -> %.1f MB (%.1f%%); file to file, disk included: compress %.0f MB/s, decompress %.0f MB/s; restored file identical: %s" % (raw / 1e6, size / 1e6, 100 * size / raw, raw / 1e6 / (t1 - t0), raw / 1e6 / (t2 - t1), same))
            if not same: sys.exit(1)

if __name__ == "__main__": main()
