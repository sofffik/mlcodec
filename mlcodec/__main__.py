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
--external names files the reader already has (a float GGUF or a quant of the base model from another repository, or
the model's original .safetensors files): they are used as references and are not stored in the container.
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

def _gguf(argv):
    """the gguf-* commands; returns the process exit code"""
    from . import gguf_repo as G
    cmd = argv[0]; q = argparse.ArgumentParser(prog="mlcodec " + cmd)
    q.add_argument("-t", "--threads", type=int)
    if cmd == "gguf-pack":
        q.add_argument("out"); q.add_argument("files", nargs="+"); q.add_argument("--external", nargs="*", default=[]); q.add_argument("--imatrix", default=None)
        q.add_argument("--laws", choices=["predict", "fast"], default="predict", help="fast: a little larger, rebuilds without the quantiser's scale search")
        q.add_argument("--hints", action="store_true", help="IQ2/IQ3 re-quantised tensors: store the winning scale candidates (3-11 %% of those tensors) for a 4-8x faster rebuild of them")
        a = q.parse_args(argv[1:]); t0 = time.time()
        r = G.pack(a.files, a.out, threads=a.threads, external=a.external, laws=a.laws, imatrix=a.imatrix, hints=a.hints)
        print("%d files, %.1f MB -> %.1f MB (%.2f %%) in %.1f s" % (len(r["files"]), r["total_in"] / 1e6, r["total_out"] / 1e6, 100.0 * r["total_out"] / max(r["total_in"], 1), time.time() - t0))
    elif cmd == "gguf-unpack":
        q.add_argument("container"); q.add_argument("out_dir"); q.add_argument("--name", nargs="*", default=None, help="only these files")
        q.add_argument("--external", nargs="*", default=[]); q.add_argument("--check-external", choices=["after", "first"], default="after")
        a = q.parse_args(argv[1:])
        try: G.unpack(a.container, a.out_dir, names=a.name, threads=a.threads, external=a.external, check_external=a.check_external)
        except ValueError as e: print("error: %s" % e, file=sys.stderr); return 1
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
    else:
        print("unknown command %s" % cmd, file=sys.stderr); return 2
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("gguf-"):
        from .gguf_repo import MissingZstandard
        try:
            code = _gguf(argv)
        except MissingZstandard as exc:
            sys.exit(str(exc))
        if code: sys.exit(code)
        return
    p = argparse.ArgumentParser(
        prog="mlcodec",
        description="lossless codec for machine-learning tensors (version %s)" % __version__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''GGUF commands (run mlcodec COMMAND --help for options):
  gguf-pack     store one or more GGUF files in a lossless archive
  gguf-unpack   restore files from an archive
  gguf-info     list files and required external references
  gguf-rank     rank candidate references by similarity

For packing and unpacking, run: python -m pip install "mlcodec[gguf]"''',
    )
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
            print("%.1f MB -> %.1f MB (%.1f%%); compress %.0f MB/s, decompress %.0f MB/s; restored file identical: %s" % (raw / 1e6, size / 1e6, 100 * size / raw, raw / 1e6 / (t1 - t0), raw / 1e6 / (t2 - t1), same))
            if not same: sys.exit(1)

if __name__ == "__main__": main()
