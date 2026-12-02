"""Compress a Safetensors checkpoint with mlcodec, unpack it to a state_dict, and prove the round trip is bit-exact.

    python safetensors_exact.py pack model.safetensors [-b base.safetensors] [--compact]   # writes model.fdlt + model.fdlt.sha256
    python safetensors_exact.py verify model.fdlt [-b base.safetensors]                    # restores to a temp file, checks SHA-256
    python safetensors_exact.py unpack model.fdlt -o model.safetensors [-b base.safetensors]

The .fdlt format checks every coded block with its own 64-bit checksum; this wrapper adds the SHA-256 of the whole
original file (a sidecar `<file>.sha256` in `sha256sum` format) so anyone can check the restored file with standard
tools. Python use: pack(), unpack_state_dict(), verify(). Copyright (c) 2026 Sofia Budman."""
import argparse, hashlib, os, sys, tempfile, time
import mlcodec


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def pack(src, dst=None, base=None, level=0):
    """src .safetensors -> dst .fdlt (+ dst.sha256). Returns a dict with sizes, speed and the SHA-256."""
    dst = dst or os.path.splitext(src)[0] + ".fdlt"
    digest = sha256_file(src)
    t = time.perf_counter()
    coded, raw = mlcodec.compress_file(src, dst, base=base, level=level)
    sec = time.perf_counter() - t
    with open(dst + ".sha256", "w", encoding="ascii", newline="\n") as f:
        f.write("%s  %s\n" % (digest, os.path.basename(src)))
    return {"fdlt": dst, "sha256": digest, "raw_bytes": raw, "coded_bytes": coded,
            "ratio": coded / raw if raw else 1.0, "encode_MBps": raw / 1e6 / sec if sec > 0 else float("inf")}


def unpack_state_dict(fdlt, base=None):
    """dict name -> torch tensor (NumPy array without torch), exactly the stored values. BF16 comes back as torch.bfloat16."""
    return mlcodec.load_file(fdlt, base=base)


def unpack(fdlt, dst, base=None):
    """Write the original .safetensors file back; returns its SHA-256."""
    mlcodec.decompress_file(fdlt, dst, base=base)
    return sha256_file(dst)


def expected_sha256(fdlt):
    with open(fdlt + ".sha256", encoding="ascii") as f:
        return f.read().split()[0].lower()


def verify(fdlt, base=None, want=None):
    """Restore to a temporary file next to fdlt and compare its SHA-256 with `want` (default: the sidecar).
    Returns the digest; raises ValueError on any difference (mlcodec.DecodeError on a damaged block or wrong base)."""
    want = (want or expected_sha256(fdlt)).lower()
    fd, tmp = tempfile.mkstemp(suffix=".safetensors", dir=os.path.dirname(os.path.abspath(fdlt)))
    os.close(fd)
    try:
        got = unpack(fdlt, tmp, base=base)
    finally:
        os.remove(tmp)
    if got != want:
        raise ValueError("SHA-256 mismatch for %s: restored %s, expected %s" % (fdlt, got, want))
    return got


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["pack", "unpack", "verify"])
    p.add_argument("path")
    p.add_argument("-b", "--base", help="base model .safetensors the file is (or was) coded against")
    p.add_argument("-o", "--output")
    p.add_argument("--compact", action="store_true", help="smallest files (slower decode); default is the fast profile")
    a = p.parse_args(argv)
    if a.cmd == "pack":
        r = pack(a.path, a.output, a.base, level=1 if a.compact else 0)
        r["sha256_after_restore"] = verify(r["fdlt"], a.base)
        print("%(fdlt)s: %(coded_bytes)d of %(raw_bytes)d bytes (%(ratio).2f%%), encode %(encode_MBps).0f MB/s, "
              "SHA-256 %(sha256)s, restored file identical" % dict(r, ratio=100 * r["ratio"]))
    elif a.cmd == "unpack":
        out = a.output or os.path.splitext(a.path)[0] + ".safetensors"
        print(out, unpack(a.path, out, a.base))
    else:
        print("OK", verify(a.path, a.base))
    return 0


if __name__ == "__main__":
    sys.exit(main())
