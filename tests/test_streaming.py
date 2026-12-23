"""Direct-run tests for file-to-file streaming compression.

No third-party dependencies beyond numpy and the built fdl4 library. Run with::

    python tests/test_streaming.py
"""
import hashlib
import os
import struct
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import mlcodec  # noqa: E402

PASS = 0


def check(label, condition, detail=""):
    global PASS
    if condition:
        PASS += 1
        print("[PASS] %s%s" % (label, (" - " + detail) if detail else ""))
    else:
        raise AssertionError("%s %s" % (label, detail))


def digest(path):
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_raw(path, a):
    with open(path, "wb") as f:
        f.write(np.ascontiguousarray(a).tobytes())


def read_raw(path, dtype, n):
    return np.fromfile(path, dtype=mlcodec._np_dtype(dtype), count=n)


def test_roundtrip(root, dtype, n, block_values, seed, delta=False):
    rng = np.random.default_rng(seed)
    if dtype == "float32":
        base = (rng.standard_normal(n) * 0.02).astype(np.float32)
    elif dtype == "float16":
        base = rng.standard_normal(n).astype(np.float16)
    else:  # bfloat16 bit patterns, stored as int16
        base = rng.integers(0, 65536, size=n, dtype=np.uint16).view(np.int16)

    target = base
    ref_path = None
    if delta:
        if dtype != "float32":
            raise ValueError("delta test uses float32")
        target = (base * np.float32(1.0003) +
                  rng.standard_normal(n).astype(np.float32) * np.float32(1e-4)).astype(np.float32)
        ref_path = os.path.join(root, "ref_%s_%d.bin" % (dtype, seed))
        write_raw(ref_path, base)

    raw_path = os.path.join(root, "raw_%s_%d.bin" % (dtype, seed))
    coded_path = os.path.join(root, "coded_%s_%d.fdl4" % (dtype, seed))
    restored_path = os.path.join(root, "restored_%s_%d.bin" % (dtype, seed))
    write_raw(raw_path, target)

    coded, raw = mlcodec.stream_compress(raw_path, coded_path, dtype, (n,),
                                         ref=ref_path, block_values=block_values)
    got, raw2 = mlcodec.stream_decompress(coded_path, restored_path, dtype, (n,),
                                          ref=ref_path)
    label = "%s n=%d block=%d%s" % (dtype, n, block_values, " delta" if delta else "")
    expected = n * (2 if dtype != "float32" else 4)
    check(label + " sizes", coded == os.path.getsize(coded_path) == raw2 and
          got == raw == expected,
          "coded=%d/%d/%d decoded=%d raw=%d expected=%d" %
          (coded, os.path.getsize(coded_path), raw2, got, raw, expected))
    check(label + " bit-exact", digest(raw_path) == digest(restored_path))
    check(label + " dtype preserved", read_raw(restored_path, dtype, n).dtype ==
          mlcodec._np_dtype(dtype))
    if delta:
        info = mlcodec.stream_info(coded_path)
        check(label + " metadata", info["has_reference"] and info["dtype"] == dtype,
              str(info))
    elif dtype == "bfloat16":
        check("bfloat16 metadata", mlcodec.stream_info(coded_path)["dtype"] == "bfloat16")


def test_compatibility(root):
    rng = np.random.default_rng(9876)
    a = (rng.standard_normal(50000) * 0.02).astype(np.float32)
    raw_path = os.path.join(root, "compat_raw.bin")
    stream_path = os.path.join(root, "compat_stream.fdl4strm")
    write_raw(raw_path, a)
    mlcodec.stream_compress(raw_path, stream_path, "float32", a.shape)

    with open(stream_path, "rb") as f:
        streamed = f.read()
    entry = streamed[mlcodec._S_HDR:mlcodec._S_HDR + mlcodec._S_IDX]
    at, length, count = struct.unpack_from("<QII", entry)
    payload = streamed[at:at + length]
    in_memory = mlcodec.compress(a)
    start = mlcodec._HDR + mlcodec._IDX_BY_VERSION[in_memory[6]]     # one block: header, one index entry, payload
    check("streaming payload equals in-memory encoder",
          count == a.size and payload == in_memory[start:start + length],
          "%d vs %d payload bytes" % (length, len(in_memory) - start))
    check("streaming digest matches payload",
          entry[16:32] == mlcodec._digest(payload))
    check("stream metadata", mlcodec.stream_info(stream_path) == {
        "format": "FDL4STRM", "version": 1, "dtype": "float32", "values": a.size,
        "block_size": a.size, "blocks": 1, "level": 0, "has_reference": False})

    restored = os.path.join(root, "compat_restored.bin")
    mlcodec.stream_decompress(stream_path, restored, "float32", a.shape)
    check("stream decoder is bit-exact", digest(raw_path) == digest(restored))


def test_errors(root):
    rng = np.random.default_rng(123)
    a = (rng.standard_normal(1000) * 0.02).astype(np.float32)
    raw_path = os.path.join(root, "err_raw.bin")
    coded_path = os.path.join(root, "err.fdl4strm")
    out_path = os.path.join(root, "err_out.bin")
    write_raw(raw_path, a)
    mlcodec.stream_compress(raw_path, coded_path, "float32", a.shape, block_values=256)

    cases = [
        ("wrong value count", lambda: mlcodec.stream_decompress(
            coded_path, out_path, "float32", (999,))),
        ("wrong dtype", lambda: mlcodec.stream_decompress(
            coded_path, out_path, "float16", a.shape)),
        ("same input and output path", lambda: mlcodec.stream_decompress(
            coded_path, coded_path, "float32", a.shape)),
        ("empty tensor", lambda: mlcodec.stream_compress(
            raw_path, out_path, "float32", (0,))),
        ("bad block size", lambda: mlcodec.stream_compress(
            raw_path, out_path, "float32", a.shape, block_values=1 << 21)),
        ("unsupported level", lambda: mlcodec.stream_compress(
            raw_path, out_path, "float32", a.shape, level=3)),
    ]
    for label, fn in cases:
        try:
            fn()
        except (ValueError, TypeError):
            check(label, True)
        else:
            check(label, False, "expected an error")

    data = bytearray(open(coded_path, "rb").read())

    def reject(label, modified, ref=None):
        path = os.path.join(root, "err_%s.fdl4strm" % label.replace(" ", "_"))
        with open(path, "wb") as f:
            f.write(modified)
        try:
            mlcodec.stream_decompress(path, out_path, "float32", a.shape, ref=ref)
        except ValueError:
            check(label, True)
        else:
            check(label, False, "expected an error")

    bad_index = bytearray(data)
    bad_index[mlcodec._S_HDR] ^= 0xFF         # first byte of the first block offset
    reject("corrupted block index", bad_index)

    bad_payload = bytearray(data)
    at, length, _ = struct.unpack_from("<QII", bad_payload, mlcodec._S_HDR)
    bad_payload[at] ^= 1
    reject("corrupted payload", bad_payload)

    bad_digest = bytearray(data)
    bad_digest[mlcodec._S_HDR + 16] ^= 1
    reject("corrupted payload digest", bad_digest)

    reject("truncated stream", data[:mlcodec._S_HDR + 10])

    old = bytearray(data)
    old[:8] = b"FDL4xxx\0"
    reject("plain fdl4 file rejected", old)

    ref_path = os.path.join(root, "err_ref.bin")
    delta_path = os.path.join(root, "err_delta.fdl4strm")
    bad_ref = os.path.join(root, "err_ref_bad.bin")
    ref = (a * np.float32(1.0003)).astype(np.float32)
    write_raw(ref_path, ref)
    mlcodec.stream_compress(raw_path, delta_path, "float32", a.shape,
                            ref=ref_path, block_values=256)
    damaged = bytearray(open(ref_path, "rb").read())
    damaged[10] ^= 1
    with open(bad_ref, "wb") as f:
        f.write(damaged)
    reject("corrupted reference block", open(delta_path, "rb").read(), ref=bad_ref)


def run():
    with tempfile.TemporaryDirectory(prefix="mlcodec-streaming-") as root:
        test_roundtrip(root, "float32", 2 * mlcodec._MAXBLK + 4096,
                       mlcodec._MAXBLK, 1)
        test_roundtrip(root, "float32", 100000, 4096, 2, delta=True)
        test_roundtrip(root, "float16", 70000, 8192, 3)
        test_roundtrip(root, "bfloat16", 50000, 8192, 4)
        test_compatibility(root)
        test_errors(root)
    print("streaming tests passed: %d checks" % PASS)


if __name__ == "__main__":
    run()
