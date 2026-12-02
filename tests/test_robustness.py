"""Robustness / failure-mode checks for mlcodec (no core code is modified).

    python tests/test_robustness.py          # direct run, prints [PASS]/[WARN]/[BUG]
    pytest -q tests/test_robustness.py       # also pytest-compatible

A few checks are executed in short-lived child processes because the current
C decoder can abort the whole process on bad input; the parent must survive to
report the bug.  All files are temporary and all data uses deterministic seeds.
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import mlcodec                                     # noqa: E402
from mlcodec import st, torch_ckpt as tc           # noqa: E402

SEED = 20261124
LOG = []


class Marker:
    """Module-level class so pickle can reference it in the metadata checks."""

    def __init__(self, x):
        self.x = x


# ---------------------------------------------------------------------------
# small test harness
# ---------------------------------------------------------------------------
def record(status, name, detail=""):
    LOG.append((status, name, detail))
    line = "[%s] %s" % (status, name)
    if detail:
        line += " - " + detail.replace("\n", " ")[:220]
    print(line, flush=True)


_NATIVE = ("access violation", "0xc0000005", "segmentation", "heap corruption", "stack overflow")
_OPAQUE = ("[errno 22]", "invalid argument", "unpack requires a buffer", "expecting value", "eof when reading")


def classify_exception(exc_name, msg):
    """Return (status, detail) for an exception raised while reading a damaged file."""
    low = msg.lower()
    if any(x in low for x in _NATIVE):
        return "BUG", "native memory error, not a clean Python exception: %s: %s" % (exc_name, msg)
    if any(x in low for x in _OPAQUE):
        return "WARN", "opaque error (no file/context given): %s: %s" % (exc_name, msg)
    return "PASS", "%s: %s" % (exc_name, msg)


def expect_error(name, fn, classified=False):
    try:
        value = fn()
    except BaseException as exc:
        if classified:
            if isinstance(exc, KeyError):
                record("WARN", name, "unclear error for a damaged/mismatched file: KeyError: %s" % exc)
                return exc
            status, detail = classify_exception(type(exc).__name__, str(exc))
            record(status, name, detail)
        else:
            record("PASS", name, "%s: %s" % (type(exc).__name__, str(exc)))
        return exc
    record("FAIL", name, "no exception; silently returned %r" % (value,))
    return None


def expect_ok(name, fn):
    try:
        value = fn()
    except BaseException as exc:
        record("FAIL", name, "unexpected %s: %s" % (type(exc).__name__, exc))
        return None
    record("PASS", name)
    return value


def expect_bytes(name, got, want):
    try:
        same = mlcodec._as_numpy(got)[0].tobytes() == mlcodec._as_numpy(want)[0].tobytes()
        shapes = list(np.asarray(got).shape) == list(np.asarray(want).shape)
    except BaseException as exc:
        record("FAIL", name, "could not compare: %s: %s" % (type(exc).__name__, exc))
        return
    if same and shapes:
        record("PASS", name)
    else:
        record("FAIL", name, "bytes_exact=%s shape_exact=%s" % (same, shapes))


# ---------------------------------------------------------------------------
# helpers for building damaged files
# ---------------------------------------------------------------------------
def write_st(path, arrays):
    """Minimal valid safetensors file (the same layout tests/test_roundtrip.py uses)."""
    header, off, blobs = {}, 0, []
    for name, value in arrays.items():
        a, dt = mlcodec._as_numpy(value)
        code = {"float32": "F32", "float16": "F16", "bfloat16": "BF16", "int64": "I64"}[dt]
        blob = a.tobytes()
        header[name] = {"dtype": code, "shape": list(a.shape), "data_offsets": [off, off + len(blob)]}
        off += len(blob)
        blobs.append(blob)
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for blob in blobs:
            f.write(blob)
    return hb


def cut_bytes(src, dst, cut_at, cut_len):
    """Remove cut_len bytes at cut_at but keep the original footer intact."""
    data = open(src, "rb").read()
    assert cut_at + cut_len <= len(data) - 8, "cut must stay inside the payload"
    with open(dst, "wb") as f:
        f.write(data[:cut_at] + data[cut_at + cut_len:])


def rewrite_footer(path, mutate):
    data = open(path, "rb").read()
    n = struct.unpack("<Q", data[-8:])[0]
    meta = json.loads(data[-8 - n:-8])
    mutate(meta)
    foot = json.dumps(meta, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(data[:-8 - n] + foot + struct.pack("<Q", len(foot)))


def footer_len(path):
    return struct.unpack("<Q", open(path, "rb").read()[-8:])[0]


def cli_info(path):
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-m", "mlcodec", "info", path],
                          capture_output=True, text=True, env=env, cwd=ROOT, timeout=40)


def _tree_bytes(v):
    """Hashable, exact picture of a loaded result (arrays and tensors by dtype, shape and bytes)."""
    if isinstance(v, dict):
        return tuple((k, _tree_bytes(x)) for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return (type(v).__name__,) + tuple(_tree_bytes(x) for x in v)
    try:
        a, dt = mlcodec._as_numpy(v)
        return (dt, a.shape, a.tobytes())
    except Exception:
        return repr(v)


def expect_checksum_error(name, fn, good=None):
    """A damaged payload must never come back as different data.

    Raw payloads are caught by the footer digest; fdl4 payloads by the decoder (a damaged block, or
    the checksum of the decoded block). A flip that does not change the decoded values at all (for
    example in padding bits) may load, and is accepted only when the result equals good().
    """
    try:
        value = fn()
    except BaseException as exc:
        text = str(exc).lower()
        if isinstance(exc, ValueError) and ("checksum mismatch" in text or "damaged data" in text):
            record("PASS", name, str(exc))
        else:
            record("FAIL", name, "expected a checksum/damaged-data ValueError, got %s: %s" %
                   (type(exc).__name__, exc))
        return exc
    if good is not None and _tree_bytes(value) == _tree_bytes(good()):
        record("PASS", name, "flip did not change the decoded values; result is exact")
        return None
    record("FAIL", name, "no exception; silently returned different data")
    return None


def flip_payload(src, dst, kind, fraction):
    """Flip one byte inside a payload entry, leaving the footer digest intact."""
    data = open(src, "rb").read()
    n = struct.unpack("<Q", data[-8:])[0]
    meta = json.loads(data[-8 - n:-8])
    entries = meta if isinstance(meta, list) else meta["tensors"]
    for e in entries:
        if e.get("kind") != kind:
            continue
        ln = int(e.get("len", e.get("len_raw", 0)))
        off = int(e["off"])
        if ln > 8:
            pos = off + min(ln - 1, max(0, int(ln * fraction)))
            bad = bytearray(data)
            bad[pos] ^= 0x01
            with open(dst, "wb") as f:
                f.write(bad)
            return e.get("name", e.get("id", "?")), pos
    return None


# ---------------------------------------------------------------------------
# child-process probes for inputs that can kill the parent process
# ---------------------------------------------------------------------------
_CHILD_DECOMPRESS = r"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import mlcodec
blob = open(sys.argv[2], "rb").read()
out = mlcodec.decompress(blob, sys.argv[3], (int(sys.argv[4]),))
print("NO_ERROR", np.asarray(out).shape)
"""

_CHILD_STATE = r"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import mlcodec
want = np.load(sys.argv[3])
key = sys.argv[4]
try:
    got = mlcodec.load_state(sys.argv[2])[key]
    print("NO_ERROR", int(np.array_equal(got, want)))
except BaseException as e:
    print("EXC", type(e).__name__, str(e).replace("\n", " ")[:200])
"""

_CHILD_ST = r"""
import sys
sys.path.insert(0, sys.argv[1])
import mlcodec
from mlcodec import st
try:
    st.decompress_file(sys.argv[2], sys.argv[4])
    print("NO_ERROR", int(open(sys.argv[4], "rb").read() == open(sys.argv[3], "rb").read()))
except BaseException as e:
    print("EXC", type(e).__name__, str(e).replace("\n", " ")[:200])
"""

_CHILD_CKPT = r"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import mlcodec
from mlcodec import torch_ckpt as tc
want = np.load(sys.argv[3])
key = sys.argv[4]
try:
    got = tc.torch_load(sys.argv[2])[key]
    print("NO_ERROR", int(np.array_equal(got, want)))
except BaseException as e:
    print("EXC", type(e).__name__, str(e).replace("\n", " ")[:200])
"""


def child(code, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-c", code, ROOT] + [str(a) for a in args],
                          capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)


def child_decompress_check(name, blob_path, dtype, count):
    p = child(_CHILD_DECOMPRESS, blob_path, dtype, count)
    if p.returncode != 0:
        lines = (p.stderr or p.stdout or "").strip().splitlines()
        last = lines[-1] if lines else "(no output)"
        if p.returncode < 0 or p.returncode > 1 or not lines:
            record("BUG", name, "process aborted (exit %d), no clean Python exception: %s" % (p.returncode, last))
            return
        m = re.match(r"^(\w+(?:Error|Exception)):\s*(.*)$", last)
        status, detail = classify_exception(m.group(1), m.group(2)) if m else ("FAIL", last)
        record(status, name, detail)
        return
    first = p.stdout.strip().splitlines()[0] if p.stdout.strip() else ""
    if first.startswith("NO_ERROR"):
        record("WARN", name, "wrong dtype/shape accepted silently: " + first)
    else:
        record("FAIL", name, "unexpected child output: " + first)


def child_load_check(name, code, args):
    """Interpret a child load probe: native crash / silent wrong data / clean exception."""
    p = child(code, *args)
    if p.returncode != 0:
        lines = (p.stderr or p.stdout or "").strip().splitlines()
        last = lines[-1] if lines else "(no output)"
        record("BUG", name, "process aborted (exit %d): %s" % (p.returncode, last))
        return
    first = p.stdout.strip().splitlines()[0] if p.stdout.strip() else ""
    if first.startswith("NO_ERROR"):
        if first.split()[-1] == "1":
            record("PASS", name, "damaged file still produced exact data (unexpected but harmless)")
        else:
            record("BUG", name, "truncated payload was accepted and returned WRONG data silently")
    elif first.startswith("EXC "):
        status, detail = classify_exception(first.split()[1], first[4 + len(first.split()[1]):].strip())
        record(status, name, detail)
    else:
        record("FAIL", name, "unexpected child output: " + first[:150])


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
def check_wrong_magic(d, state_path, ckpt_path, st_path, st_src):
    garbage = os.path.join(d, "garbage.bin")
    with open(garbage, "wb") as f:
        f.write(b"NOT AN MLCODEC FILE " * 8)
    out = os.path.join(d, "out.safetensors")

    expect_error("wrong magic: st.decompress_file(garbage)",
                 lambda: st.decompress_file(garbage, out))
    expect_error("wrong magic: st.load_file(garbage)",
                 lambda: st.load_file(garbage))
    expect_error("wrong magic: load_state(garbage)",
                 lambda: mlcodec.load_state(garbage))
    expect_error("wrong magic: torch_load(garbage)",
                 lambda: tc.torch_load(garbage))
    p = cli_info(garbage)
    if p.returncode != 0 and "not a recognised mlcodec file" in p.stderr:
        record("PASS", "wrong magic: CLI info rejects garbage cleanly")
    else:
        record("FAIL", "wrong magic: CLI info rejects garbage cleanly", "rc=%d %s" % (p.returncode, p.stderr[:100]))

    # Valid files of one format handed to another format's reader.
    expect_error("wrong format: st.load_file(save_state output)", lambda: st.load_file(state_path))
    expect_error("wrong format: torch_load(save_state output)", lambda: tc.torch_load(state_path))
    expect_error("wrong format: load_state(st.compress_file output)", lambda: mlcodec.load_state(st_path))
    expect_error("wrong format: torch_load(st.compress_file output)", lambda: tc.torch_load(st_path))
    expect_error("wrong format: load_state(torch_save output)", lambda: mlcodec.load_state(ckpt_path))
    expect_error("wrong format: st.load_file(torch_save output)", lambda: st.load_file(ckpt_path))
    expect_error("wrong format: st.decompress_file(plain safetensors)",
                 lambda: st.decompress_file(st_src, out))


def check_truncation(d, a32, ints):
    sub = os.path.join(d, "trunc")
    os.mkdir(sub)
    exp_i = os.path.join(sub, "ints.npy")
    exp_w = os.path.join(sub, "w.npy")
    np.save(exp_i, ints)
    np.save(exp_w, a32)

    # --- footer cut: last 4 bytes of the 8-byte footer-length field ---
    for label, src, reader in (
        ("save_state", os.path.join(sub, "state.fdls"), lambda p: mlcodec.load_state(p)),
        ("torch_save", os.path.join(sub, "ckpt.fdls"), lambda p: tc.torch_load(p)),
        ("st.compress_file", os.path.join(sub, "file.fdlt"), lambda p: st.load_file(p)),
    ):
        if label == "save_state":
            mlcodec.save_state(src, {"w": a32})
        elif label == "torch_save":
            tc.torch_save(src, {"w": a32})
        else:
            sst = os.path.join(sub, "file.safetensors")
            hb = write_st(sst, {"w": a32})
            st.compress_file(sst, src)
        bad = src + ".cutfooter"
        with open(bad, "wb") as f:
            f.write(open(src, "rb").read()[:-4])
        expect_error("footer cut: %s" % label, lambda p=bad, r=reader: r(p), classified=True)

    # --- payload cut with the footer left valid (raw int64 tensor leaves) ---
    raw_state = os.path.join(sub, "raw_state.fdls")
    mlcodec.save_state(raw_state, {"ids": ints})
    bad = os.path.join(sub, "raw_state_bad.fdls")
    cut_bytes(raw_state, bad, 8 + 16, 16)
    child_load_check("payload cut (raw): save_state", _CHILD_STATE, (bad, exp_i, "ids"))

    raw_sst = os.path.join(sub, "raw.safetensors")
    hb = write_st(raw_sst, {"ids": ints})
    raw_fdlt = os.path.join(sub, "raw.fdlt")
    st.compress_file(raw_sst, raw_fdlt)
    bad = os.path.join(sub, "raw_bad.fdlt")
    cut_bytes(raw_fdlt, bad, 8 + len(hb) + 16, 16)
    child_load_check("payload cut (raw): st.compress_file", _CHILD_ST,
                     (bad, raw_sst, os.path.join(sub, "raw_back.safetensors")))

    raw_ckpt = os.path.join(sub, "raw_ckpt.fdls")
    tc.torch_save(raw_ckpt, {"ids": ints})
    off = tc._read_meta(raw_ckpt)["tensors"][0]["off"]
    bad = os.path.join(sub, "raw_ckpt_bad.fdls")
    cut_bytes(raw_ckpt, bad, off + 16, 16)
    child_load_check("payload cut (raw): torch_save", _CHILD_CKPT, (bad, exp_i, "ids"))

    # --- payload cut in the compressed (fdl4) part ---
    fdl_state = os.path.join(sub, "fdl_state.fdls")
    mlcodec.save_state(fdl_state, {"w": a32})
    bad = os.path.join(sub, "fdl_state_bad.fdls")
    cut_bytes(fdl_state, bad, 8 + 100, 16)
    child_load_check("payload cut (fdl4): save_state", _CHILD_STATE, (bad, exp_w, "w"))

    fdl_sst = os.path.join(sub, "fdl.safetensors")
    hb = write_st(fdl_sst, {"w": a32})
    fdl_fdlt = os.path.join(sub, "fdl.fdlt")
    st.compress_file(fdl_sst, fdl_fdlt)
    bad = os.path.join(sub, "fdl_bad.fdlt")
    cut_bytes(fdl_fdlt, bad, 8 + len(hb) + 100, 16)
    child_load_check("payload cut (fdl4): st.compress_file", _CHILD_ST,
                     (bad, fdl_sst, os.path.join(sub, "fdl_back.safetensors")))

    fdl_ckpt = os.path.join(sub, "fdl_ckpt.fdls")
    tc.torch_save(fdl_ckpt, {"w": a32})
    fdl_t = tc._read_meta(fdl_ckpt)["tensors"][0]
    bad = os.path.join(sub, "fdl_ckpt_bad.fdls")
    cut_bytes(fdl_ckpt, bad, fdl_t["off"] + 100, 16)
    child_load_check("payload cut (fdl4): torch_save", _CHILD_CKPT, (bad, exp_w, "w"))


def check_empty(d):
    p = os.path.join(d, "empty_state.fdls")
    size, raw = expect_ok("save_state({}) works", lambda: mlcodec.save_state(p, {}))
    got = expect_ok("load_state(empty file) works", lambda: mlcodec.load_state(p))
    if got == {}:
        record("PASS", "empty state dict round trips", "file=%s bytes raw=%s" % (size, raw))
    else:
        record("FAIL", "empty state dict round trips", repr(got))

    zero = {"empty_f32": np.zeros((0, 4), np.float32), "empty_i64": np.zeros(0, np.int64),
            "empty_2d16": np.zeros((3, 0), np.float16), "scalar": np.array(2.5, np.float32)}
    p = os.path.join(d, "zero_state.fdls")
    expect_ok("save_state(zero-size tensors)", lambda: mlcodec.save_state(p, zero))
    got = expect_ok("load_state(zero-size tensors)", lambda: mlcodec.load_state(p))
    if got is not None:
        if set(got) != set(zero):
            record("FAIL", "zero-size state tensors exact", "keys changed")
        for k in zero:
            expect_bytes("zero-size state tensor %s" % k, got[k], zero[k])

    p = os.path.join(d, "empty_ckpt.fdls")
    expect_ok("torch_save({}) works", lambda: tc.torch_save(p, {}))
    got = expect_ok("torch_load(empty checkpoint) works", lambda: tc.torch_load(p))
    if got == {}:
        record("PASS", "empty checkpoint round trips")
    else:
        record("FAIL", "empty checkpoint round trips", repr(got))

    zckpt = {"empty": np.zeros((0, 3), np.float32), "eint": np.zeros(0, np.int64),
             "nested": {"empty16": np.zeros((2, 0), np.float16), "flag": False}}
    p = os.path.join(d, "zero_ckpt.fdls")
    expect_ok("torch_save(zero-size tensors)", lambda: tc.torch_save(p, zckpt))
    got = expect_ok("torch_load(zero-size tensors)", lambda: tc.torch_load(p))
    if got is not None:
        expect_bytes("zero-size checkpoint float tensor", got["empty"], zckpt["empty"])
        expect_bytes("zero-size checkpoint int tensor", got["eint"], zckpt["eint"])
        expect_bytes("zero-size nested half tensor", got["nested"]["empty16"], zckpt["nested"]["empty16"])

    scalar = np.array(2.5, np.float32)
    p = os.path.join(d, "scalar_ckpt.fdls")
    expect_ok("torch_save(0-d scalar array)", lambda: tc.torch_save(p, {"scalar": scalar}))
    got = expect_ok("torch_load(0-d scalar array)", lambda: tc.torch_load(p))
    if got is not None:
        expect_bytes("0-d scalar shape in torch_save/torch_load", got["scalar"], scalar)

    try:
        import torch
    except ImportError:
        record("PASS", "optional torch tensor checks skipped (torch not installed)")
        return
    t = {"e": torch.zeros((0, 3), dtype=torch.float32), "ei": torch.zeros(0, dtype=torch.int64)}
    for label, writer, reader in (
        ("save_state", mlcodec.save_state, mlcodec.load_state),
        ("torch_save", tc.torch_save, tc.torch_load),
    ):
        p = os.path.join(d, "zero_torch_%s.fdls" % label)
        expect_ok("zero-size torch tensors: %s" % label, lambda w=writer: w(p, t))
        got = expect_ok("zero-size torch tensors: %s load" % label, lambda r=reader: r(p))
        if got is not None:
            expect_bytes("zero-size torch tensor bytes via %s" % label, got["e"], t["e"])
            expect_bytes("zero-size torch int bytes via %s" % label, got["ei"], t["ei"])


def check_wrong_dtype_and_prev(d, a32):
    blob_path = os.path.join(d, "a32.blob")
    with open(blob_path, "wb") as f:
        f.write(mlcodec.compress(a32))
    n = int(a32.size)
    child_decompress_check("wrong shape (too few values): decompress raises", blob_path, "float32", n // 2)
    child_decompress_check("wrong shape (too many values): decompress raises", blob_path, "float32", n * 2)
    child_decompress_check("wrong dtype (float32 blob -> float16 output)", blob_path, "float16", n)
    child_decompress_check("wrong dtype (float32 blob -> int32 output)", blob_path, "int32", n)

    old = {"w": a32}
    new = {"w": (a32 * np.float32(1.0007)).astype(np.float32)}
    p1 = os.path.join(d, "prev_old.fdls")
    p2 = os.path.join(d, "prev_delta.fdls")
    tc.torch_save(p1, old)
    tc.torch_save(p2, new, prev=old)
    baseline = expect_ok("delta baseline load", lambda: tc.torch_load(p2, prev=old))
    if baseline is not None:
        expect_bytes("delta baseline loads exactly", baseline["w"], new["w"])
    expect_error("wrong prev: omitted for delta checkpoint", lambda: tc.torch_load(p2))
    expect_error("wrong prev: wrong dtype", lambda: tc.torch_load(p2, prev={"w": a32.astype(np.float16)}))
    expect_error("wrong prev: wrong shape", lambda: tc.torch_load(p2, prev={"w": a32[:100]}))
    expect_error("wrong prev: wrong values", lambda: tc.torch_load(p2, prev={"w": a32 + np.float32(1)}))
    expect_error("wrong prev: missing tensor name", lambda: tc.torch_load(p2, prev={"other": a32}), classified=True)
    got = expect_ok("correct prev loads delta", lambda: tc.torch_load(p2, prev=old))
    if got is not None:
        expect_bytes("correct prev gives exact values", got["w"], new["w"])


def check_pickle_metadata(d, a32):
    obj = {"w": a32, "custom": Marker(7)}
    p0 = os.path.join(d, "json_meta.fdls")
    expect_ok("JSON metadata saved by default", lambda: tc.torch_save(p0, {"w": a32, "n": 3}))
    if tc.info(p0)["metadata_codec"] != "json":
        record("FAIL", "default metadata codec is json", tc.info(p0)["metadata_codec"])
    else:
        record("PASS", "default metadata codec is json")
    expect_ok("JSON metadata loads without allow_pickle", lambda: tc.torch_load(p0))

    expect_error("non-JSON metadata rejected by default in torch_save",
                 lambda: tc.torch_save(os.path.join(d, "no_pickle.fdls"), obj))
    p = os.path.join(d, "pickle_meta.fdls")
    if expect_ok("non-JSON metadata accepted with allow_pickle=True",
                 lambda: tc.torch_save(p, obj, allow_pickle=True)) is not None:
        codec = tc.info(p)["metadata_codec"]
        if codec != "pickle":
            record("FAIL", "info reports pickle codec", codec)
        else:
            record("PASS", "info reports pickle codec without unpickling")
        expect_error("pickle metadata rejected on load without allow_pickle=True",
                     lambda: tc.torch_load(p))
        got = expect_ok("pickle metadata loads with allow_pickle=True",
                        lambda: tc.torch_load(p, allow_pickle=True))
        if got is not None:
            expect_bytes("pickle checkpoint tensor exact", got["w"], a32)
            if getattr(got["custom"], "x", None) == 7:
                record("PASS", "pickle custom object restored")
            else:
                record("FAIL", "pickle custom object restored", repr(got.get("custom")))


def check_bad_ref_digest(d, a32):
    old = {"w": a32}
    new = {"w": (a32 * np.float32(1.0003)).astype(np.float32)}
    p1 = os.path.join(d, "dig_old.fdls")
    p2 = os.path.join(d, "dig_delta.fdls")
    tc.torch_save(p1, old)
    tc.torch_save(p2, new, prev=old)
    bad = os.path.join(d, "dig_bad.fdls")
    with open(bad, "wb") as f:
        f.write(open(p2, "rb").read())
    rewrite_footer(bad, lambda m: m["tensors"][0].__setitem__("ref_digest", "0" * 32))
    expect_error("corrupted ref_digest detected on load", lambda: tc.torch_load(bad, prev=old))
    missing = os.path.join(d, "dig_missing.fdls")
    with open(missing, "wb") as f:
        f.write(open(p2, "rb").read())
    rewrite_footer(missing, lambda m: m["tensors"][0].pop("ref_digest", None))
    expect_ok("file without ref_digest loads (the block checksum guards the reference)",
              lambda: tc.torch_load(missing, prev=old))
    # A reference with the right dtype and shape but other values must be refused in every format:
    # the decoder verifies a checksum of each decoded block.
    wrong = {"w": (a32 + np.float32(1e-3)).astype(np.float32)}
    expect_checksum_error("torch_load: wrong prev values", lambda: tc.torch_load(p2, prev=wrong))
    s2 = os.path.join(d, "dig_delta_state.fdls")
    mlcodec.save_state(s2, new, prev=old)
    expect_checksum_error("load_state: wrong prev values", lambda: mlcodec.load_state(s2, prev=wrong))
    blob = mlcodec.compress(new["w"], old["w"])
    expect_checksum_error("decompress: wrong ref values",
                          lambda: mlcodec.decompress(blob, "float32", new["w"].shape, wrong["w"]))


def check_nested_structures(d, a32, ints):
    obj = {
        "model": {"w": a32, "bias": np.array([0.1, -0.2], np.float32)},
        "optimizer": {"state": [{"step": np.int64(12), "m": a32[:64], "found": np.bool_(True)},
                                {"lr": np.float32(0.001), "names": ("a", "b"), "note": None}],
                      "groups": ({"lr": 0.01, "betas": [0.9, 0.999]}, 7)},
        3: "integer key",
        "raw_int_array": ints,
        "primitives": [1, 2.5, "text", True, False, None],
    }
    p = os.path.join(d, "nested.fdls")
    expect_ok("nested optimizer-like structure saved", lambda: tc.torch_save(p, obj))
    got = expect_ok("nested optimizer-like structure loaded", lambda: tc.torch_load(p))
    if got is not None:
        ta, oa, sa = tc._flatten(obj)
        tb, ob, sb = tc._flatten(got)
        if sa == sb:
            record("PASS", "nested schema (dict/list/tuple/int keys) preserved")
        else:
            record("FAIL", "nested schema (dict/list/tuple/int keys) preserved", "schema differs")
        if oa == ob:
            record("PASS", "nested scalar metadata preserved", "numpy scalars widen to Python scalars via .item()")
        else:
            record("FAIL", "nested scalar metadata preserved", "%r != %r" % (oa, ob))
        if set(ta) == set(tb):
            for k in ta:
                expect_bytes("nested tensor %s" % k, tb[k], ta[k])
        else:
            record("FAIL", "nested tensor paths preserved", "%r != %r" % (set(ta), set(tb)))
        if got.get(3) == "integer key" and isinstance(got["optimizer"]["groups"], tuple):
            record("PASS", "int dict key and tuple container preserved")
        else:
            record("FAIL", "int dict key and tuple container preserved")
    m = tc.info(p)
    if m["metadata_codec"] == "json" and m["tensors"] >= 3:
        record("PASS", "nested structure uses JSON metadata", "info=%r" % m)
    else:
        record("FAIL", "nested structure uses JSON metadata", repr(m))


def check_large_shard(d):
    rng = np.random.default_rng(SEED + 1)
    tensors = [(rng.standard_normal(2_000_000) * 0.02).astype(np.float32) for _ in range(3)]
    src = os.path.join(d, "large.safetensors")
    write_st(src, {"w%d" % i: t for i, t in enumerate(tensors)})
    coded = os.path.join(d, "large.fdlt")
    back = os.path.join(d, "large_back.safetensors")
    result = expect_ok("large shard (~24 MB) compress + decompress", lambda: (
        st.compress_file(src, coded), st.decompress_file(coded, back)))
    if result is not None:
        if st.sha256(src) == st.sha256(back):
            record("PASS", "large shard exact round trip", "streamed tensor-by-tensor; no full-file buffer")
        else:
            record("FAIL", "large shard exact round trip", "SHA-256 differs")
        size_mb = os.path.getsize(src) / 1e6
        if 20 <= size_mb <= 50:
            record("PASS", "large shard size in requested range", "%.1f MB -> %.1f MB coded" % (size_mb, os.path.getsize(coded) / 1e6))
        else:
            record("FAIL", "large shard size in requested range", "%.1f MB" % size_mb)
        loaded = expect_ok("large shard load_file", lambda: st.load_file(coded))
        if loaded is not None:
            for i, t in enumerate(tensors):
                expect_bytes("large shard tensor w%d" % i, loaded["w%d" % i], t)
    return coded, src


def check_aliasing(d, a32):
    p = os.path.join(d, "alias_state.fdls")
    shared = a32[:1000]
    mlcodec.save_state(p, {"a": shared, "b": shared})
    got = expect_ok("save_state with aliased input", lambda: mlcodec.load_state(p))
    if got is not None:
        independent = (got["a"] is not got["b"]) and not np.shares_memory(got["a"], got["b"])
        if independent and np.array_equal(got["a"], got["b"]):
            record("PASS", "save_state aliases decoded as independent tensors", "aliasing is not preserved (documented)")
        else:
            record("FAIL", "save_state aliases decoded as independent tensors")

    p = os.path.join(d, "alias_ckpt.fdls")
    expect_ok("torch_save with aliased input", lambda: tc.torch_save(p, {"a": shared, "b": [shared]}))
    got = expect_ok("torch_load with aliased input", lambda: tc.torch_load(p))
    if got is not None:
        independent = (got["a"] is not got["b"][0]) and not np.shares_memory(got["a"], got["b"][0])
        if independent and np.array_equal(got["a"], got["b"][0]):
            record("PASS", "torch_save aliases decoded as independent tensors", "aliasing is not preserved (documented)")
        else:
            record("FAIL", "torch_save aliases decoded as independent tensors")


def check_cli_info(d, state_path, ckpt_path, st_path, large_fdlt, st_src):
    old = {"w": np.arange(500, dtype=np.float32) * np.float32(0.01)}
    new = {"w": old["w"] * np.float32(1.001)}
    p1 = os.path.join(d, "info_old.fdls")
    p2 = os.path.join(d, "info_delta.fdls")
    tc.torch_save(p1, old)
    tc.torch_save(p2, new, prev=old)
    cases = [
        ("save_state", state_path, 3),
        ("st.compress_file", st_path, 2),
        ("torch_save", ckpt_path, 1),
        ("torch_save delta", p2, 1),
        ("st.compress_file large", large_fdlt, 3),
    ]
    for label, path, expected in cases:
        p = cli_info(path)
        if p.returncode != 0:
            record("FAIL", "CLI info: %s" % label, "rc=%d %s" % (p.returncode, p.stderr[:150]))
            continue
        m = re.search(r"tensors:\s*(\d+)", p.stdout)
        count = int(m.group(1)) if m else -1
        if count == expected:
            extra = ""
            if label == "torch_save delta":
                dm = re.search(r"delta tensors:\s*(\d+)", p.stdout)
                extra = "delta tensors=%s" % (dm.group(1) if dm else "?")
            record("PASS", "CLI info: %s" % label, "tensors=%d %s" % (count, extra))
        else:
            record("FAIL", "CLI info: %s" % label, "expected %d, got %d" % (expected, count))


def check_payload_checksums(d, state_path, ckpt_path, st_path):
    """Byte flips in coded and raw payloads must fail at the digest check."""
    ckpt_raw = os.path.join(d, "ckpt_raw.fdls")
    # integers of every width go through the integer coder (kind fdli, its own checksum); float64 is what stays raw
    tc.torch_save(ckpt_raw, {"model": {"w": np.arange(1000, dtype=np.float32)},
                             "ids": np.arange(200, dtype=np.int64),
                             "flags": np.random.default_rng(3).integers(-100, 100, 4000).astype(np.int8),
                             "f64": np.arange(4000, dtype=np.float64)})
    def st_bytes(p):
        st.decompress_file(p, p + ".out")
        return open(p + ".out", "rb").read()
    cases = [
        ("save_state fdl4", state_path, "fdl4", lambda p: mlcodec.load_state(p)),
        ("save_state raw", state_path, "raw", lambda p: mlcodec.load_state(p)),
        ("torch_save fdl4", ckpt_path, "fdl4", lambda p: tc.torch_load(p)),
        ("torch_save raw", ckpt_raw, "raw", lambda p: tc.torch_load(p)),
        ("torch_save fdli", ckpt_raw, "fdli", lambda p: tc.torch_load(p)),
        ("st.compress_file fdl4", st_path, "fdl4", st_bytes),
        ("st.compress_file raw", st_path, "raw", st_bytes),
    ]
    for label, src, kind, loader in cases:
        for i, fraction in enumerate((0.15, 0.40, 0.65, 0.90)):
            bad = os.path.join(d, "flip_%s_%d.bin" %
                               (label.replace(" ", "_").replace(".", "_"), i))
            hit = flip_payload(src, bad, kind, fraction)
            if hit is None:
                record("FAIL", "%s byte flip %d" % (label, i),
                       "no %s payload large enough to flip" % kind)
                continue
            expect_checksum_error("%s byte flip %d (%s)" % (label, i, hit[0]),
                                  lambda p=bad: loader(p), good=lambda s=src: loader(s))

    legacy = os.path.join(d, "legacy_no_digest.fdls")
    shutil.copyfile(state_path, legacy)
    rewrite_footer(legacy, lambda m: [e.pop("digest", None) for e in m])
    expect_ok("legacy payload without digest stays readable",
              lambda: mlcodec.load_state(legacy))


def run_all():
    rng = np.random.default_rng(SEED)
    a32 = (rng.standard_normal(20_000) * 0.02).astype(np.float32)
    a16 = (rng.standard_normal(10_000) * 0.02).astype(np.float16)
    ints = np.arange(200, dtype=np.int64)

    with tempfile.TemporaryDirectory(prefix="mlcodec-robustness-") as d:
        state_path = os.path.join(d, "state.fdls")
        ckpt_path = os.path.join(d, "ckpt.fdls")
        st_src = os.path.join(d, "model.safetensors")
        st_path = os.path.join(d, "model.fdlt")
        mlcodec.save_state(state_path, {"w": a32, "h": a16, "ids": ints})
        tc.torch_save(ckpt_path, {"model": {"w": a32}, "step": 7})
        write_st(st_src, {"w": a32, "ids": ints})
        st.compress_file(st_src, st_path)

        print("== 1. wrong magic / cross-format ==", flush=True)
        check_wrong_magic(d, state_path, ckpt_path, st_path, st_src)
        print("== 2. truncated files ==", flush=True)
        check_truncation(d, a32, ints)
        print("== 2b. payload checksums (byte flips) ==", flush=True)
        check_payload_checksums(d, state_path, ckpt_path, st_path)
        print("== 3. zero-size tensors / empty containers ==", flush=True)
        check_empty(d)
        print("== 4. wrong dtype, shape and prev ==", flush=True)
        check_wrong_dtype_and_prev(d, a32)
        print("== 5. non-JSON metadata / pickle policy ==", flush=True)
        check_pickle_metadata(d, a32)
        print("== 6. corrupted ref_digest ==", flush=True)
        check_bad_ref_digest(d, a32)
        print("== 7. nested optimizer-like structures ==", flush=True)
        check_nested_structures(d, a32, ints)
        print("== 8. large shard ==", flush=True)
        large_fdlt, _ = check_large_shard(d)
        print("== 9. duplicate references ==", flush=True)
        check_aliasing(d, a32)
        print("== 10. CLI info ==", flush=True)
        check_cli_info(d, state_path, ckpt_path, st_path, large_fdlt, st_src)
    return LOG[:]


def test_robustness():
    """pytest entry point: fails when the script found a concrete bug."""
    bugs = run_all()
    failures = [x for x in bugs if x[0] in ("BUG", "FAIL")]
    assert not failures, "mlcodec robustness bugs found: %s" % ", ".join(x[1] for x in failures)


if __name__ == "__main__":
    log = run_all()
    bugs = [x for x in log if x[0] == "BUG" or x[0] == "FAIL"]
    warns = [x for x in log if x[0] == "WARN"]
    passed = [x for x in log if x[0] == "PASS"]
    print("\n== summary ==", flush=True)
    print("PASS: %d   BUG/FAIL: %d   WARN: %d" % (len(passed), len(bugs), len(warns)), flush=True)
    for status, name, detail in bugs:
        print("  BUG: %s - %s" % (name, detail), flush=True)
    for status, name, detail in warns:
        print("  WARN: %s - %s" % (name, detail), flush=True)
    sys.exit(1 if bugs else 0)
