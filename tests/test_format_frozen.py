"""pytest tests/  (or: python tests/test_format_frozen.py)        NumPy only; torch is not needed.

The frozen format (SPEC.md, "Format version 1, frozen"). Stored files in tests/data/format_v1/ hold one example of
every fdl4 block form and of the containers. This test
  1. decodes every stored file and compares the values with the input it was made from, and
  2. encodes the same input again and fails if a single byte differs from the stored file.
So a change of the coder that changes what a version-1 file looks like, or what an old file decodes to, fails here.
Such a change needs a new format version (SPEC.md), not an edit of these files.

python tests/test_format_frozen.py --write    rewrites the stored files: ONLY when a new format version is made.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import hashlib, json, os, struct, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import mlcodec
import format_v1_cases as C

D = os.path.join(HERE, "data", "format_v1")
FORMAT = 1


def _arr(dt, bits):
    return mlcodec.as_bf16(bits.view(np.int16)) if dt == "bfloat16" else bits.view(np.float16 if dt == "float16" else np.float32)


def _bits(a):
    a = np.asarray(a) if isinstance(a, np.ndarray) else a
    if not isinstance(a, np.ndarray): a = a.view(__import__("torch").int16).numpy()
    return np.ascontiguousarray(a).view(np.uint8).tobytes()


def _forms(c):
    """(first byte, second byte) of every block of a single fdl4 stream"""
    nb = struct.unpack_from("<Q", c, 16)[0]; n = struct.unpack_from("<Q", c, 8)[0]; out = []
    for i in range(-(-n // nb) if n else 0):
        off = struct.unpack_from("<Q", c, 24 + 20 * i)[0]; out.append([c[off], c[off + 1]])
    return out


def block_cases():
    """[(file name, encode(), decode(blob) -> bytes of the values, the input's bytes, expected forms)]"""
    out = []
    for name, dt, x, ref, lv in C.cases():
        a = _arr(dt, x); r = None if ref is None else _arr(dt, ref)
        enc = (lambda a=a, r=r, lv=lv: mlcodec.compress(a, r, level=lv, threads=1))
        dec = (lambda b, dt=dt, n=x.size, r=r: _bits(mlcodec.decompress(b, dt, (n,), ref=r, threads=2)))
        out.append(("fdl4 " + name, enc, dec, x.tobytes()))
    return out


def container_cases(tmp):
    from mlcodec import replay as R, rules, ints
    w = C.bf16_weights(1); f = C.f32_weights(3); f2 = C.steps(f, 0.5, 30, 21)
    out = []
    def via_file(write, read):
        def enc():
            p = os.path.join(tmp, "c.bin"); write(p)
            with open(p, "rb") as fh: return fh.read()
        def dec(b):
            p = os.path.join(tmp, "d.bin")
            with open(p, "wb") as fh: fh.write(b)
            return read(p)
        return enc, dec
    st_new = {"w": _arr("bfloat16", w), "f": f2.view(np.float32)}; st_old = {"w": _arr("bfloat16", w), "f": f.view(np.float32)}
    enc, dec = via_file(lambda p: mlcodec.save_state(p, st_new, prev=st_old, threads=1, level=1),
                        lambda p: b"".join(_bits(v) for k, v in sorted(mlcodec.load_state(p, prev=st_old, threads=2).items())))
    out.append(("FDLS0001 state against a previous state", enc, dec, b"".join(_bits(v) for k, v in sorted(st_new.items()))))
    raw = os.path.join(tmp, "raw.bin"); f.tofile(raw)
    def senc():
        p = os.path.join(tmp, "s.bin"); mlcodec.stream_compress(raw, p, "float32", (f.size,), level=0, block_values=1 << 15)
        with open(p, "rb") as fh: return fh.read()
    def sdec(b):
        p = os.path.join(tmp, "s2.bin"); q = os.path.join(tmp, "s3.bin")
        with open(p, "wb") as fh: fh.write(b)
        mlcodec.stream_decompress(p, q, "float32", (f.size,))
        with open(q, "rb") as fh: return fh.read()
    out.append(("FDL4STRM stream of raw float32", senc, sdec, f.tobytes()))
    hp = {"lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1}; sc = R.scalars("adamw_foreach", hp, 7)
    g = (f2.view(np.float32) - f.view(np.float32)).astype(np.float32)
    prev = {"t": {"w": f.view(np.float32), "m": (f.view(np.float32) * np.float32(0.001)), "v": np.abs(f.view(np.float32)) * np.float32(1e-6)}}
    new = R.replay("adamw_foreach", sc, prev["t"], g); new = {k: v.copy() for k, v in new.items()}; new["w"][::997] = f.view(np.float32)[::997]   # a correction to code
    out.append(("MLRSTEP1 replay step", lambda: R.encode_step("adamw_foreach", [{"scalars": sc, "names": ["t"]}], prev, {"t": g}, {"t": new}, level=1, threads=1),
                lambda b: b"".join(np.ascontiguousarray(R.load_step(b, prev)["t"][k]).tobytes() for k in ("w", "m", "v")),
                b"".join(new[k].tobytes() for k in ("w", "m", "v"))))
    n_ = (C._g(22).integers(-30000, 30000, C.N)).astype(np.float32); field = (np.float32(273.15) + n_ * np.float32(0.0078125)).astype(np.float32)
    out.append(("FDLRULE1 whole numbers times a step", lambda: rules.encode(field, level=1, threads=1), lambda b: np.asarray(rules.decode(b, threads=2)).tobytes(), field.tobytes()))
    lev = np.stack([(np.float32(200 + 10 * i) + C._g(24 + i).integers(-2000, 2000, 6000).astype(np.float32) * np.float32(0.015625)).astype(np.float32) for i in range(4)])
    out.append(("FDLRSET1 one rule a slice", lambda: rules.encode_each(lev, level=1, threads=1), lambda b: np.asarray(rules.decode_each(b, threads=2)).tobytes(), lev.tobytes()))
    rr = C._g(28); cnt = np.cumsum(rr.integers(0, 50, (2000, 3)), axis=0).astype(np.float64)
    tab = np.ascontiguousarray(np.column_stack([cnt[:, 0] * 1000.0 / 15.0, np.round(rr.random(2000) * 100, 2), cnt[:, 1].astype(np.float64)]))
    out.append(("FDLRTAB1 monitoring table", lambda: rules.encode_table(tab, level=1, threads=1), lambda b: np.asarray(rules.decode_table(b, threads=2)).tobytes(), tab.tobytes()))
    rec_dt = np.dtype([("id", "<u4"), ("ra", "<f8"), ("mag", "<f4"), ("flag", "u1")])
    recs = np.zeros(3000, rec_dt); recs["id"] = np.arange(3000) * 7 + 11; recs["ra"] = rr.integers(0, 360000000, 3000) * 1e-6; recs["mag"] = (rr.integers(500, 1500, 3000) * np.float32(0.01)).astype(np.float32); recs["flag"] = rr.integers(0, 3, 3000)
    out.append(("FDLRREC1 fixed-size records", lambda: rules.encode_records(recs.tobytes(), rec_dt, level=1, threads=1), lambda b: bytes(rules.decode_records(b, threads=2)), recs.tobytes()))
    ids = (C._g(23).integers(0, 50000, C.N) ** 2 // 50000).astype(np.int64)
    out.append(("FDLJ integer tensor", lambda: ints.encode(ids, threads=1), lambda b: np.asarray(ints.decode(b, "int64", ids.shape, threads=2)).tobytes(), ids.tobytes()))
    return out


def _all(tmp):
    return block_cases() + container_cases(tmp)


def _slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")[:80] + ".bin"


def write():
    os.makedirs(D, exist_ok=True); man = {"format": FORMAT, "files": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for name, enc, dec, src in _all(tmp):
            b = enc(); assert enc() == b, "encoding is not deterministic: " + name
            assert dec(b) == src, "round trip failed: " + name
            fn = _slug(name)
            with open(os.path.join(D, fn), "wb") as fh: fh.write(b)
            man["files"][name] = {"file": fn, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "input_sha256": hashlib.sha256(src).hexdigest()}
            if name.startswith("fdl4 "): man["files"][name]["forms"] = _forms(b)
    with open(os.path.join(D, "manifest.json"), "w") as fh: json.dump(man, fh, indent=1, sort_keys=True)
    print("wrote %d files to %s" % (len(man["files"]), D))


def test_frozen_files_decode_and_encode_to_the_same_bytes():
    with open(os.path.join(D, "manifest.json")) as fh: man = json.load(fh)
    assert man["format"] == FORMAT
    forms = set(); bad = []
    with tempfile.TemporaryDirectory() as tmp:
        cases = {name: (enc, dec, src) for name, enc, dec, src in _all(tmp)}
        assert set(cases) == set(man["files"]), "the list of cases changed: %s" % (set(cases) ^ set(man["files"]))
        for name, e in sorted(man["files"].items()):
            enc, dec, src = cases[name]
            with open(os.path.join(D, e["file"]), "rb") as fh: stored = fh.read()
            assert hashlib.sha256(stored).hexdigest() == e["sha256"], "stored file damaged: " + e["file"]
            assert hashlib.sha256(src).hexdigest() == e["input_sha256"], "the input of %s changed (format_v1_cases.py must not change)" % name
            if dec(stored) != src: bad.append(name + ": the stored file no longer decodes to its input")
            if enc() != stored: bad.append(name + ": encoding the same input gives other bytes than the frozen file")
            for fm in e.get("forms", []): forms.add(fm[0] if fm[0] != 14 and fm[0] != 10 else (fm[0], fm[1]))
    want = {0, 1, 2, 3, 6, 7, 8, 9, (10, 1), (10, 3), (10, 4), 11, 12, 13, (14, 0), (14, 1), 0x81, 0x83}
    assert want <= forms, "block forms without a frozen example: %s" % (want - forms)
    assert not bad, "\n".join(bad)
    print("%d frozen files: every one decodes to its input and encodes to the same bytes; block forms covered: %d" % (len(man["files"]), len(want)))


if __name__ == "__main__":
    if "--write" in sys.argv: write()
    test_frozen_files_decode_and_encode_to_the_same_bytes()
    print("frozen-format tests passed")
