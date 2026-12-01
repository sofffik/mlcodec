"""Direct test: python tests/test_gguf_repo.py. Needs gguf + zstandard. Builds a tiny fake quantiser repo
(F16 reference, Q8_0, K-quant files with codes near the prediction, a file of random K blocks, a duplicated tensor)
and checks: code layouts invert exactly, every file rebuilds byte-identical, near-predicted codes cost little."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec import gguf_repo as G

try:                                        # gguf_repo dequantises through the gguf package; without it nothing here can run
    import gguf                             # noqa: F401
except ImportError:
    print("[SKIP] gguf repo tests: the optional 'gguf' package is not installed (pip install gguf)")
    raise SystemExit(0)

rng = np.random.default_rng(0)
FAILS = []
def check(name, ok):
    print("[%s] %s" % ("PASS" if ok else "FAIL", name)); ok or FAILS.append(name)

# 1. code layouts: bytes -> codes -> bytes is the identity on random bytes (every bit of the code region is used)
for ty, (bs, wpb, laws, cs, _) in G.BLOCK.items():
    cb = rng.integers(0, 256, (64, cs.stop - cs.start), dtype=np.uint8)
    check("layout round trip %s" % ty, np.array_equal(G.code_bytes(G.codes_of(cb, ty), ty), cb))
    if ty == "IQ3_S": continue              # 320 codes per block, not one per weight: covered by tests/test_ggufq_c.py
    # weight order agrees with gguf's own dequantisation: value(w) == value of a block whose every code is code(w)
    blk = rng.integers(0, 256, (64, bs), dtype=np.uint8)
    if ty != "Q8_0":
        for s in laws:
            if s.stop - s.start >= 2: blk[:, s.stop - 2:s.stop] = np.frombuffer(np.float16([0.01] * 64).tobytes(), np.uint8).reshape(64, 2)
        if ty in ("Q4_K", "Q5_K", "Q2_K"): blk[:, 2:4] = np.frombuffer(np.float16([0.003] * 64).tobytes(), np.uint8).reshape(64, 2) if ty != "Q2_K" else blk[:, 2:4]
    else:
        blk[:, 0:2] = np.frombuffer(np.float16([0.01] * 64).tobytes(), np.uint8).reshape(64, 2)
    v = G._dequant(blk, ty); q = G.codes_of(np.ascontiguousarray(blk[:, cs]), ty); lo, hi = G.BLOCK[ty][4]
    ok = True
    for c in range(lo, hi + 1):
        t = blk.copy(); t[:, cs] = G.code_bytes(np.full((64, wpb), c, np.int16), ty)
        m = q == c
        if m.any(): ok &= bool(np.allclose(G._dequant(t, ty)[m], v[m], equal_nan=True))
    check("weight order matches gguf dequant %s" % ty, ok)

def write(path, tensors):
    import gguf
    from gguf.constants import GGMLQuantizationType as T
    w = gguf.GGUFWriter(path, "llama"); w.add_name("fake"); w.add_tokenizer_model("gpt2")
    w.add_token_list(["tok%d" % i for i in range(300)])
    for name, arr, ty, shape in tensors:
        if ty is None: w.add_tensor(name, arr)
        else: w.add_tensor(name, np.ascontiguousarray(arr).view(np.uint8).reshape(shape[0], -1), raw_dtype=T[ty])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def near(ref, ty, noise):
    """K-quant blocks with a random law and codes = the prediction from ref, a share `noise` of codes moved by 1"""
    bs, wpb, laws, cs, (lo, hi) = G.BLOCK[ty]; n = ref.size // wpb
    blk = rng.integers(0, 256, (n, bs), dtype=np.uint8)
    if ty in ("Q4_K", "Q5_K"): blk[:, 0:4] = np.frombuffer(np.float16([0.01, 0.005] * n).tobytes(), np.uint8).reshape(n, 4)
    if ty == "Q6_K": blk[:, 208:210] = np.frombuffer(np.float16([0.003] * n).tobytes(), np.uint8).reshape(n, 2)
    q = G.predict(blk, ref.reshape(n, wpb), ty).astype(np.int32)
    q += (rng.random(q.shape) < noise) * rng.choice([-1, 1], q.shape)
    blk[:, cs] = G.code_bytes(np.clip(q, lo, hi).astype(np.int16), ty)
    return blk.reshape(-1)

try:                                        # the repo cases need the optional gguf module to build the fake files
    import gguf
    from gguf.constants import GGMLQuantizationType as T
except ImportError:
    print("[SKIP] repo pack / rebuild cases: the optional 'gguf' module is not installed")
    print("gguf repo tests %s" % ("passed (layouts only)" if not FAILS else "FAILED: " + ", ".join(FAILS)))
    sys.exit(1 if FAILS else 0)

with tempfile.TemporaryDirectory() as d:
    rows, cols = 64, 1024
    wa = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float16)
    wb = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float16)
    norm = np.ones(cols, np.float32)
    f16 = os.path.join(d, "m-f16.gguf"); write(f16, [("a.weight", wa, None, None), ("b.weight", wb, None, None), ("norm", norm, None, None)])
    q8 = os.path.join(d, "m-q8_0.gguf")
    write(q8, [("a.weight", gguf.quants.quantize(wa.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)),
               ("b.weight", gguf.quants.quantize(wb.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("norm", norm, None, None)])
    k = os.path.join(d, "m-q4_k_m.gguf"); q6b = near(wb.astype(np.float32).reshape(-1), "Q6_K", 0.0)
    write(k, [("a.weight", near(wa.astype(np.float32).reshape(-1), "Q4_K", 0.01), "Q4_K", (rows, cols)), ("b.weight", q6b, "Q6_K", (rows, cols)), ("norm", norm, None, None)])
    k5 = os.path.join(d, "m-q5_k_m.gguf")
    write(k5, [("a.weight", near(wa.astype(np.float32).reshape(-1), "Q5_K", 0.0), "Q5_K", (rows, cols)), ("b.weight", q6b, "Q6_K", (rows, cols)), ("norm", norm, None, None)])
    junk = os.path.join(d, "m-junk.gguf")
    write(junk, [("a.weight", rng.integers(0, 256, rows * cols // 256 * 144, dtype=np.uint8), "Q4_K", (rows, cols)),
                 ("b.weight", rng.integers(0, 256, rows * cols // 256 * 210, dtype=np.uint8), "Q6_K", (rows, cols)), ("norm", norm, None, None)])
    out = os.path.join(d, "repo.fdlg")
    r = G.pack([q8, k, junk, f16, k5], out, log=lambda s: print(s))
    check("reference is the F16 file", r["files"][0]["file"] == "m-f16.gguf")
    by = {x["file"]: x for x in r["files"]}
    check("near-predicted Q4_K/Q6_K file stored small (%.1f %%)" % by["m-q4_k_m.gguf"]["pct"], by["m-q4_k_m.gguf"]["pct"] < 25)
    check("Q6_K tensor shared between two files is a link", by["m-q5_k_m.gguf"]["pct"] < by["m-q4_k_m.gguf"]["pct"])
    rb = os.path.join(d, "rebuilt")
    G.unpack(out, rb, log=lambda s: print(s))
    for p in (f16, q8, k, k5, junk):
        check("byte-identical %s" % os.path.basename(p), open(p, "rb").read() == open(os.path.join(rb, os.path.basename(p)), "rb").read())
    rb2 = os.path.join(d, "one")
    G.unpack(out, rb2, ["m-q5_k_m.gguf"], log=lambda s: None)
    check("single-file unpack", open(k5, "rb").read() == open(os.path.join(rb2, "m-q5_k_m.gguf"), "rb").read())
    # sharded repo: the F16 and the Q4_K_M are each split in two files; the reference must be BOTH F16 shards
    s1 = os.path.join(d, "s-F16-00001-of-00002.gguf"); s2 = os.path.join(d, "s-F16-00002-of-00002.gguf")
    write(s1, [("a.weight", wa, None, None)]); write(s2, [("b.weight", wb, None, None), ("norm", norm, None, None)])
    t1 = os.path.join(d, "s-Q4_K_M-00001-of-00002.gguf"); t2 = os.path.join(d, "s-Q4_K_M-00002-of-00002.gguf")
    write(t1, [("b.weight", q6b, "Q6_K", (rows, cols))])
    write(t2, [("a.weight", near(wa.astype(np.float32).reshape(-1), "Q4_K", 0.01), "Q4_K", (rows, cols)), ("norm", norm, None, None)])
    box2 = os.path.join(d, "shards.fdlg"); r2 = G.pack([t2, s2, t1, s1], box2, log=lambda s: print(s))
    # a fork's own quant type (Ternary-Bonsai's PQ2_0 etc.): unknown id, length bounded by the next tensor; the file
    # parses, the unknown tensor is kept whole, the rest of the file is still served by the repo
    import struct
    pu = os.path.join(d, "u-T99.gguf")
    write(pu, [("a.weight", gguf.quants.quantize(wa.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("b.weight", wb, None, None), ("norm", norm, None, None)])
    raw = bytearray(open(pu, "rb").read()); at = raw.find(b"a.weight") + len(b"a.weight") + 4 + 16
    assert struct.unpack_from("<I", raw, at)[0] == 8; struct.pack_into("<I", raw, at, 99); open(pu, "wb").write(bytes(raw))
    from mlcodec.gguf_parse import parse
    tu = {t[0]: t for t in parse(bytes(raw))["tensors"]}
    check("unknown type id parses, bounded by the next tensor", tu["a.weight"][1] == "T99" and tu["a.weight"][3] + tu["a.weight"][4] <= tu["b.weight"][3]
          and tu["a.weight"][4] >= rows * cols // 32 * 34)
    pf = os.path.join(d, "u-F16.gguf"); write(pf, [("b.weight", wb, None, None), ("norm", norm, None, None)])
    box7 = os.path.join(d, "u.fdlg"); r7 = G.pack([pf, pu], box7, log=lambda s: print(s)); by7 = {x["file"]: x for x in r7["files"]}
    check("the file with an unknown type is no longer stored whole (%.1f %%, %.1f %% linked)" % (by7["u-T99.gguf"]["pct"], by7["u-T99.gguf"]["linked_pct"]),
          by7["u-T99.gguf"]["linked_pct"] > 30)
    rb8 = os.path.join(d, "u"); G.unpack(box7, rb8, log=lambda s: None)
    check("unknown-type repo byte-identical", all(open(p, "rb").read() == open(os.path.join(rb8, os.path.basename(p)), "rb").read() for p in (pf, pu)))
    check("reference = both F16 shards", {x["file"] for x in r2["files"][:2]} == {"s-F16-00001-of-00002.gguf", "s-F16-00002-of-00002.gguf"})
    # run 3's failures: the only float file is a projector (other tensors), and a second model sits in the same repo.
    # Every tensor gets its own seat: the main model's Q4_K is predicted from its own Q8_0, the tokenizer's Q8_0 from
    # its F32, the projector stands alone.
    proj = (rng.standard_normal((64, 512)) * 0.02).astype(np.float16)
    tk = (rng.standard_normal((32, 1024)) * 0.05).astype(np.float32)
    m_pj = os.path.join(d, "mm-mmproj-F16.gguf"); write(m_pj, [("v.proj", proj, None, None)])
    m_q8 = os.path.join(d, "mm-model-Q8_0.gguf")
    write(m_q8, [("a.weight", gguf.quants.quantize(wa.astype(np.float32), T.Q8_0), "Q8_0", (rows, cols)), ("norm", norm, None, None)])
    q8v = G._ref_values(open(m_q8, "rb").read(), [t for t in __import__("mlcodec.gguf_parse", fromlist=["parse"]).parse(open(m_q8, "rb").read())["tensors"] if t[0] == "a.weight"][0], 0, wa.size)
    m_q4 = os.path.join(d, "mm-model-Q4_K.gguf"); write(m_q4, [("a.weight", near(q8v, "Q4_K", 0.0), "Q4_K", (rows, cols)), ("norm", norm, None, None)])
    m_tf = os.path.join(d, "mm-tok-F32.gguf"); write(m_tf, [("t.weight", tk, None, None)])
    m_tq = os.path.join(d, "mm-tok-Q8_0.gguf"); write(m_tq, [("t.weight", gguf.quants.quantize(tk, T.Q8_0), "Q8_0", (32, 1024))])
    box6 = os.path.join(d, "mm.fdlg"); r6 = G.pack([m_pj, m_q8, m_q4, m_tf, m_tq], box6, log=lambda s: print(s)); by6 = {x["file"]: x for x in r6["files"]}
    check("model without float file: Q4_K served by its own Q8_0 (%.1f %%)" % by6["mm-model-Q4_K.gguf"]["pct"], by6["mm-model-Q4_K.gguf"]["pct"] < 25)
    check("second model: its Q8_0 served by its own F32 (%.1f %%)" % by6["mm-tok-Q8_0.gguf"]["pct"], by6["mm-tok-Q8_0.gguf"]["pct"] < 25)
    rb6 = os.path.join(d, "mm"); G.unpack(box6, rb6, log=lambda s: None)
    check("multi-model repo byte-identical", all(open(p, "rb").read() == open(os.path.join(rb6, os.path.basename(p)), "rb").read() for p in (m_pj, m_q8, m_q4, m_tf, m_tq)))
    rb7 = os.path.join(d, "mm1"); got = G.unpack(box6, rb7, ["mm-model-Q4_K.gguf"], log=lambda s: None)
    check("single file whose seat is in another file: rebuilt, helper files removed", [os.path.basename(g) for g in got] == ["mm-model-Q4_K.gguf"] and sorted(os.listdir(rb7)) == ["mm-model-Q4_K.gguf"]
          and open(m_q4, "rb").read() == open(os.path.join(rb7, "mm-model-Q4_K.gguf"), "rb").read())
    by2 = {x["file"]: x for x in r2["files"]}
    check("quant shards predicted across reference shards (%.1f / %.1f %%)" % (by2["s-Q4_K_M-00001-of-00002.gguf"]["pct"], by2["s-Q4_K_M-00002-of-00002.gguf"]["pct"]),
          by2["s-Q4_K_M-00001-of-00002.gguf"]["pct"] < 25 and by2["s-Q4_K_M-00002-of-00002.gguf"]["pct"] < 25)
    rb3 = os.path.join(d, "shards"); G.unpack(box2, rb3, log=lambda s: None)
    # legacy repacked types 31-33 (ARM-interleaved Q4_0, nibbles XOR 0x88): written as Q4_0, then bytes and type id patched
    import struct
    ilv_files = []
    for tid, (nm, nr, bsi) in {31: ("Q4_0_4_4", 4, 4), 32: ("Q4_0_4_8", 4, 8), 33: ("Q4_0_8_8", 8, 8)}.items():
        pth = os.path.join(d, "i-%s.gguf" % nm); q40 = near(wa.astype(np.float32).reshape(-1), "Q4_0", 0.01)
        write(pth, [("a.weight", q40, "Q4_0", (rows, cols)), ("norm", norm, None, None)])
        raw = bytearray(open(pth, "rb").read())
        from mlcodec.gguf_parse import parse
        t = [x for x in parse(bytes(raw))["tensors"] if x[0] == "a.weight"][0]
        raw[t[3]:t[3] + t[4]] = G.interleave(q40.reshape(-1, 18), cols, nr, bsi, 0x88).tobytes()
        at = raw.find(b"a.weight") + len(b"a.weight") + 4 + 16
        assert struct.unpack_from("<I", raw, at)[0] == 2; struct.pack_into("<I", raw, at, tid)
        open(pth, "wb").write(bytes(raw)); ilv_files.append(pth)
    f16b = os.path.join(d, "i-f16.gguf"); write(f16b, [("a.weight", wa, None, None), ("norm", norm, None, None)])
    box3 = os.path.join(d, "ilv.fdlg"); r3 = G.pack([f16b] + ilv_files, box3, log=lambda s: print(s))
    by3 = {x["file"]: x for x in r3["files"]}
    check("repacked types 31-33 predicted (%s)" % ", ".join("%.1f %%" % by3[os.path.basename(p)]["pct"] for p in ilv_files),
          all(by3[os.path.basename(p)]["pct"] < 25 for p in ilv_files))
    rb4 = os.path.join(d, "ilv"); G.unpack(box3, rb4, log=lambda s: None)
    check("repacked types byte-identical", all(open(p, "rb").read() == open(os.path.join(rb4, os.path.basename(p)), "rb").read() for p in ilv_files))
    # BF16 reference + an F16 file of the same weights: the F16 is predicted by rounding the BF16 (residual ~0)
    f32 = wa.astype(np.float32); u = f32.view(np.uint32)
    bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    pb = os.path.join(d, "b-BF16.gguf"); write(pb, [("a.weight", bf.view(np.uint8).reshape(rows, -1), "BF16", (rows, cols)), ("norm", norm, None, None)])
    ph = os.path.join(d, "b-F16.gguf"); write(ph, [("a.weight", (bf.astype(np.uint32) << 16).view(np.float32).astype(np.float16), None, None), ("norm", norm, None, None)])
    pq = os.path.join(d, "b-Q4_K.gguf"); write(pq, [("a.weight", near((bf.astype(np.uint32) << 16).view(np.float32).reshape(-1), "Q4_K", 0.01), "Q4_K", (rows, cols)), ("norm", norm, None, None)])
    box5 = os.path.join(d, "bf.fdlg"); r5 = G.pack([ph, pq, pb], box5, log=lambda s: print(s)); by5 = {x["file"]: x for x in r5["files"]}
    check("BF16 is the reference", r5["files"][0]["file"] == "b-BF16.gguf")
    check("F16 predicted from the BF16 (%.2f %%)" % by5["b-F16.gguf"]["pct"], by5["b-F16.gguf"]["pct"] < 5)
    rb5 = os.path.join(d, "bf"); G.unpack(box5, rb5, log=lambda s: None)
    check("BF16 repo byte-identical", all(open(p, "rb").read() == open(os.path.join(rb5, os.path.basename(p)), "rb").read() for p in (pb, ph, pq)))
    check("sharded repo byte-identical", all(open(p, "rb").read() == open(os.path.join(rb3, os.path.basename(p)), "rb").read() for p in (s1, s2, t1, t2)))
print("gguf repo tests %s" % ("passed" if not FAILS else "FAILED: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
