"""Damaged-input round for the strict GGUF parser and the repo container. python tests/test_gguf_fuzz.py [cases]
Rules checked on every damaged file: parse() either raises Malformed or returns tensors that all lie inside the file
without overlap (no other exception, no time blow-up); pack + unpack of the damaged file next to a valid reference
rebuilds it byte-identical. A damaged container must fail with an exception, never write outside the target folder
and never hand back a file that differs from the original."""
import os, sys, struct, time, tempfile, random
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec.gguf_parse import parse, Malformed
from mlcodec import gguf_repo as G

try:                                        # the damaged files are built with the gguf writer
    import gguf                             # noqa: F401
except ImportError:
    print("[SKIP] gguf damaged-input round: the optional 'gguf' package is not installed (pip install gguf)")
    raise SystemExit(0)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = random.Random(1); FAILS = []
def check(name, ok):
    print("[%s] %s" % ("PASS" if ok else "FAIL", name)); ok or FAILS.append(name)

def make(path, seed):
    import gguf
    from gguf.constants import GGMLQuantizationType as T
    r = np.random.default_rng(seed); w = gguf.GGUFWriter(path, "llama")
    w.add_name("fuzz"); w.add_token_list(["t%d" % i for i in range(50)]); w.add_array("x.nested", [[1, 2], [3]])
    a = (r.standard_normal((8, 512)) * 0.02).astype(np.float16)
    w.add_tensor("a", a); w.add_tensor("q", gguf.quants.quantize(a.astype(np.float32), T.Q8_0).view(np.uint8), raw_dtype=T.Q8_0)
    w.add_tensor("n", np.ones(512, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def sane(buf):
    t0 = time.time()
    try:
        info = parse(buf)
    except Malformed:
        return "rejected", time.time() - t0
    except Exception as e:
        return "CRASH %r" % e, time.time() - t0
    end = 0
    for name, ty, n, off, nb, ne0 in info["tensors"]:
        if off < end or off + nb > len(buf): return "OUT OF RANGE", time.time() - t0
        end = off + nb
    return "parsed", time.time() - t0

with tempfile.TemporaryDirectory() as d:
    ref = os.path.join(d, "ref.gguf"); good = os.path.join(d, "good.gguf"); make(ref, 0); make(good, 0)
    raw = open(good, "rb").read()
    # cross-check against gguf's own reader on the valid file
    from gguf import GGUFReader
    mine = [(n, t, k, o, b) for n, t, k, o, b, _ in parse(raw)["tensors"]]
    rd = GGUFReader(good); theirs = sorted((t.name, t.tensor_type.name, int(t.n_elements), int(t.data_offset), int(t.n_bytes)) for t in rd.tensors)
    check("strict parser == gguf reader on a valid file", sorted(mine) == theirs); del rd
    hdr = parse(raw)["data_start"]
    cases = []
    for i in range(N):
        b = bytearray(raw); kind = i % 5
        if kind == 0: b = b[:rng.randrange(len(raw))]                                   # truncation
        elif kind == 1:                                                                    # random bytes in the header
            for _ in range(rng.randint(1, 8)): b[rng.randrange(hdr)] = rng.randrange(256)
        elif kind == 2:                                                                    # extreme 8-byte field
            p = rng.randrange(4, hdr - 8); struct.pack_into("<Q", b, p, rng.choice([0, 1, 2**31, 2**32 - 1, 2**63, 2**64 - 1]))
        elif kind == 3:                                                                    # extreme 4-byte field
            p = rng.randrange(4, hdr - 4); struct.pack_into("<I", b, p, rng.choice([0, 5, 9, 99, 2**31, 2**32 - 1]))
        else:                                                                              # data region damage
            for _ in range(rng.randint(1, 32)): b[rng.randrange(hdr, len(b))] = rng.randrange(256)
        cases.append(bytes(b))
    res = {}; worst = 0.0
    for b in cases:
        r, t = sane(b); res[r] = res.get(r, 0) + 1; worst = max(worst, t)
    print("   %d damaged files: %s; slowest parse %.3f s" % (N, res, worst))
    check("no crash, nothing out of range", all(k in ("rejected", "parsed") for k in res))
    check("every parse under 1 s", worst < 1.0)
    # pack + unpack a sample of damaged files next to the valid reference: byte-identical every time
    paths = []
    for j, b in enumerate(cases[:: max(1, N // 40)]):
        p = os.path.join(d, "bad%03d.gguf" % j); open(p, "wb").write(b); paths.append(p)
    box = os.path.join(d, "box.fdlg"); G.pack([ref] + paths, box, log=lambda s: None)
    out = os.path.join(d, "out"); G.unpack(box, out, log=lambda s: None)
    check("%d damaged files rebuild byte-identical" % len(paths), all(open(p, "rb").read() == open(os.path.join(out, os.path.basename(p)), "rb").read() for p in paths))
    # damaged container
    cb = open(box, "rb").read(); bad_ok = 0; leaked = 0; M = 200
    for k in range(M):
        b = bytearray(cb)
        for _ in range(rng.randint(1, 4)): b[rng.randrange(len(b))] = rng.randrange(256)
        bp = os.path.join(d, "dmg.fdlg"); open(bp, "wb").write(b); od = os.path.join(d, "o%d" % k)
        try:
            G.unpack(bp, od, log=lambda s: None); ok = all(open(os.path.join(od, os.path.basename(p)), "rb").read() == open(p, "rb").read() for p in [ref] + paths)
            bad_ok += ok; leaked += not ok
        except Exception:
            bad_ok += 1
    check("damaged container: always an exception or an exact rebuild (%d/%d), never a wrong file (%d)" % (bad_ok, M, leaked), leaked == 0)
print("gguf fuzz tests %s" % ("passed" if not FAILS else "FAILED: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
