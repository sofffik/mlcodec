"""Damaged step files against mlcodec.replay (run under sanitizer-built libraries on Linux).
(1) random bit flips / truncations; (2) CRAFTED headers: one field changed and the header checksum recomputed, so the
parser's own checks (not the checksum) must catch it. Counts: rejected, harmless (decoded equal), WRONG (decoded different)."""
import hashlib, json, struct, sys, os, copy
import numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], "tests")); sys.path.insert(0, sys.argv[1])
import mlcodec
from mlcodec import replay as R
from test_replay import step_data, same
N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
rng = np.random.default_rng(54)
def split(b):
    hl = struct.unpack("<I", b[8:12])[0]; return json.loads(b[12:12 + hl]), b[20 + hl:]
def join(h, data):
    hb = json.dumps(h, separators=(",", ":")).encode(); return R.MAGIC + struct.pack("<I", len(hb)) + hb + hashlib.blake2b(hb, digest_size=8).digest() + data
def craft(h, r):
    h = copy.deepcopy(h); t = h["tensors"][int(r.integers(len(h["tensors"])))]; c = int(r.integers(14)); what = ""
    if c == 0: t["n"] += int(r.choice([-1, 1, 1000, 1 << 40])); what = "n"
    elif c == 1: t["n"] += 1; t["shape"] = [t["n"]]; what = "n+shape"
    elif c == 2: t["shape"] = [x + 1 for x in t["shape"]]; t["n"] = int(np.prod(t["shape"])); what = "shape+n bigger"
    elif c == 3: t["group"] = int(r.choice([-1, 1 - t["group"], 7])); what = "group"
    elif c == 4: k = str(r.choice(list(t["parts"]))); t["parts"][k][0] += int(r.choice([-1, 1, 1 << 30])); what = "offset " + k
    elif c == 5: k = str(r.choice(list(t["parts"]))); t["parts"][k][1] += int(r.choice([-1, 1, 1 << 30])); what = "length " + k
    elif c == 6: t["grad_dtype"] = "float32" if t["grad_dtype"] == "bfloat16" else "bfloat16"; what = "grad dtype"
    elif c == 7: h["kind"] = str(r.choice([k for k in R.KINDS if k != h["kind"]])); what = "kind"
    elif c == 8: s = h["groups"][0]["scalars"]; i = int(r.integers(len(s))); s[i] = float(float.fromhex(s[i]) * 1.0000001).hex(); what = "scalar"
    elif c == 9: h["groups"][0]["scalars"].pop(); what = "scalar count"
    elif c == 10: k = str(r.choice([k for k in t["parts"] if k != "g"])); del t["parts"][k]; what = "part removed"
    elif c == 11: o = h["tensors"][int(r.integers(len(h["tensors"])))]; t["name"], o["name"] = o["name"], t["name"]; what = "names swapped"
    elif c == 12: ks = [k for k in t["parts"] if k != "g"]; a, b = ks[0], ks[-1]; t["parts"][a], t["parts"][b] = t["parts"][b], t["parts"][a]; what = "parts swapped"
    else: h["tensors"].append(copy.deepcopy(t)); what = "tensor twice"
    return h, what
tot = {"random": [0, 0, 0], "crafted": [0, 0, 0]}; wrong_kinds = {}
for kind in R.KINDS:
    prev, grads, groups, new = step_data(kind, seed=7, perturb=0.02); blob = R.encode_step(kind, groups, prev, grads, new)
    h0, data = split(blob)
    for t in range(N):
        if t % 2 == 0:
            b = bytearray(blob)
            if t % 20 == 10: b = b[:int(rng.integers(0, len(b)))]
            else:
                for _ in range(int(rng.integers(1, 6))): i = int(rng.integers(0, len(b))); b[i] ^= 1 << int(rng.integers(0, 8))
            mode, what = "random", ""
        else:
            h, what = craft(h0, rng); b = join(h, data); mode = "crafted"
        try: out = R.load_step(bytes(b), prev)
        except (mlcodec.DecodeError, ValueError, OSError): tot[mode][0] += 1; continue
        if same(out, new): tot[mode][1] += 1
        else: tot[mode][2] += 1; wrong_kinds[what] = wrong_kinds.get(what, 0) + 1
for m, (a, b, c) in tot.items(): print("replay %s damage: %d trials, %d rejected, %d harmless, %d WRONG" % (m, a + b + c, a, b, c))
print("WRONG by crafted field:", wrong_kinds or "none")
