"""Direct test: python tests/test_rules.py. The whole-number front end (mlcodec.rules).

The study's widest finding was that published float data is often not float at all: a star catalogue stores angles in
units of 1/1000 mas, a weather archive stores 16-bit GRIB packing, a monitoring exporter stores counter increases over
one scrape window. It lived in the study's own scripts; this checks it as part of the package.

Covered: the rule is found and the data rebuilt BIT FOR BIT on every shape it was measured on; the three traps that
each cost a day in the study (a sparse tail defeats an anchor at the minimum, float noise looks like a step, near zero
one correction per value costs more than the whole numbers); data with no rule still round-trips; a damaged stream is
refused instead of returning wrong values.
"""
import os, struct, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec import rules

rng = np.random.default_rng(11)
FAILS = []


def check(name, ok, note=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, (" " + note) if note else ""))
    ok or FAILS.append(name)


def trip(name, a, want_rule=True, bar=None):
    """encode, decode, compare bit for bit; `bar` is a share of raw it must beat"""
    a = np.ascontiguousarray(a)
    blob = rules.encode(a, level=1, threads=2)
    back = rules.decode(blob, threads=2)
    ok = (back.dtype == a.dtype and back.shape == a.shape
          and np.array_equal(back.view(np.uint8), a.view(np.uint8)))
    share = len(blob) / a.nbytes
    found = rules.detect(a) is not None
    note = "(%.1f %% of raw, %.2f bits a value%s)" % (100 * share, 8 * len(blob) / a.size, "" if found else ", no rule")
    check("exact: " + name, ok and found == want_rule and (bar is None or share < bar), note)
    return share


# ---- the shapes the study measured on
unit = np.pi / 43200e3                                   # 1/1000 mas, the sao catalogue's RA unit
trip("angle = whole number x pi/43200e3 (float64)", np.sort(rng.integers(0, 86_400_000, 100000)).astype(np.float64) * unit, bar=0.45)
n16 = rng.integers(0, 65536, (361, 288)).astype(np.float64)
trip("16-bit packed field (float32, 2-D)", (250.0 + n16 * 0.0017).astype(np.float32), bar=0.60)
trip("two decimals (float64)", rng.integers(0, 100000, 50000) / 100.0, bar=0.45)
trip("counter / shared window (float64)", rng.integers(0, 4000, 50000) * 1000.0 / 20000.0, bar=0.30)
trip("float32 on a 1/1024 grid", (rng.integers(-50000, 50000, 50000) / 1024.0).astype(np.float32), bar=0.70)

# ---- no rule: the fallback must still be exact
trip("random float32 (no rule)", (rng.standard_normal(50000) * 0.02).astype(np.float32), want_rule=False)
trip("random float64 (no rule)", rng.standard_normal(20000), want_rule=False)

# ---- the three traps
sparse = np.concatenate([np.arange(0, 20000), np.array([5_000_000, 9_000_000])]).astype(np.float64) * 0.25
check("a sparse tail does not defeat the step search", rules.detect(sparse) is not None,
      "(the study's first version anchored at the minimum and failed here)")

noise = (np.arange(30000) * 0.5).astype(np.float64)
noise[::997] = np.nextafter(noise[::997], np.inf)        # a few values one ulp off: gaps far below the step
r = rules.detect(noise)
check("float noise is not mistaken for the step", r is not None and abs(r["step"] - 0.5) < 1e-9,
      "(step found %.17g)" % (r["step"] if r else float("nan")))

near0 = (250.0 + rng.integers(0, 4096, (64, 64)) * 1e-6).astype(np.float32)
near0[0, :] = 250.0                                      # a whole row exactly at the reference
r = rules.detect(near0)
check("one correction per level where the data has levels", r is not None and r["levels"],
      "(%d levels for %d values)" % ((r["corr"].size if r else 0), near0.size))

# ---- awkward input
for name, a in (("all values equal", np.full(1000, 2.5)),
                ("two values", np.where(rng.random(1000) < 0.5, 1.0, 2.0)),
                ("one value and a nan", np.concatenate([np.full(999, 1.0), [np.nan]])),
                ("with an infinity", np.concatenate([np.arange(999) * 0.5, [np.inf]])),
                ("too short", np.arange(8) * 0.5),
                ("all distinct, no grid", np.cumsum(rng.random(1000)))):
    a = np.ascontiguousarray(a)
    blob = rules.encode(a, level=1, threads=2)
    back = rules.decode(blob, threads=2)
    check("exact and no crash: " + name, np.array_equal(back.view(np.uint8), a.view(np.uint8)))

try:
    rules.encode(np.arange(100, dtype=np.int32))
    ok = False
except TypeError:
    ok = True
check("an integer array is refused with TypeError", ok)

# ---- a damaged stream is refused, never silently wrong
good = rules.encode((250.0 + rng.integers(0, 4096, 4096) * 1e-6).astype(np.float32), level=1, threads=2)
bad = [("wrong magic", b"XXXXXXXX" + good[8:]),
       ("wrong version", good[:8] + bytes([99]) + good[9:]),
       ("truncated", good[:len(good) // 2]),
       ("a length past the end", good[:11 + 8] + struct.pack("<BBB", 1, 146, 0) + good[11 + 8 + 3:])]
for name, b in bad:
    try:
        rules.decode(b, threads=2)
        ok = False
    except Exception:
        ok = True
    check("refused: " + name, ok)

# edge shapes: an empty array and a 0-d array come back as they went in
for arr in (np.zeros((0,), np.float32), np.zeros((3, 0), np.float64), np.float32(2.5), np.array(-1.25, np.float64)):
    back = rules.decode(rules.encode(arr))
    check("edge shape %s %s" % (np.shape(arr), np.asarray(arr).dtype), back.shape == np.shape(arr) and back.dtype == np.asarray(arr).dtype and back.tobytes() == np.asarray(arr).tobytes())
try: rules.encode(np.arange(5)); check("an integer array is refused", False)
except TypeError: check("an integer array is refused", True)
# a damaged stream is refused or decodes exactly - never other values (every kind of stream: rule, packed, fallback)
_rng = np.random.default_rng(11)
for label, arr in (("rule + packed whole numbers", (np.round(_rng.normal(20, 3, 6000), 1)).astype(np.float32)),
                   ("grid", (np.round(_rng.normal(0, 50, (60, 100))) * 0.25).astype(np.float64)),
                   ("no rule (fallback)", _rng.standard_normal(4000).astype(np.float32))):
    blob = bytearray(rules.encode(arr)); wrong = refused = exact = 0
    for q in np.concatenate((np.arange(min(64, len(blob))), _rng.integers(0, len(blob), 600))):
        b2 = bytearray(blob); b2[int(q)] ^= 1 << int(_rng.integers(0, 8))
        try:
            out = rules.decode(bytes(b2))
            if out.shape == arr.shape and out.dtype == arr.dtype and out.tobytes() == arr.tobytes(): exact += 1
            else: wrong += 1
        except ValueError: refused += 1
    check("damaged %s stream: %d refused, %d exact, %d wrong" % (label, refused, exact, wrong), wrong == 0)
print("rule front-end tests " + ("FAILED: " + ", ".join(FAILS) if FAILS else "passed"))
raise SystemExit(1 if FAILS else 0)
