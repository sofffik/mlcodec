"""Direct test: python tests/test_rules_c.py. The whole-number front end in C (src_c/fdlr.c) against its Python prototypes.

Covered, for every part of the C library: it recovers the SAME WHOLE NUMBERS as the Python prototype (the package's
numpy reference, and the study's own scripts kept in tests/ref_rules.py), and the original bytes come back exactly.
  step finder      plain form (a catalogue angle, signed, float64 and float32), offset form (a packed weather field,
                   one correction per level), sparse tail, float noise; a stream written by C is read by numpy and back
  decimal grid     against the study's grid()
  decimal helpers  cut at 16 decimals / back to a double, against exact decimal arithmetic and Python's float()
  rates            shared window, counter / window, float-counter dyadic grid, against the study's functions
  median predictor against the numpy form; its inverse, on extreme values too
  containers       encode_each, encode_table, encode_records: exact, and what was found per column
Real stored samples (the files the study measured on) are used when present, skipped with a line otherwise; set
MLCODEC_SAO (the Silesia `sao` file), MLCODEC_ERA5 (a folder of ARCO-ERA5 chunks, needs numcodecs) and
MLCODEC_WESTERMO (a system-N.csv of the Westermo set) to point at them.
"""
import decimal, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcodec import rules, _fdlr
import ref_rules as ref

rng = np.random.default_rng(23)
FAILS = []


def check(name, ok, note=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, (" " + note) if note else ""), flush=True)
    ok or FAILS.append(name)


def bits(a):
    return np.ascontiguousarray(a).view(np.uint8)


def rebuild(v, r):
    return rules._apply(r["n"], r["ref"], r["step"], r["form"], v.dtype, r["corr"], r["levels"], r["nmin"])


class numpy_only:
    """inside: mlcodec.rules runs without the C library"""
    def __enter__(self):
        self.old = _fdlr.available; _fdlr.available = lambda: False
    def __exit__(self, *a):
        _fdlr.available = self.old


assert _fdlr.available(), "the fdlr library is not built (python build_lib.py)"

# ---------------------------------------------------------------- step finder: C against the numpy reference
def hms_radians(n_ms):
    """a catalogue converter's arithmetic: hours, minutes, seconds -> radians (leaves a few float steps of noise)"""
    h = n_ms // 3600000; m = (n_ms // 60000) % 60; s = (n_ms % 60000) / 1000.0
    return (h + m / 60.0 + s / 3600.0) * 15.0 * np.pi / 180.0


yy, xx = np.mgrid[0:181, 0:360]
smooth = np.rint(30000 + 20000 * np.sin(xx / 57.0) * np.cos(yy / 41.0) + 300 * rng.standard_normal((181, 360))).astype(np.int64)
CASES = [
    ("catalogue right ascension (float64, plain)", hms_radians(np.sort(rng.integers(0, 86_400_000, 60000))), 1),
    ("catalogue declination, signed (float64, plain)", rng.integers(-32_400_000, 32_400_000, 60000) * (np.pi / 648000e2), 1),
    ("proper motion, signed (float32, plain)", (rng.integers(-6000, 7000, 60000) * (np.pi / 43200e4)).astype(np.float32), 1),
    ("packed temperature field (float32, offset)", (212.3 + smooth * 0.00157).astype(np.float32), 0),
    ("packed wind field through zero (float32, offset)", (-38.4 + smooth * 0.00119).astype(np.float32), 0),
    ("packed pressure field (float32, offset)", (94000.0 + smooth * 0.172).astype(np.float32), 0),
    ("sparse tail (float64)", np.concatenate([np.arange(0, 20000), np.array([5_000_000, 9_000_000])]).astype(np.float64) * 0.3, None),
    ("unit 1e-4 with a shift (float64)", 1234.5 + rng.integers(0, 2 ** 20, 40000) * 1e-4, None),
    ("sparse on its grid: 3000 angles over 86 million units (float64, plain)", hms_radians(np.sort(rng.integers(0, 86_400_000, 3000))), 1),
    ("sparse on its grid: 20000 signed angles (float64, plain)", rng.integers(-32_400_000, 32_400_000, 20000) * (np.pi / 648000e2), 1),
    ("micro-degrees near 180 (float64): a unit 5e-10 of the largest value", 170.0 + rng.integers(0, 10 ** 8, 30000) * 1e-7, None),
]
for name, v, form in CASES:
    v = np.ascontiguousarray(v)
    c = _fdlr.detect(v, rules._noise(v, None), rules.MAX_BITS); p = rules.detect_py(v)
    ok = c is not None and p is not None
    if ok:
        ok = (np.array_equal(c["n"], p["n"]) and c["form"] == p["form"] and c["levels"] == p["levels"] and c["nmin"] == p["nmin"]
              and abs(c["step"] / p["step"] - 1) < 1e-12 and (form is None or c["form"] == form)
              and np.array_equal(bits(rebuild(v, c)), bits(v.ravel())) and np.array_equal(bits(rebuild(v, p)), bits(v.ravel())))
    check("step finder, C = numpy reference: " + name, ok,
          "(form %s, %d whole numbers %d..%d, correction max %d, %s)" % (("offset", "plain")[c["form"]], c["n"].size, c["n"].min(), c["n"].max(), np.abs(c["corr"]).max(),
                                                                       "one per level" if c["levels"] else "one per value") if c else "")

# the study's own step finders give the same whole numbers
v = CASES[1][1]; st, n_lab = ref.auto_step(v); c = _fdlr.detect(v, rules._noise(v, None), rules.MAX_BITS)
check("step finder, C = the study's plain-form search (sao2.py)", np.array_equal(c["n"], n_lab) and abs(c["step"] / st - 1) < 1e-12)
for k in (3, 4, 5):
    v = CASES[k][1]; R, s, n_lab, dtab = ref.affine(v); c = _fdlr.detect(v, rules._noise(v, None), rules.MAX_BITS)
    check("step finder, C = the study's offset-form search (era1.py): " + CASES[k][0], c["form"] == 0 and c["levels"] and np.array_equal(c["n"], n_lab) and abs(c["step"] / s - 1) < 1e-9)

# no rule: both say so
for name, v in (("random float32", (rng.standard_normal(50000) * 0.02).astype(np.float32)), ("random float64", rng.standard_normal(20000)),
                ("with a nan", np.concatenate([np.arange(999) * 0.5, [np.nan]])), ("too few distinct", np.where(rng.random(1000) < 0.5, 1.0, 2.0))):
    check("no rule, C = numpy reference: " + name, rules.detect(np.ascontiguousarray(v)) is None and rules.detect_py(v) is None)

# a stream written with the C library is read without it, and back; both rebuild the input
for name, v, _ in CASES[:6]:
    a = rules.encode(v, threads=2)
    with numpy_only():
        b = rules.encode(v, threads=2); back_a = rules.decode(a, threads=2)
    back_b = rules.decode(b, threads=2)
    check("stream written by C read by numpy and the reverse: " + name, np.array_equal(bits(back_a), bits(v)) and np.array_equal(bits(back_b), bits(v)) and back_a.shape == v.shape,
          "(%d and %d bytes)" % (len(a), len(b)))

# ---------------------------------------------------------------- ranks in a value-ordered dictionary
for name, v in (("packed field", np.tile(CASES[3][1], (2, 2))), ("with nan, infinities and -0.0", np.array([np.nan, np.inf, -np.inf, -0.0, 0.0, 1.5, -2.5, np.float32(np.nan)] * 600, np.float32)),
                ("float64, nan with payloads", np.concatenate([rng.integers(0, 300, 6000) * 0.37, np.frombuffer(np.array([0x7FF8000000000001, 0xFFF8000000000002, 0x7FF0000000000000], np.uint64).tobytes(), np.float64)])),
                ("uneven levels (a logarithmic scale)", np.exp(rng.integers(0, 500, 20000) / 37.0).astype(np.float32))):
    v = np.ascontiguousarray(v); c = _fdlr.rank(v, v.size // 4); p = rules.rank_py(v, v.size // 4)
    ok = c is not None and p is not None and np.array_equal(c[0], p[0]) and np.array_equal(bits(c[1]), bits(p[1])) and np.array_equal(bits(_fdlr.unrank(c[0], c[1])), bits(v.ravel()))
    blob = rules.encode(v, forms=("ranks",)); ok &= blob[11 + 8 * v.ndim] == 3 and np.array_equal(bits(rules.decode(blob)), bits(v))
    with numpy_only():
        ok &= np.array_equal(bits(rules.decode(blob)), bits(v)) and np.array_equal(bits(rules.decode(rules.encode(v, forms=("ranks",)))), bits(v))
    check("ranks, C = numpy reference, exact both ways: " + name, bool(ok), "(%d distinct of %d values, %.2f bits a value)" % (c[1].size, v.size, 8 * len(blob) / v.size) if c else "")
check("ranks refuse more distinct values than allowed, C = numpy reference", _fdlr.rank(rng.standard_normal(5000), 1250) is None and rules.rank_py(rng.standard_normal(5000), 1250) is None)
f = np.tile(CASES[3][1], (2, 2)); sizes = {k: len(rules.encode(f, forms=k)) for k in (("rule",), ("ranks",), ("grid", "rule", "ranks"))}
check("the shortest of rule and ranks is kept", sizes[("grid", "rule", "ranks")] == min(sizes.values()), "(rule %d, ranks %d bytes)" % (sizes[("rule",)], sizes[("ranks",)]))
wrong = refused = 0                                 # every body kind, damaged: refused or exact, never other values
for forms, v in ((("rule",), CASES[3][1]), (("ranks",), np.tile(CASES[3][1], (2, 2))), (("rule",), CASES[1][1]), (("grid",), np.round(rng.normal(20, 3, 6000), 2))):
    blob = rules.encode(v, forms=forms); assert blob[11 + 8 * v.ndim] == {"rule": 1, "grid": 2, "ranks": 3}[forms[0]]
    for t in range(300):
        c2 = bytearray(blob); k = int(rng.integers(0, len(c2)))
        if t % 3 == 0: c2[k] ^= 1 << int(rng.integers(0, 8))
        elif t % 3 == 1: c2 = c2[:k]
        else: c2[k:k + 4] = bytes(rng.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c2) - k]
        try:
            o = rules.decode(bytes(c2)); wrong += int(o.shape != v.shape or not np.array_equal(bits(o), bits(v)))
        except ValueError:
            refused += 1
check("each body kind (offset rule, ranks, plain rule, decimal grid), 1200 damaged streams: %d refused, 0 returned other values" % refused, wrong == 0)

# ---------------------------------------------------------------- a rule that holds for all values but a few listed ones
base = rng.integers(0, 300000, 30000) / 900.0                       # a monitoring rate: a whole number over 900
for name, v, nexc in (("gaps (nan) in a rate column", np.where(rng.random(30000) < 0.002, np.nan, base), None),
                      ("1 % of the values off the grid, and nan", np.where(rng.random(30000) < 0.01, base + rng.random(30000) * 0.0007, np.where(rng.random(30000) < 0.001, np.nan, base)), None),
                      ("few distinct values, a tenth of them strays", np.where(rng.random(30000) < 0.012, rng.random(30000) * 0.9, rng.integers(0, 700, 30000) / 900.0), None),
                      ("an infinity in a packed float32 field", np.where(rng.random(CASES[3][1].shape) < 0.001, np.float32(np.inf), CASES[3][1]).astype(np.float32), None)):
    v = np.ascontiguousarray(v); blob = rules.encode(v); plain = rules.encode(v, forms=("grid", "rule", "ranks")); back = rules.decode(blob)
    with numpy_only():
        back2 = rules.decode(blob)
    check("exceptions listed, the rule kept for the rest: " + name, blob[11 + 8 * v.ndim] == 4 and np.array_equal(bits(back), bits(v)) and np.array_equal(bits(back2), bits(v)) and len(blob) < (0.97 if "few distinct" in name else 0.8) * len(plain),   # with few distinct values ranks are close behind
          "(%d bytes; %d without the exception list)" % (len(blob), len(plain)))
flat = np.where(rng.random(30000) < 0.01, base + 0.0004, base); o = _fdlr.outliers(flat, 1e-12, 0.03)
check("the stray values are the ones flagged", o is not None and np.array_equal(o, flat != base))
check("data on no grid has no stray values to list", _fdlr.outliers(rng.standard_normal(30000), 1e-12, 0.03) is None and rules.encode(rng.standard_normal(30000))[19] == 0)
noisy = rng.standard_normal(20000) * 1e-3 + rng.integers(0, 50, 20000) * 0.37      # near a grid, not on it: no rule may be claimed
check("a fit with corrections as wide as the float is refused", rules.encode(noisy)[19] in (0, 3) and np.array_equal(bits(rules.decode(rules.encode(noisy))), bits(noisy)))
wrong = refused = 0
vexc = np.where(rng.random(30000) < 0.01, np.nan, base); blob = rules.encode(vexc); assert blob[19] == 4
for t in range(400):
    c2 = bytearray(blob); k = int(rng.integers(0, len(c2)))
    if t % 3 == 0: c2[k] ^= 1 << int(rng.integers(0, 8))
    elif t % 3 == 1: c2 = c2[:k]
    else: c2[k:k + 4] = bytes(rng.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c2) - k]
    try:
        o2 = rules.decode(bytes(c2)); wrong += int(o2.shape != vexc.shape or not np.array_equal(bits(o2), bits(vexc)))
    except ValueError:
        refused += 1
check("exception body, 400 damaged streams: %d refused, 0 returned other values" % refused, wrong == 0)

# ---------------------------------------------------------------- decimal grid
for name, v in (("two decimals", np.round(rng.normal(20, 3, 50000), 2)), ("memory in 4096-byte pages", rng.integers(0, 4_000_000, 50000) * 4096.0),
                ("halves and quarters", rng.integers(-800, 800, 50000) / 4.0), ("one decimal, load average", np.round(rng.random(50000) * 9, 1)),
                ("six decimals", np.round(rng.random(50000) * 1000, 6))):
    c = _fdlr.grid(v); p = ref.grid(v); q = rules.grid_py(v)     # the study's grid has no base: its whole numbers are base + m * g of ours
    ok = (c is not None and p is not None and c[1] == p[1] and np.array_equal(c[3] + c[0] * c[2], p[0] * p[2]) and np.array_equal(c[0], q[0]) and c[1:] == q[1:]
          and np.array_equal(bits(_fdlr.grid_apply(*c, v.dtype)), bits(v)))
    check("decimal grid, C = numpy reference = the study's grid(): " + name, ok, "((%d + n * %d) / %d)" % (c[3], c[2], c[1]) if c else "")
v32 = np.round(rng.normal(20, 3, 50000), 1).astype(np.float32); c = _fdlr.grid(v32); p = rules.grid_py(v32)
check("decimal grid on float32, C = numpy reference", c is not None and np.array_equal(c[0], p[0]) and c[1:] == p[1:] and np.array_equal(bits(_fdlr.grid_apply(*c, v32.dtype)), bits(v32)))
dec = (-38.4 + smooth * 0.00119).astype(np.float32); c = _fdlr.grid(dec)     # decimal step AND decimal offset: the grid must come down to the levels
check("decimal field with a decimal offset: the grid's whole numbers are the levels", c is not None and c[1] == 100000 and c[2] == 119 and np.array_equal(c[0], (smooth - smooth.min()).ravel()))
f32 = (280.0 + rng.random(5000) * 30).astype(np.float32)        # every float32 near 280 equals float32(n / 100000): that is not a grid
check("a float32 column finer than any decimal grid is not one (float32 has 24 bits)", _fdlr.grid(f32) is None and rules.grid_py(f32) is None)
for name, v in (("random", rng.standard_normal(5000)), ("a counter rate", rng.integers(0, 5000, 5000) * 1000.0 / 20013.0)):
    check("not a decimal grid, C = the study's grid(): " + name, _fdlr.grid(v) is None and ref.grid(v) is None)
# -0.0: the study's grid() accepts it (its check compares n / M before n becomes a whole number) and would rebuild +0.0;
# the C code and the package's numpy reference judge on the whole number and refuse, and the array still round-trips
z = np.array([1.5, -0.0, 2.5] * 100)
check("a column with -0.0 is not a decimal grid (the study's grid() took it and lost the sign)", _fdlr.grid(z) is None and rules.grid_py(z) is None and ref.grid(z) is not None
      and np.array_equal(bits(rules.decode(rules.encode(z))), bits(z)))
check("a column with a nan is not a decimal grid", _fdlr.grid(np.array([1.5, np.nan] * 100)) is None and rules.grid_py(np.array([1.5, np.nan] * 100)) is None)

# ---------------------------------------------------------------- decimal helpers (whole-number arithmetic in C)
decimal.getcontext().prec = 80
gs = np.concatenate([rng.random(3000) * 90, rng.random(2000) * 1e-3, rng.random(1000) * 1e-9, np.ldexp(rng.integers(1, 2 ** 53, 1000).astype(np.float64), -45),
                     [1e-16, 0.99999999999999989, 1.0, 89.999999999999986, 2.5e-17, 5e-324, 511.99999999999994]])
okc = all(_fdlr.cut16(g) == int((decimal.Decimal(float(g)) * 10 ** 16).to_integral_value(decimal.ROUND_FLOOR)) for g in gs.tolist())
check("cut at 16 decimals = exact decimal arithmetic (%d doubles)" % gs.size, okc and _fdlr.cut16(0.0) == 0 and _fdlr.cut16(-1.0) == 0 and _fdlr.cut16(float("nan")) == 0 and _fdlr.cut16(600.0) == 0)
qs = np.concatenate([rng.integers(1, 9 * 10 ** 17, 6000), rng.integers(1, 10 ** 6, 1000), [1, 2, 5, 10 ** 16, 10 ** 16 + 1, 9 * 10 ** 17 - 1, 2 ** 53 + 1, 3 * 2 ** 53 + 3]])
check("whole number of 1e-16 -> the nearest double = Python's float() (%d numbers)" % qs.size, all(_fdlr.q2f(q) == float("%de-16" % q) for q in qs.tolist()) and _fdlr.q2f(0) == 0.0 and _fdlr.q2f(-5) == 0.0)
# the study cut the TEXT '%.25f': that rounds at the 25th decimal first, so a value whose decimals 17..25 are all 9 is
# carried up (1e-16 as a double is 9.99999999999999979e-17: the text says 1 unit, the exact cut says 0). C cuts exactly.
gq = gs[(gs > 0) & (gs < 90)]; lab = ref.cut16_q(gq); mine = np.array([_fdlr.cut16(g) for g in gq.tolist()]); diff = np.flatnonzero(lab != mine)
check("the study's text cut ('%.25f' without its last 9 digits) = the C cut, except where the text rounds up through nine 9s",
      diff.size <= 1 and all(gq[i] == 1e-16 for i in diff), "(%d of %d differ)" % (diff.size, gq.size))

# ---------------------------------------------------------------- monitoring rates
def monitoring_table(rows, seed):
    """a node-exporter-like table: decimal gauges, memory in pages, counter rates over a shared scrape window, rates of
    float seconds counters cut at 16 decimals, a plain float column; a few rows that fit nothing"""
    r = np.random.default_rng(seed)
    T = np.full(rows, 20000, np.int64); odd = r.random(rows) < 0.006; T[odd] = 20000 + r.integers(-86, 44, int(odd.sum()))
    Tf = T.astype(np.float64); cols = {}
    cols["load"] = np.round(r.random(rows) * 4, 2); cols["mem"] = r.integers(400_000, 4_000_000, rows) * 4096.0; cols["up"] = np.full(rows, 2.0)
    for k, top in (("irq", 30000), ("ctx", 90000), ("forks", 40), ("rd", 2_000_000), ("wr", 50_000_000)):
        cols[k] = np.cumsum(r.integers(-max(3, top // 50), max(3, top // 50) + 1, rows)).clip(0, top) * 1000.0 / Tf
    for k, hz, start in (("cpu-user", 100, 3.1e6), ("cpu-sys", 100, 9.4e5), ("io-time", 1000, 4.2e4)):
        counter = start + np.cumsum(r.integers(0, hz // 4, rows + 1)) / hz      # seconds, as a float: its resolution is its last bit
        g = np.diff(counter) * 1000 / Tf
        cols[k] = ref.q_to_float(ref.cut16_q(g))                                 # the exporter's text, cut at 16 decimals
    cols["temp"] = 40 + r.standard_normal(rows)
    for k in ("irq", "cpu-user"):                                                # rows that fit no rule
        bad = r.integers(0, rows, 5); cols[k][bad] = r.random(5) * 77.7
    return list(cols), np.ascontiguousarray(np.array(list(cols.values())).T)


names, tab = monitoring_table(12000, 5)
left = [tab[:, j].copy() for j, k in enumerate(names) if k not in ("load", "mem", "up")]
Tc, bc = _fdlr.windows(np.array(left)); Tp, bp = ref.windows(left)
check("shared scrape window, C = the study's windows()", Tc is not None and bc == bp == 20000 and np.array_equal(Tc, Tp), "(%.2f %% of rows off the base)" % (100 * np.mean(Tc != bc)))
Tf = Tp.astype(np.float64)
for k in ("irq", "ctx", "forks", "rd", "wr"):
    v = np.ascontiguousarray(tab[:, names.index(k)]); c = _fdlr.count_fwd(v, Tc); p = ref.count_col(v, Tf)
    ok = c is not None and p is not None and all(np.array_equal(a, b) for a, b in zip(c, p))
    if ok:
        back = _fdlr.count_inv(c[0], c[1], Tc); ok = np.array_equal(bits(back[~c[2]]), bits(v[~c[2]]))
    check("counter / window, C = the study's count_col(): " + k, ok, "(%d exceptions)" % c[2].sum() if c else "")
for k in ("cpu-user", "cpu-sys", "io-time"):
    v = np.ascontiguousarray(tab[:, names.index(k)]); c = _fdlr.fcount_fwd(v, Tc, ref.BK); p = ref.fcount_col(v, Tf)
    ok = c is not None and p is not None and all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b for a, b in zip(c, p))
    if ok:
        back = _fdlr.fcount_inv(c[0], c[1], c[2], c[3], c[4], Tc, ref.BK); ok = np.array_equal(bits(back[~c[5]]), bits(v[~c[5]]))
    check("float-counter dyadic grid, C = the study's fcount_col(): " + k, ok, "(step 1/%d s, 2^-%d..2^-%d, %d exceptions)" % (c[4], c[3].min(), c[3].max(), c[5].sum()) if c else "")
check("a plain float column is neither kind", _fdlr.count_fwd(np.ascontiguousarray(tab[:, names.index("temp")]), Tc) is None and _fdlr.fcount_fwd(np.ascontiguousarray(tab[:, names.index("temp")]), Tc, ref.BK) is None)

notes = []; blob = rules.encode_table(tab, threads=2, explain=notes); back = rules.decode_table(blob, threads=2)
kinds = [("const" if "const" in s else "grid" if s.startswith("grid") else "count" if s.startswith("counter") else "fcount" if s.startswith("float counter") else "other") for s in notes[1:]]
want = ["grid", "grid", "const"] + ["count"] * 5 + ["fcount"] * 3 + ["other"]
check("monitoring table: exact, every column recovered as its kind", np.array_equal(bits(back), bits(tab)) and back.shape == tab.shape and kinds == want,
      "(%.2f bits a value of 64; %s)" % (8 * len(blob) / tab.size, notes[0]))
wrong = refused = 0                                # damaged: refused or exact, never other values (float-counter columns included)
for t in range(400):
    c2 = bytearray(blob); k = int(rng.integers(0, len(c2)))
    if t % 3 == 0: c2[k] ^= 1 << int(rng.integers(0, 8))
    elif t % 3 == 1: c2 = c2[:k]
    else: c2[k:k + 4] = bytes(rng.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c2) - k]
    try:
        o = rules.decode_table(bytes(c2)); wrong += int(o.shape != tab.shape or not np.array_equal(bits(o), bits(tab)))
    except ValueError:
        refused += 1
check("monitoring table with float-counter columns, 400 damaged streams: %d refused, 0 returned other values" % refused, wrong == 0)
td = np.ascontiguousarray(np.column_stack([tab, tab[:, names.index("irq")], tab[:, names.index("cpu-user")], tab[:, names.index("irq")]])); nd_ = []; bd = rules.encode_table(td, explain=nd_)
check("monitoring table: a column that repeats an earlier one costs 5 bytes", np.array_equal(bits(rules.decode_table(bd)), bits(td)) and sum(x.startswith("same as column") for x in nd_) == 3 and len(bd) <= len(blob) + 15)
check("monitoring table: effort 0 and one thread are exact too", np.array_equal(bits(rules.decode_table(rules.encode_table(tab, threads=1, effort=0), threads=1)), bits(tab)))
# -0.0 in a rate column (a real export holds 53,505 of them): rint(-0.0) is -0.0 as a double and 0 as a whole number;
# the first C version took the correction against the double and the column came back as +0.0
tz = tab.copy(); tz[::7, names.index("irq")] = -0.0; tz[:, names.index("forks")] = -0.0; tz[5::11, names.index("load")] = -0.0; tz[3::13, names.index("cpu-sys")] = -0.0
check("monitoring table with -0.0 in counter, grid and float-counter columns: exact", np.array_equal(bits(rules.decode_table(rules.encode_table(tz))), bits(tz)))
for name, t in (("no rows", np.zeros((0, 3))), ("no columns", np.zeros((5, 0))), ("one row", np.array([[1.5, 2.0, np.nan]])), ("nan and inf columns", np.array([[1.0, np.nan, np.inf, 2.5]] * 40) * rng.random((40, 1)))):
    b2 = rules.decode_table(rules.encode_table(t)); check("monitoring table edge: " + name, b2.shape == t.shape and np.array_equal(bits(b2), bits(np.ascontiguousarray(t))))

# ---------------------------------------------------------------- the 2-D median predictor and its inverse
ok = True
for a in (smooth, rng.integers(-2 ** 63, 2 ** 63 - 1, (37, 53), dtype=np.int64, endpoint=True), np.full((5, 7), -2 ** 63), np.array([[2 ** 63 - 1, -2 ** 63], [-2 ** 63, 2 ** 63 - 1]]),
          rng.integers(-9, 9, (1, 40)), rng.integers(-9, 9, (40, 1)), np.array([[7]]), np.zeros((0, 4), np.int64)):
    a = np.ascontiguousarray(a, np.int64)
    with np.errstate(over="ignore"):
        r_c = _fdlr.med_fwd(a); ok &= (a.size == 0 or np.array_equal(r_c, ref.med_resid(a))) and np.array_equal(_fdlr.med_inv(r_c), a)
    with numpy_only():
        with np.errstate(over="ignore"):
            ok &= np.array_equal(rules.median_residual(a), r_c) and (a.size > 3000 or np.array_equal(rules.median_restore(r_c), a))
check("median predictor: C = numpy form, inverse exact (extreme values wrap)", bool(ok), "(smooth field: mean |residual| %.1f against %.1f for the previous value)" % (np.abs(_fdlr.med_fwd(smooth)).mean(), np.abs(np.diff(smooth.ravel())).mean()))

# ---------------------------------------------------------------- one rule per slice
cube = np.stack([(200.0 + 10 * k + (smooth[:90, :180] + 40 * k) * (0.01 + 0.001 * k)).astype(np.float32) for k in range(6)])
b1 = rules.encode_each(cube, threads=1); b4 = rules.encode_each(cube, threads=4)
check("one rule per slice: exact, the same bytes on 1 and 4 threads, smaller than one rule for all", b1 == b4 and np.array_equal(bits(rules.decode(b4, threads=4)), bits(cube)) and len(b1) < len(rules.encode(cube)),
      "(%d bytes against %d as one array)" % (len(b1), len(rules.encode(cube))))

# ---------------------------------------------------------------- fixed-size records
def catalogue(n, layout):
    r = np.random.default_rng(31); rec = np.zeros(n, layout)
    rec["ra"] = hms_radians(np.sort(r.integers(0, 86_400_000, n))); rec["dec"] = r.integers(-32_000_000, 32_000_000, n) * (np.pi / 648000e2)
    rec["sp"] = r.choice(np.array([b"A0", b"K2", b"G5", b"F8", b"M1", b"B9"]), n); rec["mag"] = r.integers(-150, 1500, n) * 10
    rec["pra"] = (r.integers(-5000, 5000, n) * (np.pi / 43200e4)).astype(np.float32); rec["pdec"] = (r.integers(-5000, 5000, n) * (np.pi / 648000e3)).astype(np.float32)
    return rec


sao_dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
for name, dt in (("the catalogue layout", sao_dt), ("big-endian fields", np.dtype([("ra", ">f8"), ("dec", ">f8"), ("sp", "S2"), ("mag", ">i2"), ("pra", ">f4"), ("pdec", ">f4")])),
                 ("aligned layout with padding", np.dtype([("sp", "S2"), ("ra", "<f8"), ("mag", "<i2"), ("dec", "<f8"), ("pra", "<f4"), ("pdec", "<f4")], align=True))):
    rec = catalogue(20000, dt); raw = bytearray(rec.tobytes())
    if "padding" in name:
        pad = np.frombuffer(raw, np.uint8).reshape(len(rec), dt.itemsize).copy(); pad[:, 2:8] = rng.integers(0, 256, (len(rec), 6)); raw = bytearray(pad.tobytes())   # padding bytes must survive
    data = b"H" * 28 + bytes(raw) + b"xyz"; notes = []
    blob = rules.encode_records(data, dt, offset=28, threads=2, explain=notes); back = rules.decode_records(blob, threads=2)
    plain = sum("value = n * " in s for s in notes)
    check("records: exact, the four angle fields found as whole numbers x unit: " + name, back == data and plain == 4, "(%d bytes of %d = %.1f %%)" % (len(blob), len(data), 100 * len(blob) / len(data)))
for name, data, dt, off in (("no whole record", b"abc", sao_dt, 0), ("header only", b"H" * 28, sao_dt, 28), ("sub-array and nested fields", catalogue(300, sao_dt).tobytes() * 2, np.dtype([("a", sao_dt), ("b", "<f8", (3,)), ("c", "u1", 4)]), 0)):
    check("records edge: " + name, rules.decode_records(rules.encode_records(data, dt, offset=off)) == data)

# ---------------------------------------------------------------- calibrated images back to whole counts
def sdss_forward(dn, sky, calib, drop=14):
    """the study's forward model (imaging/scripts/r2_sdss_invcal.py): float32((float32(dn) - sky) * calib), mantissa
    rounded to nearest at `drop` dropped bits"""
    v = ((dn.astype(np.float32) - sky.astype(np.float32)) * calib[None, :]).astype(np.float32)
    u = v.view(np.uint32).astype(np.int64); u = ((u + (1 << (drop - 1))) >> drop) << drop
    return u.astype(np.uint32).view(np.float32)


Hc, Wc = 300, 400
grid_ = (1000 + 40 * rng.standard_normal((40, 52))).astype(np.float32); yi_ = np.linspace(-0.4, 39.4, Hc).astype(np.float32); xi_ = np.linspace(-0.4, 51.4, Wc).astype(np.float32)
sky_c = rules.sky_image(grid_, yi_, xi_)
yy0 = np.clip(np.floor(yi_.astype(np.float64)), 0, 39).astype(int); yy1 = np.clip(np.floor(yi_.astype(np.float64)) + 1, 0, 39).astype(int); ty = (yi_.astype(np.float64) - np.floor(yi_.astype(np.float64)))[:, None]
xx0 = np.clip(np.floor(xi_.astype(np.float64)), 0, 51).astype(int); xx1 = np.clip(np.floor(xi_.astype(np.float64)) + 1, 0, 51).astype(int); tx = (xi_.astype(np.float64) - np.floor(xi_.astype(np.float64)))[None, :]
g64 = grid_.astype(np.float64); sky_np = ((1 - ty) * ((1 - tx) * g64[yy0][:, xx0] + tx * g64[yy0][:, xx1]) + ty * ((1 - tx) * g64[yy1][:, xx0] + tx * g64[yy1][:, xx1])).astype(np.float32)
check("sky image: C = the numpy form (linear, edges held)", np.array_equal(bits(sky_c), bits(sky_np)))
dn_ = (1000 + rng.poisson(60, (Hc, Wc)) + (rng.random((Hc, Wc)) < 0.002) * rng.integers(100, 30000, (Hc, Wc))).astype(np.int64)
calib_ = (0.005 * (1 + 0.02 * rng.standard_normal(Wc))).astype(np.float32); img_ = sdss_forward(dn_, sky_c, calib_)
n_c, esc_c = _fdlr.cal_fwd(img_, calib_, sky_c, 0, _fdlr.cal_drop(img_))
faint = dn_ - sky_c < 250                             # 9 mantissa bits hold a faint pixel's count exactly; a bright one is rounded, several counts give its float
check("calibrated image (SDSS form): no pixel left over; the counts are the ones it was made from wherever 9 bits can hold them",
      _fdlr.cal_drop(img_) == 14 and not esc_c.any() and np.array_equal(n_c[faint], dn_[faint]) and np.array_equal(bits(sdss_forward(n_c, sky_c, calib_)), bits(img_)), "(%.1f %% of the pixels are faint)" % (100 * faint.mean()))
blobc = rules.encode_calibrated(img_, calib_, sky_c, "sdss"); backc = rules.decode_calibrated(blobc, calib_, sky_c)
check("calibrated image (SDSS form): exact, a small share of the float image", np.array_equal(bits(backc), bits(img_)) and len(blobc) < 0.3 * img_.nbytes, "(%.2f bits a pixel of 32)" % (8 * len(blobc) / img_.size))
img_x = img_.copy(); img_x[5, 7] = np.float32(3.14159); img_x[100, 200] = np.float32(np.nan); img_x[299, 399] = np.float32(-1e-30)
blobx = rules.encode_calibrated(img_x, calib_, sky_c, "sdss"); check("calibrated image: pixels no count reproduces are kept as they are", blobx is not None and np.array_equal(bits(rules.decode_calibrated(blobx, calib_, sky_c)), bits(img_x)))
check("an image that is not calibrated counts is refused (None)", rules.encode_calibrated(rng.standard_normal((Hc, Wc)).astype(np.float32), calib_, sky_c, "sdss") is None)
expo = (1200 + 30 * rng.standard_normal((Hc, Wc))).astype(np.float32); expo[:20] = 0; expo[40:44, 50:60] = np.float32(-1.1e30)       # no exposure, and the archive's "no data" value
cnt_ = rng.poisson(3, (Hc, Wc)).astype(np.float32); ratio = np.where(expo > 0, cnt_ / np.where(expo > 0, expo, 1), 0).astype(np.float32)
blobr = rules.encode_calibrated(ratio, expo, None, "ratio"); n_r, esc_r = _fdlr.cal_fwd(ratio, expo, None, 1, 0)
check("calibrated image (counts / exposure): exact; the counts come back wherever there is exposure", np.array_equal(bits(rules.decode_calibrated(blobr, expo)), bits(ratio)) and not esc_r.any() and np.array_equal(n_r[expo > 0], cnt_[expo > 0].astype(np.int64)),
      "(%.2f bits a pixel of 32)" % (8 * len(blobr) / ratio.size))
ok = True
for bad in (lambda: rules.decode_calibrated(blobc, calib_ * np.float32(1.001), sky_c), lambda: rules.decode_calibrated(blobc, calib_, None), lambda: rules.decode_calibrated(blobc, calib_[:-1], sky_c), lambda: rules.decode_calibrated(b"nope" * 20, calib_)):
    try:
        bad(); ok = False
    except ValueError:
        pass
check("another calibration than the one used, or a wrong shape, is refused", ok)
wrong = refused = 0
for t in range(400):
    c2 = bytearray(blobx); k = int(rng.integers(0, len(c2)))
    if t % 3 == 0: c2[k] ^= 1 << int(rng.integers(0, 8))
    elif t % 3 == 1: c2 = c2[:k]
    else: c2[k:k + 4] = bytes(rng.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c2) - k]
    try:
        o2 = rules.decode_calibrated(bytes(c2), calib_, sky_c); wrong += int(not np.array_equal(bits(o2), bits(img_x)))
    except ValueError:
        refused += 1
check("calibrated image, 400 damaged streams: %d refused, 0 returned other values" % refused, wrong == 0)

# ---------------------------------------------------------------- real stored samples
def sample(env, default):
    p = os.environ.get(env, default)
    return p if p and os.path.exists(p) else None


p = sample("MLCODEC_SAO", "C:/tmp/industry/sao/dl/sao.bin")
if p is None:
    print("[SKIP] Silesia sao: file not present (set MLCODEC_SAO)")
else:
    data = open(p, "rb").read(); rec = np.frombuffer(data[28:], sao_dt); ok = True; t0 = time.time()
    for f in ("ra", "dec", "pra", "pdec"):
        v = np.ascontiguousarray(rec[f]); c = _fdlr.detect(v, rules._noise(v, None), rules.MAX_BITS); q = rules.detect_py(v); st, n_lab = ref.auto_step(v)
        ok &= c is not None and c["form"] == 1 and np.array_equal(c["n"], q["n"]) and np.array_equal(c["n"], n_lab) and np.array_equal(bits(rebuild(v, c)), bits(v))
    check("REAL Silesia sao: C = numpy reference = the study's search, whole numbers of all four float columns", bool(ok), "(%d records, %.1f s)" % (len(rec), time.time() - t0))
    blob = rules.encode_records(data, sao_dt, offset=28); back = rules.decode_records(blob)
    check("REAL Silesia sao: file rebuilt byte for byte, under 2,140,000 bytes", back == data and len(blob) < 2_140_000, "(%d bytes of %d; OpenZL trained 3,516,649)" % (len(blob), len(data)))

d = sample("MLCODEC_ERA5", "C:/tmp/industry/era5/dl")
try:
    import numcodecs
except ImportError:
    numcodecs = None
if d is None or numcodecs is None:
    print("[SKIP] ARCO-ERA5 chunks: folder not present (set MLCODEC_ERA5) or numcodecs missing")
else:
    for f in sorted(x for x in os.listdir(d) if x.endswith(".1000000") and ".L" not in x)[:4]:
        v = np.frombuffer(numcodecs.Blosc().decode(open(os.path.join(d, f), "rb").read()), "<f4").reshape(721, 1440)
        c = _fdlr.detect(v, rules._noise(v, None), rules.MAX_BITS); q = rules.detect_py(v); lab = ref.affine(v); blob = rules.encode(v)
        ok = (c is not None and lab is not None and c["levels"] and c["form"] == q["form"] and np.array_equal(c["n"], q["n"]) and np.array_equal(c["n"], lab[2])   # either form: rain starts at 0 and takes the plain one
              and np.array_equal(bits(rules.decode(blob)), bits(v)))
        check("REAL ERA5 %s: C = numpy reference = the study's search; exact" % f.split(".")[0], ok, "(%s form, %d levels, %.2f bits a value of 32)" % (("offset", "plain")[c["form"]], c["corr"].size, 8 * len(blob) / v.size) if c else "")

p = sample("MLCODEC_WESTERMO", "C:/tmp/industry/telemetry2/dl/westermo/system-1.csv")
if p is None:
    print("[SKIP] Westermo monitoring set: file not present (set MLCODEC_WESTERMO)")
else:
    names = open(p).readline().strip().split(",")[1:]; full = np.loadtxt(p, delimiter=",", skiprows=1)[:, 1:]; part = np.ascontiguousarray(full[:20000])
    left = [np.ascontiguousarray(part[:, j]) for j in range(part.shape[1]) if not (part[:, j] == part[0, j]).all() and ref.grid(np.ascontiguousarray(part[:, j])) is None]
    Tc, bc = _fdlr.windows(np.array(left)); Tp, bp = ref.windows(left); ok = Tc is not None and bc == bp and np.array_equal(Tc, Tp); nc = nf = 0
    for v in left:
        c = _fdlr.count_fwd(v, Tc); q = ref.count_col(v, Tp.astype(np.float64))
        if (c is None) != (q is None): ok = False
        elif c is not None: ok &= all(np.array_equal(a, b) for a, b in zip(c, q)); nc += 1
        else:
            c = _fdlr.fcount_fwd(v, Tc, ref.BK); q = ref.fcount_col(v, Tp.astype(np.float64))
            if (c is None) != (q is None): ok = False
            elif c is not None: ok &= all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b for a, b in zip(c, q)); nf += 1
    check("REAL Westermo server 1, first 20000 rows: C = the study's functions (window, %d counter and %d float-counter columns)" % (nc, nf), bool(ok) and nc >= 5 and nf >= 3)
    t0 = time.time(); blob = rules.encode_table(full); te = time.time() - t0; back = rules.decode_table(blob)
    check("REAL Westermo server 1, whole month: exact", np.array_equal(bits(back), bits(full)), "(%.2f bits a value of 64, %d x %d, encode %.1f s)" % (8 * len(blob) / full.size, full.shape[0], full.shape[1], te))

print("rule C tests " + ("FAILED: " + ", ".join(FAILS) if FAILS else "passed"))
raise SystemExit(1 if FAILS else 0)
