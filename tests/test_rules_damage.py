"""Damage robustness of the four byte containers in mlcodec.rules.

Every container is damaged 600 times (flip one bit / truncate / overwrite up to 4 bytes, like test_damaged in
test_ints.py) plus 64 header copies (one bit flipped in each of the first 64 bytes): a damaged container must be
REFUSED with ValueError or decode to exactly the original; any other exception type, or a wrong value, is a failure.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlcodec.rules as rules

SEED = 2026                 # fixed seed for building the inputs
DAMAGE_SEED = 9             # fixed seed for the damage
SP = np.array([b"A0", b"K2", b"G5", b"F8", b"M1"])
REC_DTYPE = np.dtype([("ra", "<f8"), ("dec", ">f8"), ("sp", "S2"), ("mag", "<i2"), ("pm", "<f4")])


def same_array(o, a):
    """exactly the original array: dtype, shape, bytes"""
    try:
        return o.dtype == a.dtype and o.shape == a.shape and o.tobytes() == a.tobytes()
    except Exception:
        return False


def _run(name, blob, orig, decode, same, kind, k, c, tally):
    """one damaged copy; tally = [refused, exact, wrong]"""
    try:
        o = decode(bytes(c))
    except ValueError:
        tally[0] += 1
    except Exception as e:
        raise AssertionError("container %s, damage kind %s, position k=%d, exception type %s: %s"
                             % (name, kind, k, type(e).__name__, e)) from e
    else:
        if same(o, orig):
            tally[1] += 1
        else:
            tally[2] += 1


def damaged_checks(name, blob, orig, decode, same, rng):
    """600 damaged copies + 64 first-byte header flips; returns (refused, exact); asserts wrong == 0"""
    n = len(blob); tally = [0, 0, 0]
    # undamaged must round-trip exactly first
    o = decode(bytes(blob))
    assert same(o, orig), name + ": undamaged round trip not exact"
    for t in range(600):
        c = bytearray(blob); k = int(rng.integers(0, n))
        if t % 3 == 0:                                                        # flip one random bit of byte k
            c[k] ^= 1 << int(rng.integers(0, 8)); kind = "flip bit"
        elif t % 3 == 1:                                                      # truncate the container to k bytes
            c = c[:k]; kind = "truncate"
        else:                                                                 # overwrite up to 4 bytes at k with random bytes
            c[k:k + 4] = bytes(rng.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c) - k]; kind = "overwrite"
        _run(name, blob, orig, decode, same, kind, k, c, tally)
    for k in range(64):                                                       # headers sit in the first bytes
        c = bytearray(blob); c[k] ^= 1 << int(rng.integers(0, 8))
        _run(name, blob, orig, decode, same, "flip bit", k, c, tally)
    refused, exact, wrong = tally
    assert wrong == 0, name + ": %d damaged copies decoded to wrong values" % wrong
    return refused, exact


def test_rules():
    """container 1: rules.encode / rules.decode on five arrays; each first round-trips exactly undamaged"""
    rng = np.random.default_rng(SEED)
    plain_signed = rng.integers(-3_000_000, 3_000_000, 6000) * (np.pi / 648000e2)
    offset_levels = (250.0 + rng.integers(0, 4096, (60, 100)) * 1.7e-3).astype(np.float32)
    decimal_grid = np.round(rng.normal(20, 3, 6000), 2)
    no_rule = rng.standard_normal(4000).astype(np.float32)
    cases = [
        ("plain signed", plain_signed, {}),
        ("offset levels", offset_levels, {}),
        ("decimal grid", decimal_grid, {}),
        ("no rule", no_rule, {}),
        ("effort 0", offset_levels, {}),                                      # encoded with effort=0 below
    ]
    r = np.random.default_rng(DAMAGE_SEED); refused = exact = 0
    for label, a, _ in cases:
        a = np.ascontiguousarray(a)
        effort = 0 if label == "effort 0" else 1
        blob = rules.encode(a, effort=effort)
        name = "container1/" + label
        nref, nex = damaged_checks(name, blob, a, rules.decode, same_array, r)
        refused += nref; exact += nex
    print("[PASS] container 1 rules.encode: 5 arrays exact; %d damaged copies refused, %d exact, 0 wrong" % (refused, exact))


def test_encode_each():
    """container 2: rules.encode_each / rules.decode on a 2+D array, every a[i] coded on its own"""
    rng = np.random.default_rng(SEED + 1)
    a = np.stack([(200.0 + 10 * k + rng.integers(0, 2000, (40, 64)) * (0.01 + 0.001 * k)).astype(np.float32) for k in range(5)])
    blob = rules.encode_each(a)
    name = "container2/rules.encode_each"
    refused, exact = damaged_checks(name, blob, a, rules.decode, same_array, np.random.default_rng(DAMAGE_SEED))
    print("[PASS] container 2 rules.encode_each: exact; %d damaged copies refused, %d exact, 0 wrong" % (refused, exact))


def test_table():
    """container 3: rules.encode_table / rules.decode_table on a float64 (rows, columns) table"""
    rng = np.random.default_rng(SEED + 2); rows = 3000
    a = np.empty((rows, 6), np.float64)
    a[:, 0] = 4.0                                                             # constant
    a[:, 1] = rng.integers(0, 100_000, rows) * 4096.0
    a[:, 2] = np.round(rng.random(rows) * 100, 2)
    T = np.full(rows, 20000, np.int64)                                        # scrape window, shared by both columns
    mask = rng.random(rows) < 0.01                                            # about 1 % of rows differ
    T[mask] = 20000 + rng.integers(-80, 80, int(mask.sum()))
    a[:, 3] = rng.integers(0, 5000, rows) * 1000.0 / T                        # n * 1000.0 / T, n differs per column
    a[:, 4] = rng.integers(0, 5000, rows) * 1000.0 / T
    a[:, 5] = rng.standard_normal(rows)
    blob = rules.encode_table(a)
    name = "container3/rules.encode_table"
    refused, exact = damaged_checks(name, blob, a, rules.decode_table, same_array, np.random.default_rng(DAMAGE_SEED))
    print("[PASS] container 3 rules.encode_table: exact; %d damaged copies refused, %d exact, 0 wrong" % (refused, exact))


def test_records():
    """container 4: rules.encode_records / rules.decode_records on fixed-size records; returns bytes"""
    rng = np.random.default_rng(SEED + 3); n = 5000
    rec = np.empty(n, REC_DTYPE)
    rec["ra"] = np.sort(rng.integers(0, 86_400_000, n)) * (np.pi / 43200e3)
    rec["dec"] = rng.integers(-32_000_000, 32_000_000, n) * (np.pi / 648000e2)
    rec["sp"] = SP[rng.integers(0, len(SP), n)]
    rec["mag"] = rng.integers(-150, 1500, n) * 10
    rec["pm"] = (rng.integers(-5000, 5000, n) * 7.27e-9).astype(np.float32)
    data = b"HEADERHEADERHEADERHEADERHEAD" + rec.tobytes() + b"xyz"
    blob = rules.encode_records(data, REC_DTYPE, offset=28)
    name = "container4/rules.encode_records"
    same = lambda o, orig: isinstance(o, bytes) and o == orig
    refused, exact = damaged_checks(name, blob, data, rules.decode_records, same, np.random.default_rng(DAMAGE_SEED))
    print("[PASS] container 4 rules.encode_records: exact; %d damaged copies refused, %d exact, 0 wrong" % (refused, exact))


def test_wrong_calls():
    """each wrong call must raise ValueError or TypeError"""
    made_rules = rules.encode(np.arange(100.0))                               # a container made by rules.encode
    made_table = rules.encode_table(np.zeros((4, 4), np.float64))             # a container made by rules.encode_table
    bad = [
        lambda: rules.decode(b"nope"),
        lambda: rules.decode_table(b"nope" * 20),
        lambda: rules.decode_records(b"nope" * 20),
        lambda: rules.encode(np.arange(100)),
        lambda: rules.encode_table(np.zeros((4, 4), np.float32)),
        lambda: rules.encode_each(np.zeros(8, np.float32)),
        lambda: rules.decode_table(made_rules),
        lambda: rules.decode_records(made_table),
    ]
    for f in bad:
        try:
            f(); raise AssertionError("accepted a wrong call")
        except (ValueError, TypeError):
            pass
    print("[PASS] wrong calls: 8 raised ValueError or TypeError")


if __name__ == "__main__":
    test_rules(); test_encode_each(); test_table(); test_records(); test_wrong_calls()
    print("rule damage tests passed")
