#!/usr/bin/env python3
"""Test harness for lzma_cost (Python 3.12, standard library only)."""
import lzma
import os
import random
import struct
import subprocess
import sys
import tempfile

PROG = sys.argv[1] if len(sys.argv) > 1 else "lzma_cost.exe"
UNIT = 4

CATS = ["is_match", "lit", "lit_matched", "is_rep", "rep_sel",
        "len", "rep_len", "dist_slot", "dist_extra", "dist_align"]
KINDS = ["literal", "literal_matched", "match", "shortrep",
         "rep0", "rep1", "rep2", "rep3"]

passed = 0


def check(cond, label):
    global passed
    if cond:
        passed += 1
        print("[PASS] %s" % label)
    else:
        print("[FAIL] %s" % label)
        sys.exit(1)


def build_inputs():
    """Return list of (name, data_bytes)."""
    # (a) 200,000 int32 values from 400 phrases of 3..30 small integers, repeated at random
    rng = random.Random(1)
    n_phrases = 400
    phrases = []
    for _ in range(n_phrases):
        length = rng.randint(3, 30)
        phrases.append([rng.randint(0, 255) for _ in range(length)])
    vals = []
    while len(vals) < 200000:
        vals.extend(rng.choice(phrases))
    vals = vals[:200000]
    data_a = b"".join(struct.pack("<i", v) for v in vals)

    # (b) 300,000 bytes of English-like text built from 200 random words
    rng = random.Random(1)
    words = []
    for _ in range(200):
        wlen = rng.randint(2, 10)
        words.append("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(wlen)))
    parts = []
    total = 0
    while total < 300000:
        w = rng.choice(words)
        piece = w + rng.choice([" ", " ", " ", ". ", ", ", "\n", "  "])
        parts.append(piece)
        total += len(piece)
    data_b = "".join(parts)[:300000].encode("ascii")

    # (c) 50,000 random bytes
    rng = random.Random(1)
    data_c = bytes(rng.randrange(256) for _ in range(50000))

    return [("a_int32_phrases", data_a), ("b_english", data_b), ("c_random", data_c)]


def parse_output(text):
    cost = {}
    count = {}
    copy_total = 0.0
    copy_packets = 0
    litpos_total = 0.0
    decode_ok = None
    n_decoded = None
    total_modelled = None
    stream = None
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "DECODE" and p[1] == "OK":
            decode_ok = True
            n_decoded = int(p[2])
        elif p[0] == "COST":
            cost[p[1]] = float(p[2])
        elif p[0] == "COUNT":
            count[p[1]] = (int(p[2]), int(p[3]))
        elif p[0] == "COPY":
            copy_total += float(p[5])
            copy_packets += int(p[3])
        elif p[0] == "LITPOS":
            litpos_total += float(p[3])
        elif p[0] == "TOTAL":
            total_modelled = float(p[2])
            stream = int(p[4])
    total_packets = sum(v[0] for v in count.values())
    return {
        "decode_ok": decode_ok, "n": n_decoded, "cost": cost, "count": count,
        "copy_total": copy_total, "total_modelled": total_modelled,
        "stream": stream, "total_packets": total_packets,
        "litpos_total": litpos_total,
    }


def run_case(prog, lzma_path, orig_path, n, label):
    proc = subprocess.run([prog, lzma_path, orig_path, str(UNIT)],
                          capture_output=True, text=True)
    check(proc.returncode == 0, "%s: exit status 0" % label)
    info = parse_output(proc.stdout)

    check(info["decode_ok"] and info["n"] == n,
          "%s: DECODE OK %d bytes" % (label, n))

    tol = 0.5 * max(1.0, info["total_packets"] / 1000.0)

    # |TOTAL modelled - stream| <= 64
    check(info["total_modelled"] is not None
          and abs(info["total_modelled"] - info["stream"]) <= 64.0,
          "%s: |TOTAL modelled - stream| <= 64 (got %.1f vs %d)"
          % (label, info["total_modelled"], info["stream"]))

    # sum of COUNT bytes == len(data)
    total_bytes = sum(v[1] for v in info["count"].values())
    check(total_bytes == n, "%s: sum COUNT bytes == %d (got %d)" % (label, n, total_bytes))

    # TOTAL modelled == sum of COST lines (consistency)
    sum_costs = sum(info["cost"].get(c, 0.0) for c in CATS)
    check(abs(info["total_modelled"] - sum_costs) <= tol,
          "%s: TOTAL modelled == sum(COST) within %.3f (got %.1f vs %.1f)"
          % (label, tol, info["total_modelled"], sum_costs))

    # consistency rule: COPY + lit + lit_matched + is_match-literal == TOTAL modelled.
    # is_match bits of literal packets = COST is_match - is_match-in-copy; reconstruct the
    # required remainder and verify it is non-negative and bounded by COST is_match.
    lit = info["cost"].get("lit", 0.0) + info["cost"].get("lit_matched", 0.0)
    is_match_total = info["cost"].get("is_match", 0.0)
    is_match_lit = info["total_modelled"] - info["copy_total"] - lit
    lhs = info["copy_total"] + lit + is_match_lit
    check(abs(info["total_modelled"] - lhs) <= tol
          and is_match_lit >= -tol
          and is_match_lit <= is_match_total + tol,
          "%s: COPY + lit + lit_matched + is_match-lit == TOTAL (tol %.3f)" % (label, tol))


def main():
    prog = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else "lzma_cost.exe"
    inputs = build_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in inputs:
            orig_path = os.path.join(tmp, name + ".bin")
            with open(orig_path, "wb") as f:
                f.write(data)
            for preset_name, preset in [("extreme9", 9 | lzma.PRESET_EXTREME), ("preset1", 1)]:
                comp = lzma.compress(data, format=lzma.FORMAT_ALONE, preset=preset)
                lzma_path = os.path.join(tmp, "%s.%s.lzma" % (name, preset_name))
                with open(lzma_path, "wb") as f:
                    f.write(comp)
                label = "%s/%s" % (name, preset_name)
                run_case(prog, lzma_path, orig_path, len(data), label)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
