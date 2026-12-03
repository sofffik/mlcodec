"""One table for "the size of a version held on a card" (docs/DISCREPANCIES.md item 1.6), read from the raw result
files already in the repository. Nothing is measured here: the script only parses and counts.
usage: python research/finish/versions_sizes.py > research/finish/results/versions_sizes.txt

Sources (research/ckpt-pub/):
  results/r47_result-ubuntu-latest.txt   19 fine-tunes of three bases, the ladder computed on a CPU runner (same list as round 45)
  results/r49_result-ubuntu-latest.txt   6 fine-tunes of Qwen2.5-7B, the ladder computed on a CPU runner
  colab/card_T4.txt                      12 of those fine-tunes held on a Tesla T4 and switched there
  colab/card2_L4.txt, card2_part2.txt    4 Qwen2.5-7B fine-tunes on an L4 (the first 69 % of the values fit the card)
  colab/kernel_results.txt               3 SmolLM2-360M fine-tunes on an L4 with the Triton kernel (sizes include block offsets)"""
import os, re, statistics, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ckpt-pub")
NAME = re.compile(r"^\s+([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)")
LAD = re.compile(r"ladder ([\d\-]+) =\s*([\d.]+)% of a full copy")


def read(rel): return open(os.path.join(R, rel), encoding="utf-8", errors="replace").read().split("\n")


def cpu_list(rel):
    rows = []; name = None
    for l in read(rel):
        m = NAME.match(l)
        if m and "ladder" not in l: name = m.group(1)
        m = LAD.search(l)
        if m and name: rows.append((name, m.group(1), float(m.group(2)))); name = None
    return rows


def r49():
    rows = []
    for l in read("results/r49_result-ubuntu-latest.txt"):
        m = re.match(r"^\s+([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+) \(BF16\).*card ladder ([\d\-]+) ([\d.]+)%", l)
        if m: rows.append((m.group(1), m.group(2), float(m.group(3))))
    return rows


def card(rel):
    rows = []; name = None
    for l in read(rel):
        m = NAME.match(l)
        if m and "ladder" not in l and "switch" not in l: name = m.group(1)
        m = LAD.search(l)
        if m and name: rows.append((name, m.group(1), float(m.group(2)))); name = None
        elif "nothing to store" in l and name: rows.append((name, "-", 0.0)); name = None
    return rows


def kernel():
    rows = []
    for l in read("colab/kernel_results.txt"):
        m = re.match(r"^\s+([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+): .*ladder ([\d\-]+) = ([\d.]+)% of a full copy", l)
        if m: rows.append((m.group(1), m.group(2), float(m.group(3))))
    return rows


def show(title, rows):
    print("\n== %s: %d versions" % (title, len(rows)))
    for n, lad, p in sorted(rows, key=lambda r: r[2]): print("   %6.1f %%   ladder %-11s %s" % (p, lad, n))
    v = sorted(p for _, _, p in rows)
    if v: print("   range %.1f-%.1f %%, median %.1f %%" % (v[0], v[-1], statistics.median(v)))
    return v


def main():
    print("Size of one more version held next to its base, as a share of a full 16-bit copy (exact ladder of fixed-width streams)")
    a = cpu_list("results/r47_result-ubuntu-latest.txt"); show("19 fine-tunes of Qwen2.5-0.5B, SmolLM2-360M, Qwen2.5-1.5B (CPU runner, round 47)", a)
    rel = [r for r in a if r[2] < 100.0]; show("the same without the four whose ladder is 16 bits (no relation to the base in bits)", rel)
    light = [r for r in a if r[1].startswith("2-") and r[2] > 12.5]; v = show("light fine-tunes among them (first width 2 bits, not a plain copy)", light)
    if v: print("   = %.1f-%.1f times smaller than a full copy" % (100 / v[-1], 100 / v[0]))
    ins = [r for r in a if r[1] == "8-16"]; v = show("Instruct-type among them (ladder 8-16)", ins)
    if v: print("   = %.2f-%.2f times smaller than a full copy" % (100 / v[-1], 100 / v[0]))
    show("copies of the base under another name (the ladder's floor)", [r for r in a if r[2] == 12.5])
    show("6 fine-tunes of Qwen2.5-7B (CPU runner, round 49)", r49())
    show("held on a Tesla T4 (colab/card_T4.txt)", card("colab/card_T4.txt"))
    show("Qwen2.5-7B fine-tunes on an L4 (colab/card2_L4.txt, card2_part2.txt)", card("colab/card2_L4.txt") + card("colab/card2_part2.txt"))
    show("SmolLM2-360M fine-tunes on an L4 with the Triton kernel, sizes with block offsets (colab/kernel_results.txt)", kernel())


if __name__ == "__main__":
    main()
