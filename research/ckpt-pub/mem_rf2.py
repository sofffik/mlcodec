m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## POST-MORTEM of the wrong prediction + sign-flip finding (2026-11-26, fork run 5, results\\f5_result-ubuntu-latest.txt; why.py, est2.py in fork\\payload_rf)
- Why the two extra bits gave 2.3 points on BLOOM 20k->30k and 0.5 on 90k->91k: per bit length L of the difference, 0.31 of the 0.374 saved bits per value come from L=16, which is 15.6% of values = exactly the values whose SIGN flipped (15.55%). A flipped sign makes the ordered-number difference about 2x the magnitude, i.e. 16 bits long, and its top bits are then almost determined (2 bits cost 0.006). At 90k->91k only 0.81% flip. So the trick is partly a patch over a weakness of ordered-number deltas (ours and ULPack's alike).
- Direct fix, variant D (estimate only): symbol = (flip, L, q1, q2) with z = zigzag(magnitude(t) - magnitude(r)); 128 symbols for 16-bit, 256 for 32-bit; one symbol per value. Local real pair: 0.4222 -> C 0.4147 -> D 0.4058 (2.62% of values flip; their difference is 16.0 bits today, 8.8 as magnitudes). Server estimate on the ULPack rows: fork run 6 (results\\f6_result-ubuntu-latest.txt) - read it before quoting numbers.
- Not searched: whether coding a sign flip apart from a magnitude delta is published (sign-magnitude deltas are old in general compression).
"""
if "sign-flip finding" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
