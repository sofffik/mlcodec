m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Zeroed low mantissa bits: where they are still paid for (2026-11-26, measured by fork 2, `C:\\tmp\\ckpt-pub\\fork2\\trunc_sizes.py`, 12 M OLMo float32 weights rounded to k mantissa bits, build 32609ac)
- Bits per value codec / entropy count: k=23 26.62/26.58; **k=16 23.63/19.58 (4 lost)**; k=14, 12, 10 within 0.1 (dictionary or IEEE-half narrowing); **k=8 13.68/11.58 (2 lost)**; k=7 10.62/10.58; **k=4 10.62/7.58 (3 lost)**; **k=0 10.63/3.57 (7 lost)**.
- My prediction "19+ zero bits -> narrowed to 16 bits -> full gain" was wrong below 7 kept bits. False assumption: the 16-bit coder codes all 16 bits by their statistics. It codes one byte (bits 7..14) and stores sign + low 7 bits RAW, so zero bits inside that raw byte are paid. Same for k=8 (goes through IEEE-half narrowing, 2 zero bits land in the raw part) and k=16 (32-bit mode stores the low 16 raw; 512 low-half values exceed the 255-entry dictionary).
- One fix covers all four: a raw plane (the 16-bit mode's raw byte, the 32-bit mode's two low bytes) gets a skew check on a sample and is coded as a byte section when it is not random. Not built; only matters if lossy/truncated storage is adopted (fork 2 is measuring whether training survives it) or for data that arrives quantized.
"""
if "Zeroed low mantissa bits: where they are still paid for" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
