d = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/"
t = open(d + "MEMORY.md", encoding="utf-8").read()
line = "- [Post-mortem every failed expectation](post-mortem-every-failed-expectation.md) — STANDING RULE: a wrong prediction or explanation gets its cause measured before moving on; check the check too"
if "post-mortem-every-failed-expectation.md" not in t:
    lines = t.rstrip("\n").split("\n"); lines.insert(3, line); open(d + "MEMORY.md", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
m = d + "mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Why fine-tuned weights alone lose to ZipNN: VERIFIED cause (2026-11-26, `C:\\tmp\\ckpt-pub\\why_weights.py`, real Pythia-70m embedding + real AdamW, 1100 steps)
- Retracted: "37% of weights are still 16-bit numbers" (measured 0.00%). It was an inference, never measured. False assumption: untouched weights stay as they were. AdamW weight decay multiplies EVERY weight by float32(1 - lr*wd) every step.
- Verified by forward replay: original 16-bit values multiplied 1100 times by float32(1 - 1e-7) = 1 - 2^-23 reproduce the untouched weights bit for bit, 100.0000% of 11.2 M values. Each step takes 1 unit off the mantissa (2 if the top mantissa bit is set): low 13 bits = 8192 - 1100 / 1101 / 2200. Low 16 bits of untouched weights take 18 distinct values (middle byte 3.98 bits, low byte 0.99 - same numbers as the server measured on the whole model); touched weights 8.00 / 8.00, all 65536 values.
- Sizes on untouched rows: now 81.98%; low bytes by their own statistics 47.5%; storing the 16-bit original and replaying 41.1%. Touched rows: nothing to gain.
- Replay as a codec feature is fragile (needs the factor of every step; a learning-rate schedule changes it). Robust route = generalise the mixed-width wrapper: "low half comes from a small dictionary" (kind 1 today is the dictionary {0}). Estimate ~44.5% on untouched rows, whole Pythia model ~70.4% vs ZipNN 72.84%. Also covers other low-cardinality data (dequantized int8 weights). Not built yet as of this note.
- 0.2.10 documented (CHANGELOG, SPEC `pred` kinds), round 28 reports copied; rule saved as [[post-mortem-every-failed-expectation]].
"""
if "VERIFIED cause (2026-11-26" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
