"""Sofi's idea: a planner that places each part of a model in the cheapest tier that still delivers it in time.
A first table from constants MEASURED on her laptop (RTX 4050 6 GB + i5-12450HX, toy bf16 models 0.5-0.8 GB, warm GPU;
source: C:\\tmp\\ckpt-pub\\fork\\gpu_*.txt). Per GB of bfloat16 weights, per forward pass:
  tier A  decoded on the card                         card memory 1.00   extra time 0
  tier B  compressed on the card, decoded before use  card memory 0.68   extra 11-12 ms   (measured: decode-then-use)
  tier D  raw byte (sign + low bits, half of the size) stays on the card; the coded exponent byte (0.18) waits in RAM,
          is uploaded each pass and merged on the card  card memory 0.50   extra = 0.18 GB upload + decode  (NOT built: computed)
  tier C  everything compressed in RAM, uploaded compressed (0.68 GB) and decoded on the card   card memory 0   (computed)
  tier Cc compressed in RAM, DECODED BY THE CPU, uploaded plain      card memory 0   extra 200-360 ms  (measured)
  tier P  plain in RAM, uploaded each pass (ordinary offload)        card memory 0   extra = 1 GB upload (computed)
Upload speed 7-11 GB/s (derived, a lower bound). Forward pass with everything resident: 20-26 ms per GB at 1 x 512
tokens, 139-168 ms per GB at 8 x 512."""
import itertools
UP = (7.0, 11.0); DEC = 11.5
def tiers(up):
    return {"A": (1.00, 0.0), "B": (0.68, DEC), "D": (0.50, 1000 * 0.18 / up + DEC), "C": (0.0, 1000 * 0.68 / up + DEC), "P": (0.0, 1000 * 1.0 / up), "Cc": (0.0, 280.0)}
def best(budget, allowed, T):
    names = [n for n in allowed if T[n][0] > 0]; zero = min((T[n][1], n) for n in allowed if T[n][0] == 0)
    bestv = (1e9, None); steps = 51
    for combo in itertools.product(range(steps), repeat=len(names)):
        fr = [c / (steps - 1) for c in combo]
        if sum(fr) > 1 + 1e-9: continue
        mem = sum(f * T[n][0] for f, n in zip(fr, names))
        if mem > budget + 1e-9: continue
        rest = 1 - sum(fr); t = sum(f * T[n][1] for f, n in zip(fr, names)) + rest * zero[0]
        if t < bestv[0] - 1e-9: bestv = (t, dict(zip(names, fr), **{zero[1]: rest}))
    return bestv
for up in UP:
    T = tiers(up)
    print("\nupload %.0f GB/s. Extra milliseconds per GB of model per pass (and the mix chosen)" % up)
    print("%-22s %-26s %-30s %-44s" % ("card memory / model", "ordinary offload (A + P)", "compress on card (A + B + P)", "smart mix (A + B + D + C)"))
    for budget in (0.25, 0.40, 0.50, 0.60, 0.68, 0.80, 0.90, 1.00):
        o = best(budget, ("A", "P"), T); b = best(budget, ("A", "B", "P"), T); s = best(budget, ("A", "B", "D", "C"), T)
        mix = ", ".join("%s %.0f%%" % (k, 100 * v) for k, v in sorted(s[1].items()) if v > 0.005)
        print("%-22s %-26s %-30s %-44s" % ("%.2f" % budget, "%.0f ms" % o[0], "%.0f ms" % b[0], "%.0f ms  (%s)" % (s[0], mix)))
print("\nfor scale: the pass itself, all weights resident, costs 20-26 ms per GB at 1 x 512 tokens and 139-168 ms per GB at 8 x 512")
print("decoding on the CPU instead (tier Cc) costs 200-360 ms per GB: on these constants it never enters the best mix")
