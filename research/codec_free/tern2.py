"""Ternary-Bonsai with the fork's true layouts: do Q2_0, PQ2_0 and PTQ1_0 hold the same codes and scales?"""
import numpy as np
import tern as T
f143 = next(f for f in T.files if "PTQ1_0" in f); f42 = next(f for f in T.files if f.endswith("-Q2_0.gguf")); f142 = next(f for f in T.files if f.endswith("PQ2_0.gguf"))
H1, D1 = T.H1, T.D1; H2, D2 = T.H2, T.D2; H3, D3 = T.H3, T.D3


def codes2(b, qk):                       # (n, 2 + qk/4) -> d (n,), codes (n, qk)
    d = b[:, :2].copy().view(np.float16)[:, 0]; q = b[:, 2:]; j = np.arange(qk)
    return d, ((q[:, j // 4] >> ((j % 4) * 2)) & 3).astype(np.int16)


def codes143(b):                         # (n, 28) -> d, trits (n, 128) in 0..2
    d = b[:, 26:28].copy().view(np.float16)[:, 0]; out = np.zeros((len(b), 128), np.int16); p3 = [1, 3, 9, 27, 81]
    for n in range(5):
        v = ((((b[:, :24].astype(np.uint16) * p3[n]) & 0xFF) * 3) >> 8)
        for m in range(16): out[:, n * 16 + m] = v[:, m]
        for m in range(8): out[:, 80 + n * 8 + m] = v[:, 16 + m]
    for n in range(4):
        v = ((((b[:, 24:26].astype(np.uint16) * p3[n]) & 0xFF) * 3) >> 8)
        for h in range(2): out[:, 120 + n * 2 + h] = v[:, h]
    return d, out


names = [n for n in H1 if H1[n][0] == 143 and n in H2 and n in H3]
print("T2 tensors in all three files: %d (PTQ1_0 has %d of type 143; Q2_0 types %s; PQ2_0 types %s)" % (len(names), sum(v[0] == 143 for v in H1.values()), sorted({H2[n][0] for n in names}), sorted({H3[n][0] for n in names})), flush=True)
tot = [0, 0, 0, 0, 0]
for name in names[:: max(1, len(names) // 12)][:12]:
    if H2[name][0] != 42 or H3[name][0] != 142: print("T2 %s types %d / %d: skipped" % (name, H2[name][0], H3[name][0])); continue
    g = 2048; a1 = H1[name][2] + D1; a2 = H2[name][2] + D2; a3 = H3[name][2] + D3
    b1 = np.frombuffer(T.rng(f143, a1 + g * 28, a1 + 2 * g * 28), np.uint8).reshape(g, 28)
    b3 = np.frombuffer(T.rng(f142, a3 + g * 34, a3 + 2 * g * 34), np.uint8).reshape(g, 34)
    b2 = np.frombuffer(T.rng(f42, a2 + 2 * g * 18, a2 + 4 * g * 18), np.uint8).reshape(2 * g, 18)
    d1, c1 = codes143(b1); d3, c3 = codes2(b3, 128); d2, c2 = codes2(b2, 64)
    d2m = np.maximum(np.abs(d2[0::2].astype(np.float32)), np.abs(d2[1::2].astype(np.float32)))
    eq13 = float((c1 == c3).mean()); deq13 = float((d1.view(np.uint16) == d3.view(np.uint16)).mean()); eq23 = float((c2.reshape(g, 128) == c3).mean())
    c3h = int((c3 == 3).sum()); dmax = float((d2m.astype(np.float16).view(np.uint16) == d3.view(np.uint16)).mean())
    tot[0] += eq13 * c1.size; tot[1] += c1.size; tot[2] += eq23 * c1.size; tot[3] += deq13 * g; tot[4] += g
    print("T2 %-28s PTQ1_0 vs PQ2_0: codes equal %.5f, d equal %.4f | Q2_0 vs PQ2_0: codes equal %.5f, PQ2_0 d = max of the two Q2_0 d %.4f | code 3 in PQ2_0: %d"
          % (name, eq13, deq13, eq23, dmax, c3h), flush=True)
print("T2 overall: PTQ1_0 = PQ2_0 codes %.5f, d %.4f; Q2_0 = PQ2_0 codes %.5f" % (tot[0] / tot[1], tot[3] / tot[4], tot[2] / tot[1]))
