p = "C:/tmp/ckpt-pub/payload/ft_density.py"; s = open(p, encoding="utf-8").read()
old = "st[5] += int((ad <= 1).sum())\n"
new = """st[5] += int((ad <= 1).sum())
            # the same ladder with the first width chosen per block of 4096 values: 0 bits (block unchanged), 1 (changed or not), 2, 4, 8 or 16;
            # 17 bytes of header per block (a width byte and where its four streams start, so that blocks unpack independently)
            BL = 4096; nb = (ad.size + BL - 1) // BL; edges = np.arange(0, ad.size, BL); m = np.diff(np.append(edges, ad.size)).astype(np.float64)
            c0 = np.add.reduceat((ad > 0).astype(np.int32), edges).astype(np.float64); g1 = np.add.reduceat((ad > 1).astype(np.int32), edges).astype(np.float64)
            g7 = np.add.reduceat((ad > 7).astype(np.int32), edges).astype(np.float64); g127 = np.add.reduceat((ad > 127).astype(np.int32), edges).astype(np.float64)
            tail = g7 + 2 * g127
            opts = np.stack((np.where(c0 == 0, 0.0, 1e18), m / 8 + c0 / 4 + g1 / 2 + tail, m / 4 + g1 / 2 + tail, m / 2 + tail, m + 2 * g127, 2 * m))
            pick = opts.argmin(0); PB[0] += float(opts.min(0).sum()) + 17.0 * nb; PB[1] += np.bincount(pick, weights=m, minlength=6)
"""
assert s.count(old) == 1; s = s.replace(old, new)
old = "        LAD.append(fixed / srv_raw)\n"
new = """        LAD.append(fixed / srv_raw); pbc = PB[0] + st[4] * 2; LADB.append(pbc / srv_raw)
        print("      the same with the first width chosen per block of 4096 values (0 / 1 / 2 / 4 / 8 / 16 bits, 17 bytes of header per block): %.1f%% of a full copy; share of values in blocks starting at 0 bits %.1f%%, 1 bit %.1f%%, 2 bits %.1f%%, 4 bits %.1f%%, 8 bits %.1f%%, 16 bits %.1f%%" % (
            (100.0 * pbc / srv_raw,) + tuple(100.0 * x / n for x in PB[1])))
"""
assert s.count(old) == 1; s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
