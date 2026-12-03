"""Ternary-Bonsai: do PTQ1_0 (type 143, 28 bytes / 128 weights) and Q2_0 (type 42, 18 bytes / 64 weights) hold the same
ternary symbols? Candidate layouts decoded, compared on a few tensors; best symbol mapping by contingency.
Header parsed here (the package's parser rejects the fork's type ids). Range requests; runner only."""
import struct, itertools, numpy as np, requests
from huggingface_hub import hf_hub_url, HfApi
R = "prism-ml/Ternary-Bonsai-2-9B-gguf"; S = requests.Session()


def rng(fn, a, b):
    r = S.get(hf_hub_url(R, fn), headers={"Range": "bytes=%d-%d" % (a, b - 1)}, timeout=300); r.raise_for_status(); return r.content


def header(fn):
    b = rng(fn, 0, 64 << 20); o = 8; nt, nkv = struct.unpack_from("<QQ", b, o); o += 16; align = 32
    def st(o): n = struct.unpack_from("<Q", b, o)[0]; return o + 8 + n, b[o + 8:o + 8 + n].decode("utf-8", "replace")
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(nkv):
        o, k = st(o); vt = struct.unpack_from("<I", b, o)[0]; o += 4
        if vt == 8: o, v = st(o)
        elif vt == 9:
            et, cnt = struct.unpack_from("<IQ", b, o); o += 12
            if et == 8:
                for _i in range(cnt): o, _x = st(o)
            else: o += SZ[et] * cnt
        else:
            v = struct.unpack_from("<" + {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[vt], b, o)[0]; o += SZ[vt]
            if k == "general.alignment": align = v
    T = {}
    for _ in range(nt):
        o, name = st(o); nd = struct.unpack_from("<I", b, o)[0]; o += 4; dims = struct.unpack_from("<%dQ" % nd, b, o); o += 8 * nd
        ty, off = struct.unpack_from("<IQ", b, o); o += 12; T[name] = (ty, dims, off)
    return T, (o + align - 1) // align * align


def trits_143(blk, order):
    """blk (n, 28): 2 bytes fp16 scale first or last, 24 bytes x 5 digits + 2 bytes x 4 digits, ggml's scaled base 3"""
    out = np.zeros((len(blk), 128), np.int16)
    for so in (0,):
        pass
    q = blk[:, 2:] if order[0] == "d-first" else blk[:, :26]
    qs, qh = q[:, :24].astype(np.uint16), q[:, 24:26].astype(np.uint16)
    p3 = [1, 3, 9, 27, 81]
    for n in range(5):
        v = (((qs * p3[n]) & 0xFF) * 3) >> 8
        for m in range(24): out[:, (n * 24 + m) if order[1] == "digit-major" else (m * 5 + n)] = v[:, m]
    for n in range(4):
        v = (((qh * p3[n]) & 0xFF) * 3) >> 8
        for m in range(2): out[:, 120 + ((n * 2 + m) if order[1] == "digit-major" else (m * 4 + n))] = v[:, m]
    return out


def sym_42(blk, order):
    """blk (n, 18): 2 bytes scale + 16 bytes of 2-bit symbols for 64 weights"""
    q = (blk[:, 2:] if order == "d-first" or order.startswith("d-first") else blk[:, :16]).astype(np.uint8); out = np.zeros((len(blk), 64), np.int16)
    for j in range(64):
        if order.endswith("plane"): out[:, j] = (q[:, j % 16] >> (2 * (j // 16))) & 3
        else: out[:, j] = (q[:, j // 4] >> (2 * (j % 4))) & 3
    return out


def agree(a, b):
    """share equal under the best symbol mapping a -> b"""
    tab = np.zeros((4, 4), np.int64); np.add.at(tab, (a.ravel().clip(0, 3), b.ravel().clip(0, 3)), 1)
    return max(sum(tab[i, p[i]] for i in range(4)) for p in itertools.permutations(range(4))) / a.size


files = [s.rfilename for s in HfApi().model_info(R).siblings]
f143 = next(f for f in files if "PTQ1_0" in f); f42 = next(f for f in files if f.endswith("-Q2_0.gguf")); fp2 = next(f for f in files if f.endswith("PQ2_0.gguf"))
H1, D1 = header(f143); H2, D2 = header(f42); H3, D3 = header(fp2)
print("TN types:", f143, sorted({v[0] for v in H1.values()}), "|", f42, sorted({v[0] for v in H2.values()}), "|", fp2, sorted({v[0] for v in H3.values()}), flush=True)
names = [n for n in H1 if H1[n][0] == 143 and n in H2 and H2[n][0] == 42][:6] if __name__ == "__main__" else []
for name in names:
    nb = 1024; a = H1[name][2] + D1; b = H2[name][2] + D2
    b1 = np.frombuffer(rng(f143, a + 4096 * 28, a + 4096 * 28 + nb * 28), np.uint8).reshape(nb, 28)
    b2 = np.frombuffer(rng(f42, b + 8192 * 18, b + 8192 * 18 + 2 * nb * 18), np.uint8).reshape(2 * nb, 18)
    res = []
    for o1 in itertools.product(("d-first", "d-last"), ("digit-major", "byte-major")):
        t = trits_143(b1, o1).reshape(-1)
        for o2 in ("d-first-seq", "d-first-plane", "d-last-seq", "d-last-plane"):
            s = sym_42(b2, o2).reshape(-1); res.append((agree(t, s), o1, o2))
    res.sort(key=lambda r: -r[0])
    print("TN %-28s dims %s | best %.4f %s %s | next %.4f | chance about 0.33-0.5" % (name, H1[name][1], res[0][0], res[0][1], res[0][2], res[1][0]), flush=True)
