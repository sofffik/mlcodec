"""Catalogues whose floats are on no grid: are they a coordinate TRANSFORM of the published whole numbers?

usage: python catxf_job.py            results: stdout and catxf_results.txt
For PPM, the Hipparcos Input Catalogue and Hipparcos (Telescope Data Center binary files, fetched here):
 A. alignment: the stored positions and proper motions are passed through candidate inverse transforms (WCSTools' fk425
    and fk524 with the stored proper motions; plain epoch shifts with the proper motion) and the distance of the result
    to the published grid is measured (0.001 s / 0.01 arcsec / 0.0001 s/yr / 0.001 arcsec/yr; 1e-8 degree for Hipparcos);
 B. where a transform lands on the grid, a prototype coder: the grid whole numbers, then the residual between the
    stored value and the FORWARD transform of the grid numbers plus a fitted linear correction (18 numbers for the
    positions, 36 for each proper motion, stored). Encoded, decoded and compared with the file byte for byte.
PROTOTYPE: the transform uses this machine's sin / cos / atan2, so a stream decodes on the machine that wrote it; a
release needs its own trigonometry. With CATXF_SMOKE=1: the first records of a local PPM sample only.
"""
import ctypes, io, os, struct, sys, tarfile, time, urllib.request, zlib
import numpy as np
import mlcodec.rules as rules
from mlcodec import _tables

SMOKE = os.environ.get("CATXF_SMOKE") == "1"
WORK = os.environ.get("WORK", "work")
LIB = os.environ.get("FK_LIB", "./libfk.so")
TDC = "http://tdc-www.harvard.edu/catalogs/"
PI = 3.141592653589793
OUT = []
L = ctypes.CDLL(LIB)
for f_ in (L.conv425, L.conv524):
    f_.restype = None; f_.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_long]


def say(s=""):
    print(s, flush=True); OUT.append(s)


def conv(f, a, d, p1, p2):
    a, d, p1, p2 = (np.ascontiguousarray(x, np.float64).copy() for x in (a, d, p1, p2))
    f(a.ctypes.data, d.ctypes.data, p1.ctypes.data, p2.ctypes.data, a.size)
    return a, d, p1, p2


def dist(x):
    fr = np.abs(x - np.rint(x)); return float(np.median(fr)), float(np.mean(fr < 0.02)), float(fr.max())


def layout(head):
    for e in (">", "<"):
        h = np.frombuffer(head[:28], e + "i4")
        if 0 < h[6] < 1024: break
    f = []
    if h[3] == 1: f.append(("xno", e + "f4"))
    elif h[3] == 4: f.append(("id", e + "i4"))
    f += [("ra", e + "f8"), ("dec", e + "f8"), ("sp", "S2"), ("mag", e + "i2", (abs(int(h[5])),))]
    if h[4] != 0: f += [("pra", e + "f4"), ("pdec", e + "f4")]
    dt = np.dtype(f); assert dt.itemsize == h[6], (dt.itemsize, h)
    return dt, abs(int(h[2]))


def put(a, diff=False):
    """an int64 stream through the rule coder's own machinery (shortest of as-is / differences / block minima)"""
    a = np.ascontiguousarray(a, np.int64)
    cands = [(0, _tables._put(a, 1, 1, 1))]
    if diff: cands.append((1, _tables._put(np.diff(a, prepend=0), 1, 1, 1)))
    if a.size >= 4096:
        lo = np.minimum.reduceat(a, np.arange(0, a.size, 1024)); cands.append((2, _tables._put(np.diff(lo, prepend=0), 1, 1, 1) + _tables._put(a - np.repeat(lo, 1024)[:a.size], 1, 1, 1)))
    k, blob = min(cands, key=lambda c: len(c[1])); return bytes([k]) + blob


def get(rd, n):
    k = rd.take(1)[0]
    if k == 2:
        lo = np.cumsum(rd.stream(-(-n // 1024))()); return rd.stream(n)() + np.repeat(lo, 1024)[:n]
    a = rd.stream(n)(); return np.cumsum(a) if k == 1 else a


# pm RA units tried: (name, grid units a degree a year, multiplied by cos Dec first)
PMRA = [("0.0001 s/yr", 2.4e6, False), ("0.001 s/yr", 2.4e5, False), ("0.0001 s/yr x cos Dec", 2.4e6, True),
        ("0.001 arcsec/yr", 3.6e6, False), ("0.001 arcsec/yr x cos Dec", 3.6e6, True), ("0.01 arcsec/yr x cos Dec", 3.6e5, True),
        ("0.01 mas/yr", 3.6e8, False), ("0.01 mas/yr x cos Dec", 3.6e8, True), ("0.1 mas/yr x cos Dec", 3.6e7, True)]


def pmra_units(p1, d):
    """median distance to each candidate pm RA grid; p1 is the RA rate in degrees a year, d the declination in degrees"""
    c = np.cos(d * PI / 180); return sorted((dist(p1 * (c if cs else 1.0) * u)[0], nm, u, cs) for nm, u, cs in PMRA)


def published(M, nra, ndec, npr, npd):
    """the published values (degrees, degrees a year of the RA coordinate) from the whole numbers"""
    U = M["U"]; dec = ndec / U[1]; c = np.cos(dec * PI / 180) if M["cs"] else 1.0
    return nra / U[0], dec, npr / U[2] / c, npd / U[3]


def to_ints(M, sra, sdec, spr, spd):
    a, d, p1, p2 = sra * 180. / PI, sdec * 180. / PI, spr * 180. / PI, spd * 180. / PI
    if M["kind"] == "fk":
        a, d, p1, p2 = conv(L.conv425, a, d, p1, p2)
    else:
        a = a - p1 * M["dt"]; d = d - p2 * M["dt"]
    U = M["U"]; c = np.cos(d * PI / 180) if M["cs"] else 1.0
    return [np.rint(x).astype(np.int64) for x in (a * U[0], d * U[1], p1 * c * U[2], p2 * U[3])]


def features(ra, dec, p1, p2, fa, fdd):
    jr = ra * PI / 180; jd = dec * PI / 180; jp1 = p1 * PI / 180; jp2 = p2 * PI / 180
    cr, sr, cd, sd = np.cos(jr), np.sin(jr), np.cos(jd), np.sin(jd)
    pos = np.stack([cr * cd, sr * cd, sd], 1); vel = np.stack([-jp1 * sr * cd - jp2 * cr * sd, jp1 * cr * cd - jp2 * sr * sd, jp2 * cd], 1); v6 = np.hstack([pos, vel * 1e6])
    E = np.stack([-np.sin(fa), np.cos(fa), np.zeros(fa.size)], 1); Nn = np.stack([-np.cos(fa) * np.sin(fdd), -np.sin(fa) * np.sin(fdd), np.cos(fdd)], 1)
    XE = (E[:, :, None] * v6[:, None, :]).reshape(-1, 18); XN = (Nn[:, :, None] * v6[:, None, :]).reshape(-1, 18)
    return XE, XN


def fk_predict(M, ints, coef):
    """fk form: the stored values as the forward fk524 of the published values plus the fitted correction"""
    ra, dec, p1, p2 = published(M, *ints)
    fa, fdd, f1, f2 = conv(L.conv524, ra, dec, p1, p2)
    fa = fa * PI / 180.; fdd = fdd * PI / 180.; f1 = f1 * PI / 180.; f2 = f2 * PI / 180.
    XE, XN = features(ra, dec, p1, p2, fa, fdd); c = np.cos(fdd)
    if coef is None:
        return fa, fdd, f1, f2, XE, XN, c
    X2 = np.hstack([XE, XN])
    return fa + (XE @ coef[0]) / c, fdd + XN @ coef[0], (f1 + (X2 @ coef[1]) / c).astype(np.float32), (f2 + X2 @ coef[2]).astype(np.float32)


def epoch_cands(M, ints):
    """epoch form: candidate orders of the arithmetic per column; the encoder keeps the closest of each"""
    nra, ndec, npr, npd = ints; U = M["U"]; dt = M["dt"]; r = PI / 180.
    ra, dec, p1, p2 = published(M, *ints); c = np.cos(dec * r) if M["cs"] else np.ones(dec.size)
    P1 = [(p1 * r).astype(np.float32), (npr / U[2] * r / c).astype(np.float32), (npr * (r / U[2]) / c).astype(np.float32), (npr / (U[2] * c) * r).astype(np.float32)]
    P2 = [(p2 * r).astype(np.float32), (npd * (r / U[3])).astype(np.float32), (npd / (U[3] / r)).astype(np.float32)]
    return P1, P2, (ra, p1), (dec, p2)


def epoch_pos(x, p, g, dt):
    r = PI / 180.; g = g.astype(np.float64)
    return [(x + p * dt) * r, x * r + g * dt, (x + g / r * dt) * r, x * r + p * r * dt, x * r + (p * dt) * r]


def cost(res):
    return float(np.mean(np.log2(1.0 + np.abs(res.astype(np.float64)))))


def epoch_predict(M, ints, pick=None):
    P1, P2, (ra, p1), (dec, p2) = epoch_cands(M, ints); dt = M["dt"]
    if pick is None:
        return P1, P2, ra, p1, dec, p2
    g1 = P1[pick[2]]; g2 = P2[pick[3]]
    return epoch_pos(ra, p1, g1, dt)[pick[0]], epoch_pos(dec, p2, g2, dt)[pick[1]], g1, g2


def coder(tag, data, dt, n, M):
    rec = np.frombuffer(data[28:], dt)
    sra = rec["ra"].astype("<f8"); sdec = rec["dec"].astype("<f8"); spr = rec["pra"].astype("<f4"); spd = rec["pdec"].astype("<f4")
    t0 = time.perf_counter()
    ints = to_ints(M, sra, sdec, spr.astype(np.float64), spd.astype(np.float64))
    if M["kind"] == "fk":
        fa, fdd, f1, f2, XE, XN, c = fk_predict(M, ints, None)
        c0, *_ = np.linalg.lstsq(np.vstack([XE, XN]), np.concatenate([(sra - fa) * c, sdec - fdd]), rcond=None)
        X2 = np.hstack([XE, XN]); c1, *_ = np.linalg.lstsq(X2, (spr.astype(np.float64) - f1) * c, rcond=None); c2, *_ = np.linalg.lstsq(X2, spd.astype(np.float64) - f2, rcond=None)
        coef = (c0, c1, c2); del XE, XN, X2
        pa, pd_, pp1, pp2 = fk_predict(M, ints, coef); head = b"F" + np.concatenate(coef).astype("<f8").tobytes()
    else:
        P1, P2, ra, p1, dec, p2 = epoch_predict(M, ints)
        k3 = min(range(len(P1)), key=lambda k: cost(rules._ordi(spr) - rules._ordi(P1[k]))); k4 = min(range(len(P2)), key=lambda k: cost(rules._ordi(spd) - rules._ordi(P2[k])))
        RA = epoch_pos(ra, p1, P1[k3], M["dt"]); DE = epoch_pos(dec, p2, P2[k4], M["dt"])
        k1 = min(range(len(RA)), key=lambda k: cost(rules._ordi(sra) - rules._ordi(RA[k]))); k2 = min(range(len(DE)), key=lambda k: cost(rules._ordi(sdec) - rules._ordi(DE[k])))
        pick = (k1, k2, k3, k4); pa, pd_, pp1, pp2 = epoch_predict(M, ints, pick); head = b"E" + bytes(pick)
        say("   epoch form: arithmetic orders kept RA %d of %d, Dec %d of %d, pm RA %d of %d, pm Dec %d of %d" % (k1, len(RA), k2, len(DE), k3, len(P1), k4, len(P2)))
    res = [rules._ordi(sra) - rules._ordi(pa), rules._ordi(sdec) - rules._ordi(pd_), rules._ordi(spr) - rules._ordi(pp1), rules._ordi(spd) - rules._ordi(pp2)]
    parts = {"RA whole numbers": put(ints[0], True), "Dec whole numbers": put(ints[1]), "pm RA whole numbers": put(ints[2]), "pm Dec whole numbers": put(ints[3]),
             "RA residual": put(res[0]), "Dec residual": put(res[1]), "pm RA residual": put(res[2]), "pm Dec residual": put(res[3])}
    other = [nm for nm in dt.names if nm not in ("ra", "dec", "pra", "pdec")]
    odt = np.dtype([(nm, dt[nm]) for nm in other]); orec = np.zeros(n, odt)
    for nm in other: orec[nm] = rec[nm]
    parts["the other columns (numbers, spectral type, magnitudes)"] = rules.encode_records(orec.tobytes(), odt)
    blob = struct.pack("<I", n) + head + b"".join(struct.pack("<Q", len(v)) + v for v in parts.values()) + struct.pack("<I", zlib.crc32(data) & 0xFFFFFFFF)
    te = time.perf_counter() - t0
    # ---- decode from the bytes alone (the model's units and epoch are the job's constants, like a profile)
    t0 = time.perf_counter(); p = 4
    if blob[p:p + 1] == b"F":
        cf = np.frombuffer(blob, "<f8", 90, p + 1); p += 1 + 8 * 90; coef2 = (cf[:18], cf[18:54], cf[54:])
    else:
        pick2 = tuple(blob[p + 1:p + 5]); p += 5
    st = []
    for _ in range(9):
        ln, = struct.unpack("<Q", blob[p:p + 8]); st.append(blob[p + 8:p + 8 + ln]); p += 8 + ln
    ints_ = [get(_tables._Reader(st[i], "catalogue"), n) for i in range(8)]
    qa, qd, q1, q2 = fk_predict(M, ints_[:4], coef2) if head[:1] == b"F" else epoch_predict(M, ints_[:4], pick2)
    out = np.zeros(n, dt); orec2 = np.frombuffer(rules.decode_records(st[8]), odt)
    for nm in other: out[nm] = orec2[nm]
    out["ra"] = rules._unordi(rules._ordi(qa) + ints_[4], np.float64); out["dec"] = rules._unordi(rules._ordi(qd) + ints_[5], np.float64)
    out["pra"] = rules._unordi(rules._ordi(q1) + ints_[6], np.float32); out["pdec"] = rules._unordi(rules._ordi(q2) + ints_[7], np.float32)
    back = data[:28] + out.tobytes(); td = time.perf_counter() - t0
    exact = back == data
    say("CODER | %s | %d bytes of %d = %.2f bits a record | %s | encode %.1f MB/s, decode %.1f MB/s (prototype in numpy, one thread)" % (tag, len(blob), len(data), 8 * len(blob) / n, "exact" if exact else "NOT EXACT", len(data) / 1e6 / te, len(data) / 1e6 / td))
    for k, v in parts.items(): say("   %-56s %7.2f bits a record" % (k, 8 * len(v) / n))
    for nm in other:
        sub = np.dtype([(nm, dt[nm])]); one = np.zeros(n, sub); one[nm] = rec[nm]
        say("      field %-10s %-12s alone: %7.2f bits a record" % (nm, str(dt[nm]), 8 * len(rules.encode_records(one.tobytes(), sub)) / n))
    for nm, x in zip(("RA", "Dec", "pm RA", "pm Dec"), res):
        ax = np.abs(x); say("   %-6s residual in float steps: exact %.3f, median %d, 99 %% %d, max %d" % (nm, float(np.mean(x == 0)), np.median(ax), np.quantile(ax, 0.99), ax.max()))
    return len(blob), exact


def synth_epoch(n=20000, seed=1):
    """a Hipparcos-like test file built with a known epoch form (for the local smoke run): published grid numbers,
    forward by one of the orders, plus 0-2 float steps of noise"""
    g = np.random.default_rng(seed); U = (1e8, 1e8, 3.6e8, 3.6e8); M = {"kind": "epoch", "U": U, "cs": True, "dt": 8.75}
    ints = [np.sort(g.integers(0, 36000000000, n)), g.integers(-8900000000, 8900000000, n), np.rint(g.normal(0, 3000, n)).astype(np.int64), np.rint(g.normal(0, 3000, n)).astype(np.int64)]
    a, d, p1, p2 = epoch_predict(M, ints, (1, 1, 1, 0))
    dt = np.dtype([("ra", ">f8"), ("dec", ">f8"), ("sp", "S2"), ("mag", ">i2", (1,)), ("pra", ">f4"), ("pdec", ">f4")]); rec = np.zeros(n, dt)
    rec["ra"] = rules._unordi(rules._ordi(a) + g.integers(-1, 2, n), np.float64); rec["dec"] = d; rec["pra"] = p1; rec["pdec"] = p2
    rec["sp"] = b"G2"; rec["mag"][:, 0] = g.integers(0, 1200, n)
    return np.array([0, 1, n, 0, -1, 1, 28], ">i4").tobytes() + rec.tobytes()


def main():
    os.makedirs(WORK, exist_ok=True); cpu = "?"
    try: cpu = [ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")][0]
    except Exception: pass
    say("JOB catxf%s | %s" % (" (SMOKE: plumbing only)" if SMOKE else "", cpu)); t0 = time.time()
    files = [("PPM", "PPM", None), ("synthetic epoch-form catalogue", "SYNTH", None)] if SMOKE else [("PPM", "PPM", None), ("Hipparcos Input Catalogue", "hipinput.tar.gz", "hipinput"), ("Hipparcos", "hipparcos.tar.gz", "hipparcos")]
    for tag, name, member in files:
        if name == "SYNTH":
            data = synth_epoch()
        elif SMOKE:
            data = open(os.environ["CATXF_SAMPLE"], "rb").read(); data = data[:28 + 20000 * 28]; data = np.array([0, 1, 20000, 0, -1, 1, 28], ">i4").tobytes() + data[28:]
        else:
            data = urllib.request.urlopen(TDC + name, timeout=900).read()
            if member:
                tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:gz"); hit = [m for m in tf.getmembers() if os.path.basename(m.name) == member]
                if len(hit) != 1: raise SystemExit("%s: %d members named %s" % (tag, len(hit), member))
                data = tf.extractfile(hit[0]).read()
        dt, n = layout(data); rec = np.frombuffer(data[28:28 + n * dt.itemsize], dt)
        if "pra" not in dt.names:
            say("SKIP | %s: no proper motions in the file" % tag); continue
        ra = rec["ra"].astype(np.float64) * 180. / PI; dec = rec["dec"].astype(np.float64) * 180. / PI; pr = rec["pra"].astype(np.float64) * 180. / PI; pd_ = rec["pdec"].astype(np.float64) * 180. / PI
        say("%s: %d records of %d bytes; today (rules.encode_records, no transform): %d bytes" % (tag, n, dt.itemsize, len(rules.encode_records(data, dt, 28))))
        cands = {"as stored": (ra, dec, pr, pd_), "fk425 with the stored proper motions": conv(L.conv425, ra, dec, pr, pd_), "fk524 with the stored proper motions": conv(L.conv524, ra, dec, pr, pd_)}
        kinds = {"fk425 with the stored proper motions": ("fk", 0.0)}
        for yrs in (8.75, -8.75, 41.25, -41.25, 50.0, -50.0):
            nm = "epoch shifted by %+.2f years with the stored proper motions" % yrs
            cands[nm] = (ra + pr * yrs, dec + pd_ * yrs, pr, pd_); kinds[nm] = ("epoch", -yrs)
        best = None
        for cn, (a, d, p1, p2) in cands.items():
            for gn, U in (("0.001 s, 0.01 arcsec, 0.0001 s/yr, 0.001 arcsec/yr", (240000.0, 360000.0, 2.4e6, 3.6e6)), ("1e-8 degree, 0.01 mas/yr", (1e8, 1e8, 3.6e8, 3.6e8)), ("0.0001 s, 0.001 arcsec, 0.00001 s/yr, 0.0001 arcsec/yr", (2.4e6, 3.6e6, 2.4e7, 3.6e7))):
                r1, r2, r3, r4 = dist(a * U[0]), dist(d * U[1]), dist(p1 * U[2]), dist(p2 * U[3])
                score = r1[0] + r2[0]
                if score < 0.4:
                    say("ALIGN | %-26s | %-58s | grid %-52s | median distance RA %.4f Dec %.4f pm %.4f %.4f | within 0.02: %.3f %.3f %.3f %.3f | max %.2f %.2f" % (tag, cn, gn, r1[0], r2[0], r3[0], r4[0], r1[1], r2[1], r3[1], r4[1], r1[2], r2[2]))
                if best is None or score < best[0]: best = (score, cn, gn, U)
        say("BEST  | %-26s | %s on the grid %s: median distance RA + Dec %.4f (0.5 = no grid at all)" % (tag, best[1], best[2], best[0]))
        a, d, p1, p2 = cands[best[1]]; units = pmra_units(p1, d)
        say("PMRA  | %-26s | %s" % (tag, "; ".join("%s %.4f" % (nm, md) for md, nm, u, cs in units)))
        if best[1] in kinds and best[0] < 0.15:
            md, unm, u, cs = units[0]; U = best[3]
            M = {"kind": kinds[best[1]][0], "dt": kinds[best[1]][1], "U": (U[0], U[1], u, U[3]), "cs": cs}
            say("MODEL | %s: %s form%s, pm RA unit %s (median distance %.4f)" % (tag, M["kind"], " %+.2f years" % M["dt"] if M["kind"] == "epoch" else "", unm, md))
            size, ok = coder(tag, data[:28 + n * dt.itemsize], dt, n, M)
        else:
            say("NOCODER | %s: no transform lands on a grid" % tag)
    say("JOB DONE catxf in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    try:
        main()
    finally:
        open("catxf_results.txt", "w").write("\n".join(OUT) + "\n")
