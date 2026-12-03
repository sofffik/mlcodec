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


UNITS = {"hms": (240000.0, 360000.0, 2.4e6, 3.6e6)}     # grid units a degree: 0.001 s, 0.01 arcsec; a degree a year: 0.0001 s/yr, 0.001 arcsec/yr


def features(nra, ndec, npr, npd, fa, fdd, U):
    jr = nra / U[0] * PI / 180; jd = ndec / U[1] * PI / 180; jp1 = npr / U[2] * PI / 180; jp2 = npd / U[3] * PI / 180
    cr, sr, cd, sd = np.cos(jr), np.sin(jr), np.cos(jd), np.sin(jd)
    pos = np.stack([cr * cd, sr * cd, sd], 1); vel = np.stack([-jp1 * sr * cd - jp2 * cr * sd, jp1 * cr * cd - jp2 * sr * sd, jp2 * cd], 1); v6 = np.hstack([pos, vel * 1e6])
    E = np.stack([-np.sin(fa), np.cos(fa), np.zeros(fa.size)], 1); Nn = np.stack([-np.cos(fa) * np.sin(fdd), -np.sin(fa) * np.sin(fdd), np.cos(fdd)], 1)
    XE = (E[:, :, None] * v6[:, None, :]).reshape(-1, 18); XN = (Nn[:, :, None] * v6[:, None, :]).reshape(-1, 18)
    return XE, XN


def predict(nra, ndec, npr, npd, U, coef):
    """the stored values as the forward transform of the grid numbers plus the fitted correction (doubles)"""
    fa, fdd, f1, f2 = conv(L.conv524, nra / U[0], ndec / U[1], npr / U[2], npd / U[3])
    fa = fa * PI / 180.; fdd = fdd * PI / 180.; f1 = f1 * PI / 180.; f2 = f2 * PI / 180.
    XE, XN = features(nra, ndec, npr, npd, fa, fdd, U); c = np.cos(fdd)
    if coef is None:
        return fa, fdd, f1, f2, XE, XN, c
    X2 = np.hstack([XE, XN])
    return fa + (XE @ coef[0]) / c, fdd + XN @ coef[0], (f1 + (X2 @ coef[1]) / c).astype(np.float32), (f2 + X2 @ coef[2]).astype(np.float32)


def coder(tag, data, dt, n, U):
    rec = np.frombuffer(data[28:], dt); e = dt["ra"].str[0]
    sra = rec["ra"].astype("<f8"); sdec = rec["dec"].astype("<f8"); spr = rec["pra"].astype("<f4"); spd = rec["pdec"].astype("<f4")
    t0 = time.perf_counter()
    a, d, p1, p2 = conv(L.conv425, sra * 180. / PI, sdec * 180. / PI, spr.astype(np.float64) * 180. / PI, spd.astype(np.float64) * 180. / PI)
    nra = np.rint(a * U[0]).astype(np.int64); ndec = np.rint(d * U[1]).astype(np.int64); npr = np.rint(p1 * U[2]).astype(np.int64); npd = np.rint(p2 * U[3]).astype(np.int64)
    fa, fdd, f1, f2, XE, XN, c = predict(nra, ndec, npr, npd, U, None)
    c0, *_ = np.linalg.lstsq(np.vstack([XE, XN]), np.concatenate([(sra - fa) * c, sdec - fdd]), rcond=None)
    X2 = np.hstack([XE, XN]); c1, *_ = np.linalg.lstsq(X2, (spr.astype(np.float64) - f1) * c, rcond=None); c2, *_ = np.linalg.lstsq(X2, spd.astype(np.float64) - f2, rcond=None)
    coef = (c0, c1, c2); del XE, XN, X2
    pa, pd_, pp1, pp2 = predict(nra, ndec, npr, npd, U, coef)
    res = [rules._ordi(sra) - rules._ordi(pa), rules._ordi(sdec) - rules._ordi(pd_), rules._ordi(spr) - rules._ordi(pp1), rules._ordi(spd) - rules._ordi(pp2)]
    parts = {"RA whole numbers": put(nra, True), "Dec whole numbers": put(ndec), "pm RA whole numbers": put(npr), "pm Dec whole numbers": put(npd),
             "RA residual": put(res[0]), "Dec residual": put(res[1]), "pm RA residual": put(res[2]), "pm Dec residual": put(res[3])}
    other = [nm for nm in dt.names if nm not in ("ra", "dec", "pra", "pdec")]
    odt = np.dtype([(nm, dt[nm]) for nm in other]); orec = np.zeros(n, odt)
    for nm in other: orec[nm] = rec[nm]
    parts["the other columns (numbers, spectral type, magnitudes)"] = rules.encode_records(orec.tobytes(), odt)
    cb = np.concatenate(coef).astype("<f8").tobytes()
    blob = struct.pack("<I", n) + cb + b"".join(struct.pack("<Q", len(v)) + v for v in parts.values()) + struct.pack("<I", zlib.crc32(data) & 0xFFFFFFFF)
    te = time.perf_counter() - t0
    # ---- decode from the bytes alone
    t0 = time.perf_counter(); p = 4; cf = np.frombuffer(blob, "<f8", 18 + 36 + 36, p); p += 8 * 90; coef2 = (cf[:18], cf[18:54], cf[54:]); st = []
    for _ in range(9):
        ln, = struct.unpack("<Q", blob[p:p + 8]); st.append(blob[p + 8:p + 8 + ln]); p += 8 + ln
    ints_ = [get(_tables._Reader(st[i], "catalogue"), n) for i in range(8)]
    qa, qd, q1, q2 = predict(ints_[0], ints_[1], ints_[2], ints_[3], U, coef2)
    out = np.zeros(n, dt); orec2 = np.frombuffer(rules.decode_records(st[8]), odt)
    for nm in other: out[nm] = orec2[nm]
    out["ra"] = rules._unordi(rules._ordi(qa) + ints_[4], np.float64); out["dec"] = rules._unordi(rules._ordi(qd) + ints_[5], np.float64)
    out["pra"] = rules._unordi(rules._ordi(q1) + ints_[6], np.float32); out["pdec"] = rules._unordi(rules._ordi(q2) + ints_[7], np.float32)
    back = data[:28] + out.tobytes(); td = time.perf_counter() - t0
    exact = back == data
    say("CODER | %s | %d bytes of %d = %.2f bits a record | %s | encode %.1f MB/s, decode %.1f MB/s (prototype in numpy, one thread)" % (tag, len(blob), len(data), 8 * len(blob) / n, "exact" if exact else "NOT EXACT", len(data) / 1e6 / te, len(data) / 1e6 / td))
    for k, v in parts.items(): say("   %-56s %7.2f bits a record" % (k, 8 * len(v) / n))
    for nm, x in zip(("RA", "Dec", "pm RA", "pm Dec"), res):
        ax = np.abs(x); say("   %-6s residual in float steps: exact %.3f, median %d, 99 %% %d, max %d" % (nm, float(np.mean(x == 0)), np.median(ax), np.quantile(ax, 0.99), ax.max()))
    return len(blob), exact


def main():
    os.makedirs(WORK, exist_ok=True); cpu = "?"
    try: cpu = [ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")][0]
    except Exception: pass
    say("JOB catxf%s | %s" % (" (SMOKE: plumbing only)" if SMOKE else "", cpu)); t0 = time.time()
    files = [("PPM", "PPM", None)] if SMOKE else [("PPM", "PPM", None), ("Hipparcos Input Catalogue", "hipinput.tar.gz", "hipinput"), ("Hipparcos", "hipparcos.tar.gz", "hipparcos")]
    for tag, name, member in files:
        if SMOKE:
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
        for yrs in (8.75, -8.75, 41.25, -41.25, 50.0, -50.0):
            cands["epoch shifted by %+.2f years with the stored proper motions" % yrs] = (ra + pr * yrs, dec + pd_ * yrs, pr, pd_)
        best = None
        for cn, (a, d, p1, p2) in cands.items():
            for gn, U in (("0.001 s, 0.01 arcsec, 0.0001 s/yr, 0.001 arcsec/yr", (240000.0, 360000.0, 2.4e6, 3.6e6)), ("1e-8 degree, 0.01 mas/yr", (1e8, 1e8, 3.6e8, 3.6e8)), ("0.0001 s, 0.001 arcsec, 0.00001 s/yr, 0.0001 arcsec/yr", (2.4e6, 3.6e6, 2.4e7, 3.6e7))):
                r1, r2, r3, r4 = dist(a * U[0]), dist(d * U[1]), dist(p1 * U[2]), dist(p2 * U[3])
                score = r1[0] + r2[0]
                if score < 0.4:
                    say("ALIGN | %-26s | %-58s | grid %-52s | median distance RA %.4f Dec %.4f pm %.4f %.4f | within 0.02: %.3f %.3f %.3f %.3f | max %.2f %.2f" % (tag, cn, gn, r1[0], r2[0], r3[0], r4[0], r1[1], r2[1], r3[1], r4[1], r1[2], r2[2]))
                if best is None or score < best[0]: best = (score, cn, gn, U)
        say("BEST  | %-26s | %s on the grid %s: median distance RA + Dec %.4f (0.5 = no grid at all)" % (tag, best[1], best[2], best[0]))
        if best[1].startswith("fk425") and best[0] < 0.15:
            size, ok = coder(tag, data[:28 + n * dt.itemsize], dt, n, best[3])
        else:
            say("NOCODER | %s: the prototype coder is built for the fk425 / fk524 pair only" % tag)
    say("JOB DONE catxf in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    try:
        main()
    finally:
        open("catxf_results.txt", "w").write("\n".join(OUT) + "\n")
