"""Whole-number rules on the free runner: sizes and speed against pcodec, zstd -19, xz -9e (and Parquet for tables).

usage: python rules_job.py <job>      results: stdout and rules_results_<job>.txt
  tests      the package's rule tests on this machine, on real samples it downloads, and stream hashes for a
             cross-machine comparison of the written bytes
  sao        Silesia `sao`
  era5lab    the study's own ERA5 sample (4 surface variables x 3 hours, one 37-level variable)
  westermo   the 18 held-out servers of the Westermo set
  era5new    ERA5 surface variables of other years          (hours and variables: ERA5_HOURS, ERA5_VARS below)
  era5lev    ERA5 pressure-level variables of other years
  tables     more public float tables of the `sao` kind: six other catalogues in the same binary format from the
             Telescope Data Center, and two NCEP/NCAR reanalysis files (float32 unpacked from packed integers)
  rates2     monitoring exports from other tool chains: TimeTrack (Zenodo 15442251), Exathlon (one trace)
  calib      calibrated survey images back to whole counts: 11 SDSS frames (7 runs, 4 bands), 5 GALEX tile bands
             (intensity = counts / exposure), one HST frame without its calibration as the control
Data is downloaded here (never stored in the repository). With RULES_SMOKE=1 the job runs on local files named by
MLCODEC_SAO / MLCODEC_ERA5 / MLCODEC_WESTERMO and on a small part of them: that checks the plumbing, not the numbers.
"""
import bz2, os, subprocess, sys, time
import numpy as np
from bench_common import OUT, say, machine, best, pmap, row, run, zstd19, xz9e, pcodec, pco_one, parquet_zstd, fetch, sha

SMOKE = os.environ.get("RULES_SMOKE") == "1"
WORK = os.environ.get("WORK", "work")
import mlcodec.rules as rules, mlcodec.ints as ints
from mlcodec import _fdlr

SAO_DT = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
ERA5 = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/"
# hours since 1900-01-01 00:00: one hour in each of 12 years, 1950 .. 2022, different months and times of day
ERA5_HOURS = [438300 + 5000, 525960 + 1200, 613620 + 3100, 701280 + 7000, 745110 + 100, 788940 + 6500, 832770 + 2222, 876600 + 4321, 920430 + 800, 964260 + 5555, 1034388 + 3000, 1078000]
ERA5_VARS = ["2m_temperature", "2m_dewpoint_temperature", "skin_temperature", "soil_temperature_level_1", "sea_surface_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
             "100m_u_component_of_wind", "mean_sea_level_pressure", "surface_pressure", "total_precipitation", "total_cloud_cover", "total_column_water_vapour", "snow_depth",
             "volumetric_soil_water_layer_1", "surface_net_solar_radiation", "toa_incident_solar_radiation", "boundary_layer_height", "convective_available_potential_energy",
             "significant_height_of_combined_wind_waves_and_swell", "sea_ice_cover", "geopotential_at_surface", "land_sea_mask"]
ERA5_LEV_VARS = ["temperature", "geopotential", "specific_humidity", "u_component_of_wind", "vertical_velocity", "ozone_mass_mixing_ratio"]
ERA5_LEV_HOURS = [438300 + 5000, 1078000]


def bitsame(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# ---------------------------------------------------------------- data
def sao_bytes():
    if SMOKE:
        return open(os.environ["MLCODEC_SAO"], "rb").read()
    b = bz2.decompress(open(fetch("https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2", WORK + "/sao.bz2"), "rb").read())
    if len(b) != 7251944:
        raise SystemExit("sao: %d bytes, expected 7251944" % len(b))
    return b


def era5(var, hour, levels=False):
    """-> (float32 array (721, 1440) or (37, 721, 1440), bytes as stored in the archive)"""
    import numcodecs
    if SMOKE:
        p = os.path.join(os.environ["MLCODEC_ERA5"], "%s.%s%d" % (var, "L" if levels else "", hour))
        if not os.path.exists(p):
            return None, 0
    else:
        p = fetch(ERA5 + "%s/%d.0.0%s" % (var, hour, ".0" if levels else ""), WORK + "/era5/%s.%d" % (var, hour))
    raw = open(p, "rb").read()
    a = np.frombuffer(numcodecs.Blosc().decode(raw), "<f4").reshape((37, 721, 1440) if levels else (721, 1440))
    if not SMOKE:
        os.remove(p)
    return a, len(raw)


def westermo(i):
    import pandas as pd
    p = os.path.join(os.path.dirname(os.environ["MLCODEC_WESTERMO"]), "system-%d.csv" % i) if SMOKE else \
        fetch("https://raw.githubusercontent.com/westermo/test-system-performance-dataset/main/data/system-%d.csv" % i, WORK + "/westermo/system-%d.csv" % i)
    df = pd.read_csv(p, float_precision="round_trip", nrows=6000 if SMOKE else None).drop(columns=["timestamp"])   # round_trip: the nearest double to the text
    return list(df.columns), np.ascontiguousarray(df.to_numpy(np.float64))


# ---------------------------------------------------------------- jobs
def job_tests():
    here = os.path.dirname(os.path.abspath(__file__)); tests = os.environ.get("RULES_TESTS", os.path.join(here, "pkg", "tests"))
    env = dict(os.environ)
    if not SMOKE:
        open(WORK + "/sao", "wb").write(sao_bytes()); env["MLCODEC_SAO"] = WORK + "/sao"
        os.makedirs(WORK + "/era5s", exist_ok=True)
        for v in ("10m_u_component_of_wind", "2m_temperature", "mean_sea_level_pressure", "total_precipitation"):
            fetch(ERA5 + "%s/1000000.0.0" % v, WORK + "/era5s/%s.1000000" % v)
        env["MLCODEC_ERA5"] = WORK + "/era5s"
        env["MLCODEC_WESTERMO"] = fetch("https://raw.githubusercontent.com/westermo/test-system-performance-dataset/main/data/system-1.csv", WORK + "/westermo/system-1.csv")
    for t in ("test_rules.py", "test_rules_c.py", "test_rules_damage.py", "test_ints.py"):
        r = subprocess.run([sys.executable, os.path.join(tests, t)], capture_output=True, text=True, env=env); lines = (r.stdout + r.stderr).strip().splitlines()
        for ln in lines:
            if "FAIL" in ln or "SKIP" in ln or "REAL" in ln or "Traceback" in ln or "Error" in ln:
                say("   " + ln[:230])
        say("TEST | %s | exit %d | %d PASS lines | %s" % (t, r.returncode, sum("[PASS]" in ln for ln in lines), lines[-1][:120] if lines else ""))
    # the bytes written here against the bytes written on another machine (Windows, zig): fixed inputs, hashes of the streams
    rng = np.random.default_rng(77); yy, xx = np.mgrid[0:200, 0:300]
    lev = np.rint(30000 + 20000 * np.sin(xx / 57.0) * np.cos(yy / 41.0) + 300 * rng.standard_normal((200, 300))).astype(np.int64)
    ms = np.sort(rng.integers(0, 86_400_000, 50000)); ang = ((ms // 3600000) + ((ms // 60000) % 60) / 60.0 + (ms % 60000) / 1000.0 / 3600.0) * 15.0 * np.pi / 180.0
    T = np.full(8000, 20000, np.int64); T[rng.random(8000) < 0.01] = 20013
    tab = np.ascontiguousarray(np.array([np.round(rng.random(8000) * 4, 2), rng.integers(0, 4_000_000, 8000) * 4096.0, np.cumsum(rng.integers(-9, 10, 8000)).clip(0) * 1000.0 / T, rng.standard_normal(8000)]).T)
    for name, blob in (("offset rule, float32 field", rules.encode((212.3 + lev * 0.00157).astype(np.float32), forms=("rule",))), ("ranks, float32 field", rules.encode((212.3 + (lev // 8) * 0.0127).astype(np.float32), forms=("ranks",))),
                       ("plain rule, float64 angles", rules.encode(ang)), ("plain rule, signed float64", rules.encode(rng.integers(-32_400_000, 32_400_000, 50000) * (np.pi / 648000e2))),
                       ("decimal grid", rules.encode(np.round(rng.normal(20, 3, 50000), 2))), ("no rule", rules.encode(rng.standard_normal(20000).astype(np.float32))),
                       ("table", rules.encode_table(tab)), ("effort 0", rules.encode((212.3 + lev * 0.00157).astype(np.float32), effort=0))):
        say("HASH | %-28s | %8d bytes | %s" % (name, len(blob), sha(blob)))


def job_sao():
    data = sao_bytes(); rec = np.frombuffer(data[28:], SAO_DT); N = len(rec); raw = len(data)
    say("Silesia sao: %d bytes, %d records of 28 bytes; bits are per record" % (raw, N))
    notes = []; rules.encode_records(data, SAO_DT, 28, explain=notes)
    for s in notes: say("   " + s[:150])
    for eff in (1, 0, 2):
        for t in (1, 4):
            run("sao", "ours: rules, effort %d" % eff, t, raw, N, lambda: rules.encode_records(data, SAO_DT, 28, threads=t, effort=eff), lambda b: rules.decode_records(b, threads=t), lambda o: o == data)
    cols = [np.ascontiguousarray(rec[f]) for f in ("ra", "dec", "mag", "pra", "pdec")] + [np.ascontiguousarray(rec["sp"]).view("<u2")]
    pcodec("sao", cols, raw, N, "pcodec per column (auto, level 8)")
    pcodec("sao", cols, raw, N, "pcodec per column (auto, level 12)", level=12)
    from pcodec import ModeSpec
    modes = []; sizes = []
    for c in cols:                                   # per column: the shortest of auto, dictionary, and float-mult given OUR step
        cand = [(len(pco_one(c, 12)), None), (len(pco_one(c, 12, ModeSpec.try_dict())), ModeSpec.try_dict())]
        r = rules.detect(c) if c.dtype.kind == "f" else None
        if r is not None:
            cand.append((len(pco_one(c, 12, ModeSpec.try_float_mult(r["step"]))), ModeSpec.try_float_mult(r["step"])))
        k = min(range(len(cand)), key=lambda i: cand[i][0]); modes.append(cand[k][1]); sizes.append((cand[k][0], ("auto", "dict", "float-mult with our step")[k]))
    say("   pcodec, best mode per column (level 12): " + ", ".join("%s %d (%s)" % (f, s, m) for f, (s, m) in zip(("ra", "dec", "mag", "pra", "pdec", "sp"), sizes)))
    pcodec("sao", cols, raw, N, "pcodec, best mode per column GIVEN OUR STEP", level=12, modes=modes)
    zstd19("sao", data, N); xz9e("sao", data, N)
    say("published, not run here: OpenZL trained on this format 3,516,649 bytes")


def era5_rows(tag, fields, stored, values_per=None, shape2=(721, 1440)):
    """fields: list of 2-D float32 arrays (each its own rule); the standard set of rows"""
    raw = sum(f.nbytes for f in fields); values = sum(f.size for f in fields)
    row(tag, "as stored in the archive (Blosc-lz4, shuffle)", 1, raw, stored, values, 0, 0, True, "size only")
    for name, kw in (("ours: rules (default: shortest of rule and ranks)", {}), ("ours: rules, effort 0", {"effort": 0}), ("ours: the rule only", {"forms": ("grid", "rule")}), ("ours: ranks only", {"forms": ("ranks",)})):
        for t in (1, 4):
            run(tag, name, t, raw, values, lambda: pmap(lambda f: rules.encode(f, threads=1, **kw), fields, t), lambda bl: pmap(lambda b: rules.decode(b, threads=1), bl, t),
                lambda outs: all(bitsame(o, f) for o, f in zip(outs, fields)))
    from pcodec import ModeSpec
    flat = [np.ascontiguousarray(f).ravel() for f in fields]
    pcodec(tag, flat, raw, values, "pcodec (auto, level 8)")
    pcodec(tag, flat, raw, values, "pcodec (auto, level 12)", level=12, threads_list=(1,))
    pcodec(tag, flat, raw, values, "pcodec, Dict mode forced (level 8)", modes=[ModeSpec.try_dict()] * len(flat), threads_list=(1,))
    steps = [rules.detect(f) for f in fields]
    if all(s is not None for s in steps):
        pcodec(tag, flat, raw, values, "pcodec, FloatMult forced with OUR step (level 8)", modes=[ModeSpec.try_float_mult(s["step"]) for s in steps], threads_list=(1,))
    else:
        say("SKIP | %s | pcodec FloatMult with our step: %d of %d fields have no rule" % (tag, sum(s is None for s in steps), len(steps)))
    allb = b"".join(f.tobytes() for f in fields)
    if len(allb) <= 80 << 20 or not SMOKE:
        zstd19(tag, allb, values)
        shuf = np.frombuffer(allb, np.uint8).reshape(-1, 4).T.tobytes()
        import zstandard
        row(tag, "zstd -19 after a byte shuffle", 1, raw, len(zstandard.ZstdCompressor(level=19).compress(shuf)), values, 0, 0, True, "size only")
        xz9e(tag, allb, values)


def job_era5lab():
    say("ERA5, the study's sample: hours 1000000..1000002 (January 2014); float32, 721 x 1440; bits are per value")
    for v in ("10m_u_component_of_wind", "2m_temperature", "mean_sea_level_pressure", "total_precipitation"):
        got = [era5(v, h) for h in (1000000, 1000001, 1000002)]; got = [g for g in got if g[0] is not None]
        era5_rows("ERA5 " + v, [g[0] for g in got], sum(g[1] for g in got))
    a, st = era5("temperature", 1000000, True)
    if a is not None:
        era5_rows("ERA5 temperature, 37 levels", [a[i] for i in range(4 if SMOKE else 37)], st)
        for t in (1, 4):                           # the same through the package's own container (one rule per level)
            run("ERA5 temperature, 37 levels", "ours: rules.encode_each (one stream)", t, a.nbytes, a.size, lambda: rules.encode_each(a, threads=t), lambda b: rules.decode(b, threads=t), lambda o: bitsame(o, a))


def job_westermo():
    ids = [2, 3] if SMOKE else list(range(2, 20)); tabs = []; names = []; kinds = {}
    for i in ids:
        n, t = westermo(i); tabs.append(t); names.append(n); notes = []; rules.encode_table(t, explain=notes)
        for s in notes[1:]:
            k = "const" if s == "const" else "grid" if s.startswith("grid") else "count" if s.startswith("counter") else "fcount" if s.startswith("float counter") else "own rule or none"
            kinds[k] = kinds.get(k, 0) + 1
    raw = sum(t.nbytes for t in tabs); values = sum(t.size for t in tabs)
    say("Westermo, servers %d..%d (settings were fixed on server 1): %d values, %.1f MB as float64; bits are per value; columns found as %s" % (ids[0], ids[-1], values, raw / 1e6, kinds))
    for eff in (1, 0):
        for t in (1, 4):
            run("Westermo 18 servers", "ours: rules.encode_table, effort %d" % eff, t, raw, values, lambda: [rules.encode_table(x, threads=t, effort=eff) for x in tabs],
                lambda bl: [rules.decode_table(b, threads=t) for b in bl], lambda outs: all(bitsame(o, x) for o, x in zip(outs, tabs)))
    cols = [np.ascontiguousarray(x[:, j]) for x in tabs for j in range(x.shape[1])]
    pcodec("Westermo 18 servers", cols, raw, values, "pcodec per column (auto, level 8)")
    pcodec("Westermo 18 servers", cols, raw, values, "pcodec per column (auto, level 12)", level=12, threads_list=(1,))
    allb = b"".join(np.ascontiguousarray(x.T).tobytes() for x in tabs)
    zstd19("Westermo 18 servers", allb, values); xz9e("Westermo 18 servers", allb, values)
    try:
        import pyarrow as pa, pyarrow.parquet as pq, io
        for t in (1, 4):
            pa.set_cpu_count(t)

            def enc():
                out = []
                for x, n in zip(tabs, names):
                    buf = io.BytesIO(); pq.write_table(pa.table({c: x[:, j] for j, c in enumerate(n)}), buf, compression="zstd"); out.append(buf.getvalue())
                return out
            run("Westermo 18 servers", "Parquet + zstd (pyarrow defaults)", t, raw, values, enc, lambda bl: [pq.read_table(io.BytesIO(b), use_threads=t > 1) for b in bl],
                lambda outs: all(np.asarray(o.column(c)).tobytes() == np.ascontiguousarray(x[:, j]).tobytes() for o, x, n in zip(outs, tabs, names) for j, c in enumerate(n)))
    except ImportError:
        say("SKIP | Westermo | parquet: pyarrow missing")


def era5_survey(tag, variables, hours, levels):
    """one line per variable over all its fields: was a rule found, and bits a value for each coder"""
    from pcodec import ModeSpec
    say("%s: hours %s; bits are per value (32 = raw float32)" % (tag, hours))
    tot = {}
    for v in variables:
        acc = {}; nf = 0; nrule = 0; forms = {}; nan = 0; t_enc = t_dec = 0.0
        for h in hours:
            a, st = era5(v, h, levels)
            if a is None:
                continue
            fields = [a[i] for i in range(a.shape[0])] if levels else [a]
            if SMOKE:
                fields = fields[:3]
            acc["stored"] = acc.get("stored", 0) + st * len(fields) // (a.shape[0] if levels else 1)
            for f in fields:
                nf += 1; nan += int(not np.isfinite(f).all()); r = rules.detect(f); flat = np.ascontiguousarray(f).ravel()
                t0 = time.perf_counter(); blob = rules.encode(f, threads=1); t_enc += time.perf_counter() - t0
                t0 = time.perf_counter(); back = rules.decode(blob, threads=1); t_dec += time.perf_counter() - t0
                if not bitsame(back, f):
                    raise SystemExit("NOT EXACT: %s hour %d" % (v, h))
                k = {0: "none", 1: "rule", 2: "grid", 3: "ranks"}[blob[11 + 16]]; forms[k] = forms.get(k, 0) + 1
                sz = {"ours": len(blob), "ours, rule only": len(rules.encode(f, threads=1, forms=("grid", "rule"))), "ours, ranks only": len(rules.encode(f, threads=1, forms=("ranks",))),
                      "pcodec auto 8": len(pco_one(flat, 8)), "pcodec auto 12": len(pco_one(flat, 12)), "pcodec dict": len(pco_one(flat, 8, ModeSpec.try_dict()))}
                if r is not None:
                    nrule += 1; sz["pcodec float-mult, our step"] = len(pco_one(flat, 8, ModeSpec.try_float_mult(r["step"])))
                sz["best pcodec"] = min(x for k2, x in sz.items() if k2.startswith("pcodec"))
                for k2, x in sz.items():
                    acc[k2] = acc.get(k2, 0) + x
                acc["n"] = acc.get("n", 0) + f.size
        if not nf:
            say("VAR | %-52s | no data" % v); continue
        n = acc.pop("n"); b = lambda k: 8.0 * acc[k] / n if k in acc else float("nan")
        say("VAR | %-52s | %3d fields, rule found on %3d, %d with nan; chosen %s | stored %6.2f | pcodec auto %6.2f, level 12 %6.2f, dict %6.2f, float-mult with our step %6.2f | ours: rule %6.2f, ranks %6.2f, kept %6.2f | vs stored %+6.1f %%, vs best pcodec %+6.1f %% | ours %5.1f / %5.1f MB/s"
            % (v, nf, nrule, nan, forms, b("stored"), b("pcodec auto 8"), b("pcodec auto 12"), b("pcodec dict"), b("pcodec float-mult, our step"), b("ours, rule only"), b("ours, ranks only"), b("ours"),
               100 * (acc["ours"] / acc["stored"] - 1), 100 * (acc["ours"] / acc["best pcodec"] - 1), 4 * n / 1e6 / t_enc, 4 * n / 1e6 / t_dec))
        for k, x in acc.items():
            tot[k] = tot.get(k, 0) + x
        tot["n"] = tot.get("n", 0) + n; tot["fields"] = tot.get("fields", 0) + nf; tot["rule"] = tot.get("rule", 0) + nrule
    if tot:
        n = tot["n"]
        say("ALL | %s | %d fields, rule found on %d | bits a value: stored %.2f | pcodec auto %.2f, best pcodec form per field %.2f | ours %.2f | vs stored %+.1f %%, vs best pcodec %+.1f %%"
            % (tag, tot["fields"], tot["rule"], 8 * tot["stored"] / n, 8 * tot["pcodec auto 8"] / n, 8 * tot["best pcodec"] / n, 8 * tot["ours"] / n, 100 * (tot["ours"] / tot["stored"] - 1), 100 * (tot["ours"] / tot["best pcodec"] - 1)))


# ---------------------------------------------------------------- more public float tables (step 3)
TDC = "http://tdc-www.harvard.edu/catalogs/"       # the Telescope Data Center's binary catalogues: the family Silesia `sao` comes from
TDC_FILES = [("PPM", "PPM", None), ("IRAS", "IRAS", None), ("BSC5", "BSC5", None), ("SKY2000", "sky2k.tar.gz", "sky2k"), ("Hipparcos", "hipparcos.tar.gz", "hipparcos"),
             ("Hipparcos Input Catalogue", "hipinput.tar.gz", "hipinput"), ("SAO from the same server", "SAO", None)]


def tdc_dtype(head):
    """the record layout from the 28-byte header (7 int32: STAR0, STAR1, STARN, STNUM, MPROP, NMAG, NBENT), as documented
    at tdc-www.harvard.edu/catalogs/catalogsb.html; the byte order is the one that gives a sane record length"""
    for e in (">", "<"):
        h = np.frombuffer(head[:28], e + "i4")
        if 0 < h[6] < 1024:
            break
    else:
        raise SystemExit("TDC header: no sane record length")
    f = []
    if h[3] == 1: f.append(("xno", e + "f4"))
    elif h[3] == 4: f.append(("id", e + "i4"))
    elif h[3] != 0: raise SystemExit("TDC header: catalogue numbers of kind %d are not handled" % h[3])
    f += [("ra", e + "f8"), ("dec", e + "f8"), ("sp", "S2"), ("mag", e + "i2", (abs(int(h[5])),))]
    if h[4] != 0: f += [("pra", e + "f4"), ("pdec", e + "f4")]
    dt = np.dtype(f)
    if dt.itemsize != h[6]:
        raise SystemExit("TDC header: layout of %d bytes, header says %d" % (dt.itemsize, h[6]))
    return dt, abs(int(h[2])), e


def fake_tdc(n=30000):
    """SMOKE only: a made-up catalogue in the format (big-endian, catalogue numbers, 2 magnitudes, proper motions)"""
    r = np.random.default_rng(3); dt = np.dtype([("id", ">i4"), ("ra", ">f8"), ("dec", ">f8"), ("sp", "S2"), ("mag", ">i2", (2,)), ("pra", ">f4"), ("pdec", ">f4")])
    rec = np.zeros(n, dt); rec["id"] = np.arange(1, n + 1); rec["ra"] = np.sort(r.integers(0, 86_400_000, n)) * (np.pi / 43200e3); rec["dec"] = r.integers(-32_000_000, 32_000_000, n) * (np.pi / 648000e2)
    rec["sp"] = b"A0"; rec["mag"] = r.integers(-100, 1500, (n, 2)); rec["pra"] = r.integers(-500, 500, n) * (np.pi / 43200e4); rec["pdec"] = r.integers(-500, 500, n) * (np.pi / 648000e3)
    return np.array([0, 1, n, 4, 1, 2, dt.itemsize], ">i4").tobytes() + rec.tobytes()


def record_rows(tag, data, dt, offset):
    from pcodec import ModeSpec
    raw = len(data); rec = np.frombuffer(data[offset:offset + (raw - offset) // dt.itemsize * dt.itemsize], dt); N = len(rec)
    say("%s: %d bytes, %d records of %d bytes; bits are per record" % (tag, raw, N, dt.itemsize))
    notes = []; rules.encode_records(data, dt, offset, explain=notes)
    for s in notes: say("   " + s[:150])
    for eff in (1, 0):
        for t in (1, 4):
            run(tag, "ours: rules, effort %d" % eff, t, raw, N, lambda: rules.encode_records(data, dt, offset, threads=t, effort=eff), lambda b: rules.decode_records(b, threads=t), lambda o: o == data)
    cols = []; names = []
    for name in dt.names:                               # pcodec gets every column in the machine's own byte order
        c = np.ascontiguousarray(rec[name]); c = c.view("<u2") if c.dtype.kind == "S" else c.astype(c.dtype.newbyteorder("="))
        for k in range(c.shape[1] if c.ndim == 2 else 1):
            cols.append(np.ascontiguousarray(c[:, k] if c.ndim == 2 else c)); names.append(name if c.ndim == 1 else "%s%d" % (name, k))
    pcodec(tag, cols, raw, N, "pcodec per column (auto, level 8)")
    pcodec(tag, cols, raw, N, "pcodec per column (auto, level 12)", level=12, threads_list=(1,))
    modes = []; sizes = []
    for c in cols:
        cand = [(len(pco_one(c, 12)), None, "auto"), (len(pco_one(c, 12, ModeSpec.try_dict())), ModeSpec.try_dict(), "dict")]
        r = rules.detect(c) if c.dtype.kind == "f" else None
        if r is not None:
            cand.append((len(pco_one(c, 12, ModeSpec.try_float_mult(r["step"]))), ModeSpec.try_float_mult(r["step"]), "float-mult with our step"))
        k = min(range(len(cand)), key=lambda i: cand[i][0]); modes.append(cand[k][1]); sizes.append("%s %d (%s)" % (names[len(sizes)], cand[k][0], cand[k][2]))
    say("   pcodec, best mode per column (level 12): " + ", ".join(sizes))
    pcodec(tag, cols, raw, N, "pcodec, best mode per column GIVEN OUR STEP", level=12, modes=modes, threads_list=(1,))
    zstd19(tag, data, N); xz9e(tag, data, N, threads_list=(1,))


def job_tables():
    import io, tarfile
    files = [("made-up catalogue", None, None)] if SMOKE else TDC_FILES
    for tag, name, member in files:
        if SMOKE:
            data = fake_tdc()
        else:
            data = open(fetch(TDC + name, WORK + "/tdc/" + name), "rb").read()
            if member:
                tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:gz"); hit = [m for m in tf.getmembers() if os.path.basename(m.name) == member]
                if len(hit) != 1:                       # a name that matches no member, or two, stops the job: it never guesses
                    raise SystemExit("%s: %d members named %s in the archive (%s)" % (tag, len(hit), member, [m.name for m in tf.getmembers()][:6]))
                data = tf.extractfile(hit[0]).read()
        dt, n, e = tdc_dtype(data)
        if 28 + n * dt.itemsize != len(data):
            raise SystemExit("%s: %d bytes, header says %d" % (tag, len(data), 28 + n * dt.itemsize))
        record_rows("catalogue " + tag + (" (big-endian)" if e == ">" else " (little-endian)"), data, dt, 28)
    try:
        import netCDF4
    except ImportError:
        say("SKIP | NOAA PSL reanalysis: netCDF4 missing"); return
    for var, url in (() if SMOKE else (("air", "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis/surface/air.sig995.2023.nc"), ("slp", "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis/surface/slp.2023.nc"),
                                      ("air", "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis/surface/air.sig995.2022.nc"))):
        p = fetch(url, WORK + "/psl/" + url.rsplit("/", 1)[1]); ds = netCDF4.Dataset(p); ds.set_auto_maskandscale(False); v = ds[var]
        a = np.ascontiguousarray(v[:]); tag = "NCEP/NCAR reanalysis " + url.rsplit("/", 1)[1]
        say("%s: variable %s %s %s, file %d bytes (netCDF-4, deflate + shuffle); attributes %s; %s" % (tag, var, a.dtype, a.shape, os.path.getsize(p), {k: str(v.getncattr(k))[:30] for k in v.ncattrs() if k in ("scale_factor", "add_offset", "precision", "least_significant_digit", "units")}, rules.explain(a)[:140]))
        if a.dtype != np.float32:
            say("SKIP | %s | not float32 in the file" % tag); continue
        raw = a.nbytes; vals = a.size
        row(tag, "as stored (netCDF-4 deflate + shuffle; whole file with its axes)", 1, raw, os.path.getsize(p), vals, 0, 0, True, "size only")
        for t in (1, 4):
            run(tag, "ours: rules.encode (one rule for the year)", t, raw, vals, lambda: rules.encode(a, threads=t), lambda b: rules.decode(b, threads=t), lambda o: bitsame(o, a))
        run(tag, "ours: rules.encode_each (one rule per time step)", 4, raw, vals, lambda: rules.encode_each(a, threads=4), lambda b: rules.decode(b, threads=4), lambda o: bitsame(o, a))
        flat = [np.ascontiguousarray(a).ravel()]
        pcodec(tag, flat, raw, vals, "pcodec (auto, level 8)", threads_list=(1,)); pcodec(tag, flat, raw, vals, "pcodec (auto, level 12)", level=12, threads_list=(1,))
        from pcodec import ModeSpec
        pcodec(tag, flat, raw, vals, "pcodec, Dict mode forced (level 8)", modes=[ModeSpec.try_dict()], threads_list=(1,))
        r = rules.detect(a)
        if r is not None:
            pcodec(tag, flat, raw, vals, "pcodec, FloatMult forced with OUR step (level 8)", modes=[ModeSpec.try_float_mult(r["step"])], threads_list=(1,))
        zstd19(tag, a.tobytes(), vals); xz9e(tag, a.tobytes(), vals, threads_list=(1,))
        os.remove(p)


def table_rows(tag, tab, names):
    raw = tab.nbytes; values = tab.size; notes = []; rules.encode_table(tab, explain=notes); kinds = {}
    for s in notes[1 if notes and notes[0].startswith("shared") else 0:]:
        k = "const" if s == "const" else "grid" if s.startswith("grid") else "count" if s.startswith("counter") else "fcount" if s.startswith("float counter") else "ranks" if "coded as ranks" in s else "none" if "no whole-number rule" in s else "own rule"
        kinds[k] = kinds.get(k, 0) + 1
    say("%s: %d rows x %d columns, %.1f MB as float64, %d nan; bits are per value; columns found as %s" % (tag, tab.shape[0], tab.shape[1], raw / 1e6, int(np.isnan(tab).sum()), kinds))
    for s in [x for x in notes if "own rule" in x][:6]: say("   e.g. " + s[:170])
    for eff in (1, 0):
        for t in (1, 4):
            run(tag, "ours: rules.encode_table, effort %d" % eff, t, raw, values, lambda: rules.encode_table(tab, threads=t, effort=eff), lambda b: rules.decode_table(b, threads=t), lambda o: bitsame(o, tab))
    cols = [np.ascontiguousarray(tab[:, j]) for j in range(tab.shape[1])]
    pcodec(tag, cols, raw, values, "pcodec per column (auto, level 8)")
    pcodec(tag, cols, raw, values, "pcodec per column (auto, level 12)", level=12, threads_list=(1,))
    allb = np.ascontiguousarray(tab.T).tobytes()
    zstd19(tag, allb, values); xz9e(tag, allb, values, threads_list=(1,)); parquet_zstd(tag, tab, names, values)


def csv_table(path, nrows=None):
    """numeric columns of a CSV as float64 (the nearest double to each text); columns that are not numbers are dropped"""
    import pandas as pd
    df = pd.read_csv(path, float_precision="round_trip", nrows=nrows, low_memory=False)
    num = df.select_dtypes(include=[np.number]); dropped = [c for c in df.columns if c not in num.columns]
    return [str(c) for c in num.columns], np.ascontiguousarray(num.to_numpy(np.float64)), dropped


def job_rates2():
    import zipfile
    Z = "https://zenodo.org/api/records/15442251/files/%s/content"
    sets = [("TimeTrack network throughput (7 nodes, 45 s, 30 days)", Z % "throughputs_dataset.csv", "tt_throughputs.csv"), ("TimeTrack compute and disk (same cluster)", Z % "compute_dataset.csv", "tt_compute.csv"),
            ("Exathlon Spark trace app1/1_0_100000_15 (1 s, values rounded to 0.1)", "https://raw.githubusercontent.com/exathlonbenchmark/exathlon/master/data/raw/app1/1_0_100000_15.zip", "exathlon.zip")]
    for tag, url, fn in sets:
        if SMOKE:
            p = os.environ["MLCODEC_WESTERMO"]
        else:
            p = fetch(url, WORK + "/rates2/" + fn)
            if fn.endswith(".zip"):
                z = zipfile.ZipFile(p); m = [x for x in z.namelist() if x.endswith(".csv")]
                if len(m) != 1:
                    raise SystemExit("%s: %d csv files in the zip, expected 1: %s" % (tag, len(m), m[:4]))
                z.extract(m[0], WORK + "/rates2"); p = os.path.join(WORK, "rates2", m[0])
        names, tab, dropped = csv_table(p, 5000 if SMOKE else None)
        if dropped: say("   %s: columns that are not numbers, left out: %s" % (tag, dropped[:5]))
        table_rows(tag + (" [SMOKE stand-in]" if SMOKE else ""), tab, names)
        if SMOKE: break


# ---------------------------------------------------------------- calibrated survey images back to whole counts
SDSS = "https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/%d/%d/frame-%s-%06d-%d-%04d.fits.bz2"
SDSS_FRAMES = [("r", 3918, 3, 213), ("g", 3918, 3, 213), ("i", 3918, 3, 213), ("z", 3918, 3, 213), ("r", 3918, 5, 100), ("g", 1000, 2, 150), ("i", 4263, 4, 120), ("r", 756, 1, 100),   # the study's
               ("g", 2583, 2, 136), ("i", 4192, 4, 300), ("z", 5045, 6, 200)]                                                                                                  # new today
GALEX = "http://galex.stsci.edu/data/GR6/pipe/%s/d/01-main/0001-img/07-try/%s-%s-%s.fits.gz"
GALEX_TILES = [("01-vsn/03000-MISDR1_24278_0266", "MISDR1_24278_0266", "nd"), ("01-vsn/03000-MISDR1_24278_0266", "MISDR1_24278_0266", "fd"), ("01-vsn/03001-MISDR1_24279_0266", "MISDR1_24279_0266", "nd"),
               ("02-vsn/50270-AIS_270", "AIS_270_sg01", "nd"), ("02-vsn/50100-AIS_100", "AIS_100_sg01", "nd")]


def image_rows(tag, img, ours, side, archived, counts, extra=()):
    """img: float32 2-D. ours: (encode, decode) closures. side: bytes of calibration counted with ours. counts: the
    recovered whole numbers (for the reference coders that take whole numbers), or None"""
    import gzip, bz2 as _bz2, lzma, io, zstandard
    raw = img.nbytes; n = img.size; be = img.astype(">f4").tobytes()
    if archived:
        row(tag, "as archived (%s)" % archived[0], 1, raw, archived[1], n, 0, 0, True, "size only")
    te, blob = best(ours[0]); td, back = best(lambda: ours[1](blob))
    row(tag, "ours: whole counts through the integer coder", 1, raw, len(blob), n, te, td, bitsame(back, img), "calibration not counted: the archive holds it either way")
    row(tag, "ours + the calibration it needs (zstd -19)", 1, raw, len(blob) + side, n, te, td, bitsame(back, img))
    for name, enc, dec in (("gzip -9 of the image bytes", lambda: gzip.compress(be, 9), gzip.decompress), ("bzip2 -9 of the image bytes", lambda: _bz2.compress(be, 9), _bz2.decompress),
                           ("xz -9e of the image bytes", lambda: lzma.compress(be, preset=9 | lzma.PRESET_EXTREME), lzma.decompress),
                           ("zstd -19 of the image bytes", lambda: zstandard.ZstdCompressor(level=19).compress(be), lambda b: zstandard.ZstdDecompressor().decompress(b, max_output_size=len(be)))):
        run(tag, name, 1, raw, n, enc, dec, lambda o: o == be, reps=1)
    flat = [np.ascontiguousarray(img).ravel()]
    pcodec(tag, flat, raw, n, "pcodec on the floats (auto, level 8)", threads_list=(1,))
    run(tag, "ours: rules.encode on the floats (no calibration given)", 1, raw, n, lambda: rules.encode(img, threads=1), lambda b: rules.decode(b, threads=1), lambda o: bitsame(o, img), reps=1)
    try:
        from astropy.io import fits
        def gz2():
            b = io.BytesIO(); fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(img, compression_type="GZIP_2", quantize_level=0)]).writeto(b); return b.getvalue()
        t0 = time.perf_counter(); z = gz2(); te = time.perf_counter() - t0
        t0 = time.perf_counter(); back = np.asarray(fits.open(io.BytesIO(z))[1].data); td = time.perf_counter() - t0
        row(tag, "FITS tile compression GZIP_2 on the floats", 1, raw, len(z), n, te, td, back.astype(np.float32).tobytes() == img.tobytes(), "whole HDU bytes")
        if counts is not None and counts.min() >= 0 and counts.max() < 65536:
            u16 = counts.astype(np.uint16)
            def rice():
                b = io.BytesIO(); fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(u16, compression_type="RICE_1")]).writeto(b); return b.getvalue()
            t0 = time.perf_counter(); z = rice(); te = time.perf_counter() - t0
            t0 = time.perf_counter(); back = np.asarray(fits.open(io.BytesIO(z))[1].data); td = time.perf_counter() - t0
            row(tag, "FITS RICE_1 (fpack's coder) on OUR recovered counts", 1, raw, len(z) + side, n, te, td, np.array_equal(back, u16), "needs our transform; + calibration")
    except ImportError:
        say("SKIP | %s | FITS tile compression: astropy missing" % tag)
    from shutil import which
    if counts is not None and counts.min() >= 0 and counts.max() < 65536 and which("cjxl") and which("djxl"):
        p = os.path.join(WORK, "c.pgm"); o = os.path.join(WORK, "c.jxl"); b = os.path.join(WORK, "cb.pgm"); H, W = counts.shape
        open(p, "wb").write(b"P5\n%d %d\n65535\n" % (W, H) + counts.astype(">u2").tobytes())
        t0 = time.perf_counter(); r = subprocess.run(["cjxl", p, o, "-d", "0", "-e", "7", "--quiet"], capture_output=True); te = time.perf_counter() - t0
        t0 = time.perf_counter(); r2 = subprocess.run(["djxl", o, b, "--quiet"], capture_output=True); td = time.perf_counter() - t0
        if r.returncode == 0 and r2.returncode == 0:
            row(tag, "JPEG-XL lossless e7 on OUR recovered counts", 1, raw, os.path.getsize(o) + side, n, te, td, open(b, "rb").read()[-H * W * 2:] == counts.astype(">u2").tobytes(), "needs our transform; + calibration")
        else:
            say("   cjxl failed: " + (r.stderr + r2.stderr).decode()[:160])
    pcodec(tag, [np.ascontiguousarray(counts).ravel()] if counts is not None else [], raw, n, "pcodec on OUR recovered counts", threads_list=(1,)) if counts is not None else None


def job_calib():
    import io, gzip, zstandard
    from astropy.io import fits
    say("Calibrated survey images as the whole detector counts they were computed from; bits are per pixel (32 = raw float32)")
    zs = lambda b: len(zstandard.ZstdCompressor(level=19).compress(b))
    frames = SDSS_FRAMES[:1] if SMOKE else SDSS_FRAMES
    for band, run_, camcol, field in frames:
        name = "frame-%s-%06d-%d-%04d" % (band, run_, camcol, field)
        p = os.environ["MLCODEC_SDSS"] if SMOKE else fetch(SDSS % (run_, camcol, band, run_, camcol, field), WORK + "/sdss/%s.fits.bz2" % name)
        arch = os.path.getsize(p); h = fits.open(io.BytesIO(bz2.open(p).read()))
        img = np.ascontiguousarray(h[0].data, np.float32); calib = np.asarray(h[1].data, np.float32); sk = h[2].data
        allsky = np.asarray(sk["ALLSKY"][0], np.float32); xi = np.asarray(sk["XINTERP"][0], np.float32); yi = np.asarray(sk["YINTERP"][0], np.float32)
        sky = rules.sky_image(allsky, yi, xi); notes = []
        blob = rules.encode_calibrated(img, calib, sky, "sdss", explain=notes)
        say("SDSS %s: %d x %d; %s" % (name, img.shape[1], img.shape[0], notes[0]))
        if blob is None:
            say("FAIL | SDSS %s | the calibration does not reproduce the image" % name); continue
        counts, _ = _fdlr.cal_fwd(img, calib, sky, 0, _fdlr.cal_drop(img))
        image_rows("SDSS " + name, img, (lambda: rules.encode_calibrated(img, calib, sky, "sdss"), lambda b: rules.decode_calibrated(b, calib, sky)),
                   zs(calib.tobytes() + allsky.tobytes() + xi.tobytes() + yi.tobytes()), ("bzip2, the whole FITS file with its calibration", arch), counts)
    for path, tile, band in ([] if SMOKE else GALEX_TILES):
        d = {}
        for k in ("int", "cnt", "rrhr"):
            p = fetch(GALEX % (path, tile, band, k), WORK + "/galex/%s-%s-%s.fits.gz" % (tile, band, k)); d[k + "_gz"] = os.path.getsize(p)
            d[k] = np.ascontiguousarray(np.asarray(fits.open(gzip.open(p))[0].data).astype(np.float32))
        tag = "GALEX %s %s" % (tile, band); notes = []
        blob = rules.encode_calibrated(d["int"], d["rrhr"], None, "ratio", explain=notes)
        say("%s: %d x %d; intensity = counts / exposure: %s; archive gzip: int %d, cnt %d, rrhr %d bytes" % (tag, d["int"].shape[1], d["int"].shape[0], notes[0], d["int_gz"], d["cnt_gz"], d["rrhr_gz"]))
        if blob is None:
            say("FAIL | %s | counts / exposure does not reproduce the intensity map" % tag); continue
        counts, _ = _fdlr.cal_fwd(d["int"], d["rrhr"], None, 1, 0)
        say("   recovered counts equal the archive's count map on %.4f of the pixels with exposure (%.4f of all)" % (float(np.mean(counts[d["rrhr"] > 0] == d["cnt"][d["rrhr"] > 0])), float(np.mean(counts == d["cnt"]))))
        image_rows(tag + " intensity map", d["int"], (lambda: rules.encode_calibrated(d["int"], d["rrhr"], None, "ratio"), lambda b: rules.decode_calibrated(b, d["rrhr"])), 0, ("gzip", d["int_gz"]), counts)
        for k, nm in (("cnt", "count map"), ("rrhr", "exposure map")):                       # the two maps the intensity is made from, through the general coder
            a = d[k]; raw = a.nbytes
            row(tag + " " + nm, "as archived (gzip)", 1, raw, d[k + "_gz"], a.size, 0, 0, True, "size only")
            run(tag + " " + nm, "ours: rules.encode (%s)" % rules.explain(a)[:60], 1, raw, a.size, lambda: rules.encode(a, threads=1), lambda b: rules.decode(b, threads=1), lambda o: bitsame(o, a), reps=1)
            pcodec(tag + " " + nm, [a.ravel()], raw, a.size, "pcodec on the floats (auto, level 8)", threads_list=(1,))
            run(tag + " " + nm, "xz -9e of the image bytes", 1, raw, a.size, lambda: __import__("lzma").compress(a.tobytes(), preset=9 | 0x80000000), __import__("lzma").decompress, lambda o: o == a.tobytes(), reps=1)
        for k in ("int", "cnt", "rrhr"): os.remove(WORK + "/galex/%s-%s-%s.fits.gz" % (tile, band, k))
    if not SMOKE:                                    # another survey, calibrated floats with no calibration at hand: is there anything to find?
        p = fetch("https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/j97c22uuq_flt.fits", WORK + "/hst_flt.fits")
        a = np.ascontiguousarray(fits.open(p)[1].data, np.float32)
        say("HST ACS/WFC calibrated frame j97c22uuq_flt, chip 1: %d x %d; %s" % (a.shape[1], a.shape[0], rules.explain(a)))
        raw = a.nbytes; be = a.astype(">f4").tobytes()
        run("HST ACS flt (no calibration at hand)", "ours: rules.encode on the floats", 1, raw, a.size, lambda: rules.encode(a, threads=1), lambda b: rules.decode(b, threads=1), lambda o: bitsame(o, a), reps=1)
        run("HST ACS flt (no calibration at hand)", "gzip -9 of the image bytes", 1, raw, a.size, lambda: gzip.compress(be, 9), gzip.decompress, lambda o: o == be, reps=1)
        pcodec("HST ACS flt (no calibration at hand)", [a.ravel()], raw, a.size, "pcodec on the floats (auto, level 8)", threads_list=(1,))



def job_saoprof():
    """where the sao decode time goes, one thread: the C integer coder, the integer coder's Python rank step, the rest"""
    import cProfile, pstats, io
    data = sao_bytes(); b = rules.encode_records(data, SAO_DT, 28, threads=1)
    lib = ints._load(); od = lib.fdli_decode; ou = ints._unrank; st = {"in": False, "fin": 0.0, "fall": 0.0, "un": 0.0}

    def wd(*a):
        t = time.perf_counter(); r = od(*a); d = time.perf_counter() - t; st["fall"] += d
        if st["in"]: st["fin"] += d
        return r

    def wu(*a):
        st["in"] = True; t = time.perf_counter(); r = ou(*a); st["un"] += time.perf_counter() - t; st["in"] = False; return r
    plain = []
    for _ in range(30):
        t = time.perf_counter(); o = rules.decode_records(b, threads=1); plain.append(time.perf_counter() - t)
    if o != data:
        say("FAIL | sao decode is not exact"); return
    lib.fdli_decode = wd; ints._unrank = wu; res = []
    for _ in range(30):
        for k in ("fin", "fall", "un"): st[k] = 0.0
        t = time.perf_counter(); rules.decode_records(b, threads=1); T = time.perf_counter() - t; res.append((T, st["fall"], st["un"] - st["fin"]))
    lib.fdli_decode = od; ints._unrank = ou
    res.sort(); m = res[len(res) // 2]; tp = float(np.median(plain))
    say("SPLIT | sao %d bytes | decode %.2f ms without timers (%.0f MB/s) | with timers %.2f ms = C integer coder %.2f + integer coder's Python rank step %.2f + rules front end %.2f" % (
        len(b), tp * 1e3, len(data) / 1e6 / tp, m[0] * 1e3, m[1] * 1e3, m[2] * 1e3, (m[0] - m[1] - m[2]) * 1e3))
    pr = cProfile.Profile(); pr.enable()
    for _ in range(20): rules.decode_records(b, threads=1)
    pr.disable(); out = io.StringIO(); pstats.Stats(pr, stream=out).sort_stats("tottime").print_stats(18)
    for ln in out.getvalue().splitlines():
        if ln.strip() and ("{" in ln or ".py" in ln):
            say("PROF | " + " ".join(ln.split())[:200])


JOBS = {"saoprof": job_saoprof, "tests": job_tests, "tables": job_tables, "rates2": job_rates2, "calib": job_calib, "sao": job_sao, "era5lab": job_era5lab, "westermo": job_westermo,
        "era5new": lambda: era5_survey("ERA5 surface, other years", ERA5_VARS[:4] if SMOKE else ERA5_VARS, [1000000] if SMOKE else ERA5_HOURS, False),
        "era5lev": lambda: era5_survey("ERA5 pressure levels, other years", ["temperature"] if SMOKE else ERA5_LEV_VARS, [1000000] if SMOKE else ERA5_LEV_HOURS, True)}

if __name__ == "__main__":
    job = sys.argv[1]
    os.makedirs(WORK, exist_ok=True)
    say("JOB %s%s | %s | mlcodec %s, fdlr library %s, integer coder %s | numpy %s" % (job, " (SMOKE: plumbing only, the numbers mean nothing)" if SMOKE else "", machine(), __import__("mlcodec").__version__,
                                                                                    _fdlr.available(), ints.available(), np.__version__))
    t0 = time.time()
    try:
        JOBS[job]()
        say("JOB DONE %s in %.0f s" % (job, time.time() - t0))
    finally:
        open("rules_results_%s.txt" % job, "w").write("\n".join(OUT) + "\n")
