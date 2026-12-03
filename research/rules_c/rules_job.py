"""Whole-number rules on the free runner: sizes and speed against pcodec, zstd -19, xz -9e (and Parquet for tables).

usage: python rules_job.py <job>      results: stdout and rules_results_<job>.txt
  tests      the package's rule tests on this machine, on real samples it downloads, and stream hashes for a
             cross-machine comparison of the written bytes
  sao        Silesia `sao`
  era5lab    the study's own ERA5 sample (4 surface variables x 3 hours, one 37-level variable)
  westermo   the 18 held-out servers of the Westermo set
  era5new    ERA5 surface variables of other years          (hours and variables: ERA5_HOURS, ERA5_VARS below)
  era5lev    ERA5 pressure-level variables of other years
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


JOBS = {"tests": job_tests, "sao": job_sao, "era5lab": job_era5lab, "westermo": job_westermo,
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
