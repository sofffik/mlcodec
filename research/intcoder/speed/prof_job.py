"""Run P1: where the integer coder's decode time goes, on the real cases, next to pcodec in the same job.

The package is loaded with a build of src_c/fdli.c that carries phase timers (-DFDLI_PROF; the environment variable
FDL4_LIB_DIR points at it). Every case is decoded through the package's own entry point on ONE thread; the time is
split three ways: inside fdli_decode (and there by phase), inside the copy expansion, and the rest (the Python front
end). Every fdli stream the decode touched is then timed alone, with pcodec on the same whole numbers.
All times are the best of REPS runs. PREDICTIONS.md, section P1, was written before this ran.
usage: prof_job.py <case> ...   cases: sao era5 ckpt tok
"""
import bz2, ctypes, glob, os, subprocess, sys, sysconfig, time
import numpy as np
import mlcodec.ints as ints

SMOKE = os.environ.get("INTS_SMOKE") == "1"
WORK = os.environ.get("WORK", "work")
REPS = 3 if SMOKE else 7
OUT = []
PH = ("work memory", "tables", "symbols, no context, no raw bits", "symbols, no context, raw bits", "symbols, context = previous", "symbols, context = previous + upper", "values from residuals", "checksum")


def say(s=""):
    print(s, flush=True); OUT.append(s)


LIB = ints._load()
if not hasattr(LIB, "fdli_prof"):
    raise SystemExit("the loaded fdli library has no phase timers (FDL4_LIB_DIR does not point at the -DFDLI_PROF build)")
LIB.fdli_prof.restype = None; LIB.fdli_prof.argtypes = [ctypes.c_void_p, ctypes.c_int]
RAW_DEC, RAW_EXP = LIB.fdli_decode, LIB.fdli_lz_expand
CLK = {"dec": 0, "exp": 0}
SEEN = None                                        # a list while the streams of a decode are being recorded


def _addr(x):
    return int(getattr(x, "value", x) or 0)


def _dec(src, ln, dst, n, w):
    t = time.perf_counter_ns(); r = RAW_DEC(src, ln, dst, n, w); CLK["dec"] += time.perf_counter_ns() - t
    if SEEN is not None and r == 0:
        blob = ctypes.string_at(_addr(src), ln)
        vals = np.frombuffer(ctypes.string_at(_addr(dst), n * w), {1: "u1", 2: "u2", 4: "u4", 8: "u8"}[w]).copy() if n else np.zeros(0, "u%d" % w)
        SEEN.append((blob, n, w, vals))
    return r


def _exp(*a):
    t = time.perf_counter_ns(); r = RAW_EXP(*a); CLK["exp"] += time.perf_counter_ns() - t
    return r


LIB.fdli_decode = _dec; LIB.fdli_lz_expand = _exp

BASE = None                                        # the library before the change, built in the same job (FDLI_BASE_LIB)
if os.environ.get("FDLI_BASE_LIB"):
    BASE = ctypes.CDLL(os.environ["FDLI_BASE_LIB"]); BASE.fdli_init.restype = None; BASE.fdli_init()
    for L in (BASE, LIB):
        L.fdli_bound.restype = ctypes.c_size_t; L.fdli_bound.argtypes = [ctypes.c_size_t, ctypes.c_int]
        L.fdli_encode.restype = ctypes.c_size_t; L.fdli_encode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    BASE.fdli_decode.restype = ctypes.c_int; BASE.fdli_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
DIFF = {"streams": 0, "v2 bytes differ": 0, "cross decode differs": 0, "v2": 0, "v3": 0}
if BASE is not None and hasattr(LIB, "fdli_encode_v"):
    LIB.fdli_encode_v.restype = ctypes.c_size_t
    LIB.fdli_encode_v.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def before(blob, n, w, vals):
    """the old library (stream version 2) on the same numbers: best decode ns of its own stream. Also checks that the
    new library, asked for version 2, writes the old library's bytes, and that each reads the other's version-2 stream."""
    stride = int.from_bytes(blob[16:24], "little") if blob[7] != 255 else 0; signed = blob[6]
    cap = BASE.fdli_bound(n, w); o1 = np.empty(cap, np.uint8); o2 = np.empty(cap, np.uint8)
    k1 = BASE.fdli_encode(vals.ctypes.data, n, w, signed, stride, o1.ctypes.data, cap)
    k2 = LIB.fdli_encode_v(vals.ctypes.data, n, w, signed, stride, o2.ctypes.data, cap, 2) if hasattr(LIB, "fdli_encode_v") else 0
    old = o1[:k1].copy(); DIFF["streams"] += 1; DIFF["v2"] += k1; DIFF["v3"] += len(blob)
    if not k2 or o2[:k2].tobytes() != old.tobytes():
        DIFF["v2 bytes differ"] += 1
    dst = np.empty(max(n, 1), vals.dtype); best = 1 << 62
    for _ in range(REPS):
        t = time.perf_counter_ns(); rc = BASE.fdli_decode(old.ctypes.data, k1, dst.ctypes.data, n, w); best = min(best, time.perf_counter_ns() - t)
    if rc or dst[:n].tobytes() != vals.tobytes():
        DIFF["cross decode differs"] += 1
    rc = RAW_DEC(old.ctypes.data, k1, dst.ctypes.data, n, w)
    if rc or dst[:n].tobytes() != vals.tobytes():
        DIFF["cross decode differs"] += 1
    return best, k1


def entropy(a):
    _, c = np.unique(a, return_counts=True); p = c / a.size
    return float(-(p * np.log2(p)).sum())


def size_cause(case, k, blob, n, w, vals, pcodec_bytes):
    """a stream where pcodec is smaller than we are: is it the predictor or the coding of the residuals?"""
    from pcodec import ChunkConfig, standalone
    signed = blob[6]; pred = blob[7]
    v = vals.view(("i%d" if signed else "u%d") % w).astype(np.int64)
    if pred == 0: r = v - v.min()
    elif pred == 1: r = np.diff(v, prepend=0)
    elif pred == 2: r = np.diff(np.diff(v, prepend=0), prepend=0)
    else:
        say("CAUSE | %s | %2d | predictor %d: not analysed" % (case, k, pred)); return
    z = ((r << 1) ^ (r >> 63)).astype(np.uint64) if pred else r.astype(np.uint64)
    e = np.frexp(z.astype(np.float64))[1].astype(np.int64)            # bit length (exact below 2^53)
    big = z >= 16; nn = np.where(big, e - 1, 0)
    tok = np.where(big, 16 + (nn - 4) * 4 + ((z >> np.maximum(nn - 2, 0).astype(np.uint64)) & 3).astype(np.int64), z.astype(np.int64))
    raw = float(np.where(big, nn - 2, 0).sum()) / n
    htok = entropy(tok) + raw; hval = entropy(z)
    alt = {}
    try:
        from pcodec import DeltaSpec
        for name, ds in (("no delta", "no_op"), ("conv1 order 2", ("try_conv1", 2)), ("delta 1", ("try_consecutive", 1)), ("delta 2", ("try_consecutive", 2)), ("lookback", "try_lookback")):
            f = getattr(DeltaSpec, ds if isinstance(ds, str) else ds[0], None)
            if f is None: continue
            spec = f() if isinstance(ds, str) else f(ds[1])
            alt[name] = 8.0 * len(standalone.simple_compress(v.astype(vals.view(("i%d" if signed else "u%d") % w).dtype), ChunkConfig(compression_level=8, delta_spec=spec))) / n
    except Exception as ex:
        alt["error"] = type(ex).__name__
    try:
        from pcodec import DeltaSpec
        rcfg = ChunkConfig(compression_level=8, delta_spec=DeltaSpec.no_op())
    except Exception:
        rcfg = ChunkConfig(compression_level=8)
    rr = 8.0 * len(standalone.simple_compress(np.ascontiguousarray(r), rcfg)) / n
    say("CAUSE | %s | %2d | ours %.3f bits, pcodec %.3f | our predictor %d: residual values order-0 %.3f, our tokens order-0 + raw bits %.3f (binning loss %.3f) | pcodec on OUR residuals, no delta %.3f | pcodec on the values, forced: %s"
        % (case, k, 8.0 * len(blob) / n, 8.0 * pcodec_bytes / n, pred, hval, htok, htok - hval, rr, " ".join("%s %.3f" % (a, b) if isinstance(b, float) else "%s %s" % (a, b) for a, b in alt.items())))


def prof(reset=True):
    b = (ctypes.c_uint64 * 16)(); LIB.fdli_prof(b, int(reset)); return list(b)


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for k in range(4):
        r = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-m", "900", "-o", path + ".part", url])
        if r.returncode == 0 and os.path.getsize(path + ".part") > 0:
            os.replace(path + ".part", path); return path
        time.sleep(5 * (k + 1))
    raise SystemExit("DOWNLOAD FAILED: " + url)


def pco_pair(a, level=8):
    """(coded bytes, best decode seconds) of pcodec on one array, or (None, None) when it does not take the type"""
    from pcodec import ChunkConfig, standalone
    try:
        b = standalone.simple_compress(np.ascontiguousarray(a), ChunkConfig(compression_level=level))
        best = 1e18
        for _ in range(REPS):
            t = time.perf_counter(); o = standalone.simple_decompress(b); best = min(best, time.perf_counter() - t)
        if o.tobytes() != np.ascontiguousarray(a).tobytes():
            raise SystemExit("pcodec round trip differs")
        return len(b), best
    except SystemExit:
        raise
    except Exception:                                # a type the binding refuses
        return None, None


def stream_rows(case, streams):
    """each fdli stream alone: header facts, phases, pcodec on the same numbers. -> (ours ns, pcodec ns, pcodec bytes)"""
    tot_o = tot_p = tot_b = 0.0; pb = 0; miss = 0
    for k, (blob, n, w, vals) in enumerate(streams):
        signed = blob[6]; pred = blob[7]; stride = int.from_bytes(blob[16:24], "little"); nblk = int.from_bytes(blob[32:36], "little")
        mix = {}
        if pred != 255:
            pos = 48 + 4 * nblk
            for b in range(nblk):
                c = blob[pos]; key = "m%d%s" % (c & 3, "d" if c >> 2 else ""); mix[key] = mix.get(key, 0) + 1; pos += int.from_bytes(blob[48 + 4 * b:52 + 4 * b], "little")
        src = np.frombuffer(blob, np.uint8); dst = np.empty(max(n, 1), vals.dtype); best = 1 << 62; ph = None
        for _ in range(REPS):
            prof(); t = time.perf_counter_ns(); rc = RAW_DEC(src.ctypes.data, len(blob), dst.ctypes.data, n, w); dt = time.perf_counter_ns() - t
            if rc or dst[:n].tobytes() != vals.tobytes():
                raise SystemExit("NOT EXACT: stream %d of %s" % (k, case))
            if dt < best:
                best, ph = dt, prof(False)
        typed = vals.view(("i%d" if signed else "u%d") % w)
        pl, pt = pco_pair(typed) if n >= 16 else (None, None)
        tot_o += best
        bb, b2 = before(blob, n, w, vals) if BASE is not None else (None, None)
        if bb: tot_b += bb
        if pt is None: miss += best
        else: tot_p += pt * 1e9; pb += pl
        nn = max(n, 1); sym = sum(ph[2:6])
        say("STREAM | %-22s | %2d | %s%d n=%d stride=%d | pred %s | blocks %s | ours %d B %.3f bits | %.2f ns/value: memory %.2f tables %.2f symbols %.2f raw bits %.2f values %.2f checksum %.2f%s | pcodec %s"
            % (case, k, "i" if signed else "u", 8 * w, n, stride, "raw" if pred == 255 else pred, " ".join("%s:%d" % kv for kv in sorted(mix.items())) or "-", len(blob), 8.0 * len(blob) / nn,
               best / nn, ph[0] / nn, ph[1] / nn, sym / nn, ph[12] / nn, ph[6] / nn, ph[7] / nn, " | before the change %.2f ns/value (%.2f x faster now), version 2 %d B" % (bb / nn, bb / best, b2) if bb else "",
               "%d B %.3f bits, %.2f ns/value, ours takes %.1f x its time" % (pl, 8.0 * pl / nn, pt * 1e9 / nn, best / (pt * 1e9)) if pt else "does not apply"))
        if pt and pl < 0.99 * len(blob) and len(blob) - pl > 2000:
            size_cause(case, k, blob, n, w, vals, pl)
    return tot_o, tot_p, pb, miss, tot_b


def case(name, raw_bytes, values, enc, dec, same, originals=None):
    """time dec(blob) on one thread and split it; then every stream alone. originals: arrays for pcodec on the source data"""
    global SEEN
    t = time.perf_counter(); blob = enc(); te = time.perf_counter() - t
    size = len(blob)
    SEEN = []; out = dec(blob); streams = SEEN; SEEN = None
    if not same(out):
        raise SystemExit("NOT EXACT: " + name)
    best = 1 << 62; keep = None
    for _ in range(REPS):
        CLK["dec"] = CLK["exp"] = 0; prof(); t = time.perf_counter_ns(); dec(blob); dt = time.perf_counter_ns() - t
        if dt < best:
            best, keep = dt, (CLK["dec"], CLK["exp"], prof(False))
    d, e, ph = keep; mb = raw_bytes / 1e6
    say("CASE | %s | %d bytes, %d values | ours %d bytes (%.3f bits a value) | encode %.1f MB/s (one run) | decode, ONE thread: %.2f ms = %.0f MB/s = %.2f ns a value"
        % (name, raw_bytes, values, size, 8.0 * size / values, mb / te, best / 1e6, mb / (best / 1e9), best / values))
    say("SPLIT | %s | inside fdli_decode %.1f %% (%d streams) | copy expansion %.1f %% | front end (everything else) %.1f %%" % (name, 100.0 * d / best, len(streams), 100.0 * e / best, 100.0 * (best - d - e) / best))
    tot = (sum(ph[:8]) + ph[12]) or 1
    say("PHASE | %s | of the time inside fdli_decode: %s" % (name, " | ".join("%s %.1f %%" % (PH[i] if i < 8 else "raw bits", 100.0 * ph[i] / tot) for i in (0, 1, 2, 3, 4, 5, 12, 6, 7) if ph[i])))
    say("CLASS | %s | symbol loop, ns a value of that class: %s" % (name, " | ".join("%s: %.2f ns over %d values" % (PH[2 + i], ph[2 + i] / ph[8 + i], ph[8 + i]) for i in range(4) if ph[8 + i])))
    so, sp, pb, miss, sb = stream_rows(name, streams)
    say("SAME NUMBERS | %s | the fdli streams alone %.2f ms%s; pcodec (level 8) on the same whole numbers %.2f ms (ours takes %.2f x its time), %d bytes against ours %d (streams pcodec does not take: %.2f ms of ours left out of its side)"
        % (name, so / 1e6, " (before the change %.2f ms, %.2f x faster now)" % (sb / 1e6, sb / so) if sb else "", sp / 1e6, (so - miss) / sp if sp else float("nan"), pb, sum(len(s[0]) for s in streams), miss / 1e6))
    if originals is not None:
        got = [pco_pair(a) for a in originals]
        if all(g[0] is not None for g in got):
            pt = sum(g[1] for g in got)
            say("SOURCE DATA | %s | pcodec (auto, level 8) on the original arrays: %d bytes, decode %.2f ms = %.0f MB/s; ours takes %.1f x its time" % (name, sum(g[0] for g in got), pt * 1e3, mb / pt, best / 1e9 / pt))
    say()


# ---------------------------------------------------------------- the cases
SAO_DT = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])


def job_sao():
    import mlcodec.rules as rules
    if SMOKE:
        r = np.random.default_rng(3); n = 30000; rec = np.zeros(n, SAO_DT)
        rec["ra"] = np.sort(r.integers(0, 1 << 26, n)) * (2 * np.pi / (1 << 26)); rec["dec"] = r.integers(-(1 << 24), 1 << 24, n) * (np.pi / (1 << 25))
        rec["sp"] = r.choice(np.array([b"A0", b"K0", b"G5", b"F8"], "S2"), n); rec["mag"] = r.integers(-100, 1200, n)
        rec["pra"] = (r.integers(-900, 900, n) * 1e-4).astype("<f4"); rec["pdec"] = (r.integers(-900, 900, n) * 1e-4).astype("<f4")
        data = bytes(28) + rec.tobytes()
    else:
        data = bz2.decompress(open(fetch("https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2", WORK + "/sao.bz2"), "rb").read())
        if len(data) != 7251944:
            raise SystemExit("sao: %d bytes, expected 7251944" % len(data))
        open(WORK + "/sao", "wb").write(data)          # for ozl_sao.sh in the same job
    rec = np.frombuffer(data[28:], SAO_DT)
    cols = [np.ascontiguousarray(rec[f]) for f in ("ra", "dec", "mag", "pra", "pdec")] + [np.ascontiguousarray(rec["sp"]).view("<u2")]
    if not hasattr(rules, "encode_records"):
        say("SKIP | sao | this package has no rules.encode_records (the record front end lives on branch rules-c)"); return
    case("sao through rules.encode_records", len(data), len(rec) * 6, lambda: rules.encode_records(data, SAO_DT, 28, threads=1), lambda b: rules.decode_records(b, threads=1), lambda o: o == data, cols)


ERA5 = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/"


def job_era5():
    import mlcodec.rules as rules
    for v in ("2m_temperature", "mean_sea_level_pressure", "total_precipitation"):
        if SMOKE:
            r = np.random.default_rng(len(v)); y, x = np.mgrid[0:181, 0:360]
            n = np.rint(9000 * np.sin(x / 31.0) * np.cos(y / 17.0) + r.normal(0, 5, x.shape)).astype(np.int64)
            a = (np.float64(250.0) + n * np.float64(0.0018310546875)).astype("<f4")
        else:
            import numcodecs
            p = fetch(ERA5 + "%s/1000000.0.0" % v, WORK + "/era5/%s.1000000" % v)
            a = np.frombuffer(numcodecs.Blosc().decode(open(p, "rb").read()), "<f4").reshape(721, 1440)
        case("ERA5 %s, hour 1000000, through rules.encode" % v, a.nbytes, a.size, lambda: rules.encode(a, threads=1), lambda b: rules.decode(b, threads=1),
             lambda o: o.dtype == a.dtype and o.shape == a.shape and o.tobytes() == a.tobytes(), [np.ascontiguousarray(a).ravel()])


def job_ckpt():
    r = np.random.default_rng(5); N = 200_000 if SMOKE else 4_000_000; ids = r.zipf(1.1, N) % 151936; H, Wd = (300, 480) if SMOKE else (1500, 2400); y, x = np.mgrid[0:H, 0:Wd]
    field = np.rint(9000 * np.sin(x / 61.0) * np.cos(y / 47.0) + 300 * np.sin(x * y / 90000.0) + r.normal(0, 6, x.shape)).astype(np.int32)
    sets = [("int64 token ids", ids.astype(np.int64), 0), ("int32 token ids", ids.astype(np.int32), 0), ("uint16 ids", (ids % 65536).astype(np.uint16), 0), ("int32 indices 0..255", r.integers(0, 256, N, dtype=np.int32), 0),
            ("0/1 mask in int32", r.integers(0, 2, N, dtype=np.int32), 0), ("int64 position ids", np.arange(N, dtype=np.int64), 0), ("int32 smooth field + noise", field, Wd),
            ("int8 weights, normal sd 20", np.clip(np.rint(r.standard_normal(N) * 20), -127, 127).astype(np.int8), 0)]
    for name, a, stride in sets:
        case("tensor: " + name, a.nbytes, a.size, lambda: ints.encode(a, stride=stride, threads=1), lambda b: ints.decode(b, a.dtype, a.shape, threads=1), lambda o: o.tobytes() == a.tobytes(), [a.reshape(-1)])


def corpus(kind, cap):
    out = []; n = 0
    pats = [os.path.join(sysconfig.get_paths()["stdlib"], "**", "*.py")] if kind == "code" else ["/usr/share/doc/**/*", "/usr/share/common-licenses/*", "/usr/share/perl5/**/*.pod", "/usr/share/man/man1/*"]
    for pat in pats:
        for f in sorted(glob.glob(pat, recursive=True)):
            if n >= cap or not os.path.isfile(f): continue
            try:
                b = open(f, "rb").read()
                if f.endswith(".gz"):
                    import gzip; b = gzip.decompress(b)
                s = b.decode("utf-8")
            except Exception: continue
            if len(s) > 200: out.append(s); n += len(s)
    return out, n


def job_tok():
    if SMOKE:
        r = np.random.default_rng(8); phrases = [r.zipf(1.3, int(r.integers(3, 30))) % 50257 for _ in range(400)]
        sets = [("synthetic phrases", np.concatenate([phrases[int(i)] for i in r.zipf(1.2, 20000) % 400]).astype(np.int32))]
    else:
        from tokenizers import Tokenizer
        sets = []
        for tname, kind in (("gpt2", "code"), ("Qwen/Qwen2.5-0.5B", "docs")):
            tok = Tokenizer.from_pretrained(tname); texts, nch = corpus(kind, 12_000_000)
            sets.append(("%s, %s" % (tname, kind), np.array([t for e in tok.encode_batch(texts) for t in e.ids], np.int32)[:3_000_000]))
    for name, ids in sets:
        case("token ids: " + name, ids.nbytes, ids.size, lambda: ints.encode(ids, stride=0), lambda b: ints.decode(b, ids.dtype, ids.shape, threads=1), lambda o: o.tobytes() == ids.tobytes(), [ids])


def machine():
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor()


if __name__ == "__main__":
    which = sys.argv[1:] or ["sao", "era5", "ckpt", "tok"]
    say("RUN P1 | %s | %d logical CPUs | every time is the best of %d runs on one thread | library with phase timers" % (machine(), os.cpu_count() or 1, REPS))
    for w in which:
        {"sao": job_sao, "era5": job_era5, "ckpt": job_ckpt, "tok": job_tok}[w]()
    if BASE is not None:
        say("OLD AND NEW LIBRARY | %d streams: the new library asked for version 2 wrote other bytes than the old one for %d; a version-2 stream not read back exactly: %d | size: version 2 %d bytes, version 3 %d bytes (%+.3f %%)"
            % (DIFF["streams"], DIFF["v2 bytes differ"], DIFF["cross decode differs"], DIFF["v2"], DIFF["v3"], 100.0 * (DIFF["v3"] - DIFF["v2"]) / max(DIFF["v2"], 1)))
    with open("ints_results_prof_%s.txt" % "_".join(which), "w") as f:
        f.write("\n".join(OUT) + "\n")
    print("JOB DONE", flush=True)
