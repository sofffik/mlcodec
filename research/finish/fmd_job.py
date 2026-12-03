"""research/finish/fmd_job.py = benchmarks/ulpack_table.py (round 43) with FM-Delta's public code run on every pair, so the
FM-Delta column of the ULPack table is MEASURED on our machine next to the published one. PREDICTION_fmdelta.md.
FM-Delta: github.com/ningwanyi/FM-Delta, built on the runner by run_codec.sh (cython), one thread, called per tensor
against the same reference; bfloat16 bits are passed as float16 (same sign and order). Its output is decoded and compared.
Our codec on the rows of Table 2 of ULPack (arXiv 2610.14184), the closest published lossless coder of checkpoint
differences (no code released). Same repositories, files, steps and pairs as the paper states; ratio = coded bytes of
the target's float tensors / their raw bytes, mean over the pairs of a row. ZipNN is run too: where our ZipNN number
equals the paper's, the data is the same data.
Paper, ratio ULPack / FM-Delta / ZipNN:  BLOOM 1k 0.3255 / 0.3677 / 0.4483;  BLOOM 5k 0.5267 / 0.5679 / 0.5880;
BLOOM 10k 0.5705 / 0.6130 / 0.6197;  Amber 0.4167 / 0.4660 / 0.5152;  Pythia-70m 0.6012 / 0.6412 / 0.6791;
MultiBERTs 0.7920 / 0.8116 / 0.8099.  Paper speed (one thread, Xeon 8358, the eight BLOOM 10k pairs): ULPack 43.2 /
38.9 MB/s encode / decode, FM-Delta 45.9 / 50.2, ZipNN 432.4 / 876.7."""
import json, os, re, subprocess, sys, time, urllib.request
import numpy as np, torch
import mlcodec
NP = os.cpu_count() or 1; T0 = time.time(); BUDGET = float(os.environ.get("BUDGET_MIN", "320")) * 60
try:
    from zipnn import ZipNN
except Exception as e:
    ZipNN = None; print("ZipNN not available:", repr(e)[:80])
try:
    import fmd
except Exception as e:
    fmd = None; print("FM-Delta not available:", repr(e)[:120])
    # Run 47101057971 went through all six rows without FM-Delta: the module sat in the working directory and Python
    # looks next to the script. The launcher's own import check ran with `python -c` from that directory, so it passed.
    # The job now gets PYTHONPATH and stops here when the module is required and missing.
    if os.environ.get("REQUIRE_FMD"): sys.exit("stopped: FM-Delta is required for this run and cannot be imported")
ULP = None
if os.environ.get("WITH_ULP"):                                # our reimplementation of ULPack (research/finish/ulpack), one thread, same machine
    try:
        import ulp as ULP; ULP.build(); ULP.load(); print("ULPack reimplementation built: %s" % ULP.libpath())
    except Exception as e:
        print("ULPack reimplementation not available: %r" % (e,)); sys.exit("stopped: the ULPack reimplementation is required for this run")
if os.environ.get("NO_FMD"): fmd = None; print("FM-Delta switched off for this run (its column is in results/fmdelta_job*.txt)")
if os.environ.get("NO_ZIPNN"): ZipNN = None; print("ZipNN switched off for this run (its columns are in the run before; memory on the BLOOM pairs peaked at 15.6 of 16 GB with it)")
FMD_CHUNK = 1 << 25                                           # FM-Delta gets large tensors in pieces of 2^25 values
# The first run of this job (all rows in one job, pieces of 2^27, ZipNN's buffers still alive) lost its runner after
# 67 minutes inside the BLOOM rows and with it every line. Now: five jobs, each a part of the table; buffers freed
# before FM-Delta; memory printed after every pair; a piece is skipped when less than 3 GB is free.
JOB = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SMALL = JOB == 0                                              # job 0: Pythia, MultiBERTs, Amber, the three BLOOM 1k pairs
TGTS = {1: [90000, 80000], 2: [70000, 60000], 3: [50000, 40000], 4: [30000, 20000]}.get(JOB, [])   # jobs 1-4: two targets each, a 5k and a 10k pair per target
def mem():
    try: import resource; peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError: peak = float("nan")                       # not on Windows (local smoke tests)
    try:
        import psutil; av = psutil.virtual_memory().available / 1e9
    except Exception: av = float("nan")
    return peak, av
H = "https://huggingface.co"
def left(): return BUDGET - (time.time() - T0)
def get_json(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60) as r: return json.loads(r.read())
        except Exception as e: err = e; time.sleep(3 + 4 * i)
    raise err
def fetch(repo, rev, fname, path):
    if os.path.exists(path): return True
    t = time.time(); ok = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", path, "%s/%s/resolve/%s/%s" % (H, repo, rev, fname)]).returncode == 0
    if ok: print("    downloaded %s@%s: %.2f GB in %.0f s" % (repo, rev, os.path.getsize(path) / 1e9, time.time() - t), flush=True)
    else: print("    DOWNLOAD FAILED %s@%s %s" % (repo, rev, fname), flush=True)
    return ok
def load(path):
    try: sd = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    return sd.get("state_dict", sd) if isinstance(sd, dict) else sd
def bits(t):
    """(numpy array of the stored bits, width, name of the type) for a float tensor, else None"""
    if t.dtype == torch.bfloat16: return t.contiguous().view(torch.int16).numpy().reshape(-1).view(np.uint16), 16, "bfloat16"
    if t.dtype == torch.float16: return t.contiguous().numpy().reshape(-1).view(np.uint16), 16, "float16"
    if t.dtype == torch.float32: return t.contiguous().numpy().reshape(-1).view(np.uint32), 32, "float32"
    return None
def zn(a, r, w, th):
    if ZipNN is None: return None
    for dt in (("bfloat16", "float16") if w == 16 else ("float32",)):
        try:
            z = ZipNN(bytearray_dtype=dt, threads=th, delta_compressed_type="byte"); return z, z.compress(bytearray(a.tobytes()), delta_second_data=bytearray(r.tobytes()))
        except Exception as e: err = e
    raise err

def pair(label, tgt, ref, cast16=False, time_one_thread=False):
    """tgt, ref: state dicts. Returns dict of ratios; prints one line."""
    raw = 0; size = {0: 0, 1: 0}; zsize = 0; nt = 0; kinds = set(); te = {0: 0.0, 1: 0.0}; td = {0: 0.0, 1: 0.0}; zte = ztd = 0.0; zok = ZipNN is not None; usize = 0; ute = utd = 0.0; uraw = 0; utail = 0; fsize = 0; fte = ftd = 0.0; fraw = 0; fok = fmd is not None; fbad = 0; fskip = 0
    for k, v in tgt.items():
        if not torch.is_tensor(v) or k not in ref or not torch.is_tensor(ref[k]) or ref[k].shape != v.shape: continue
        a = bits(v); b = bits(ref[k])
        if a is None or b is None or a[1] != b[1] or a[0].size == 0: continue
        x, w, kind = a; y = b[0]
        if cast16 and w == 32: x = v.numpy().reshape(-1).astype(np.float16).view(np.uint16); y = ref[k].numpy().reshape(-1).astype(np.float16).view(np.uint16); w = 16; kind = "float16 (cast)"
        x = np.ascontiguousarray(x); y = np.ascontiguousarray(y); raw += x.nbytes; nt += 1; kinds.add(kind)
        for level in (0, 1):
            th = 1 if time_one_thread else NP
            t = time.perf_counter(); p = bytes(next(iter(mlcodec._encode_stream([(x, w, y)], th, level)))); te[level] += time.perf_counter() - t
            out = np.empty(x.shape, x.dtype); t = time.perf_counter(); list(mlcodec._decode_stream([(np.frombuffer(p, np.uint8), out, y)], th)); td[level] += time.perf_counter() - t
            assert out.tobytes() == x.tobytes(), "round trip failed for " + k
            size[level] += len(p)
        if zok:
            try:
                xb, yb = bytearray(x.tobytes()), bytearray(y.tobytes()); z = None
                t = time.perf_counter(); z, c = zn(x, y, w, 1 if time_one_thread else NP); zte += time.perf_counter() - t; zsize += len(c)
                if time_one_thread:
                    yb2 = bytearray(y.tobytes()); t = time.perf_counter(); d = z.decompress(c, delta_second_data=yb2); ztd += time.perf_counter() - t
            except Exception as e:
                zok = False; print("    ZipNN failed on %s: %r" % (k, repr(e)[:90]))
        xb = yb = yb2 = c = d = z = None                          # ZipNN's copies must be gone before FM-Delta starts
        if ULP is not None:
            uk = "float32" if w == 32 else ("float16" if kind.startswith("float16") else "bfloat16")
            t = time.perf_counter(); ub = ULP.encode(x, y, uk); ute += time.perf_counter() - t
            t = time.perf_counter(); ud = ULP.decode(ub, y); utd += time.perf_counter() - t
            assert np.asarray(ud).tobytes() == x.tobytes(), "ULPack reimplementation round trip failed"
            usize += len(ub); uraw += x.nbytes
            try: utail += int(ULP.stats(ub)["raw_tail"])
            except Exception: pass
            del ub, ud
        if fok:
            try:
                xf = x.view(np.float32 if w == 32 else np.float16); yf = y.view(np.float32 if w == 32 else np.float16)
                for i0 in range(0, x.size, FMD_CHUNK):                # tensors above 2^27 values go in pieces: its working memory is several times the tensor
                    xc, yc = xf[i0:i0 + FMD_CHUNK], yf[i0:i0 + FMD_CHUNK]
                    if mem()[1] < 3.0: fskip += xc.nbytes; continue
                    t = time.perf_counter(); c = fmd.compress_param(yc, xc); fte += time.perf_counter() - t
                    t = time.perf_counter(); d = fmd.decompress_param(c, yc); ftd += time.perf_counter() - t
                    assert np.asarray(d).view(x.dtype).reshape(-1).tobytes() == xc.tobytes(), "FM-Delta round trip failed"
                    fsize += len(c); fraw += xc.nbytes; del c, d
            except BaseException as e:
                fbad += 1; print("    FM-Delta failed on %s (%d values): %r" % (k, x.size, repr(e)[:90]), flush=True)
                if fbad >= 3: fok = False
    if not raw: print("  %s: no comparable float tensors" % label); return None
    r = {"fast": size[0] / raw, "compact": size[1] / raw, "zipnn": zsize / raw if zok else None, "raw": raw,
         "fmd": fsize / fraw if fraw else None, "fraw": fraw, "fte": fte, "ftd": ftd,
         "ulp": usize / uraw if uraw else None, "uraw": uraw, "ute": ute, "utd": utd, "utail": utail, "usize": usize}
    line = "  %-22s %d tensors, %s, %.1f MB: fast %.4f  compact %.4f" % (label, nt, "+".join(sorted(kinds)), raw / 1e6, r["fast"], r["compact"]) + ("  ZipNN %.4f" % r["zipnn"] if zok else "")
    if uraw: line += "  ULPack (our reimplementation) %.4f (raw tail %.1f %% of its output; one thread %.0f / %.0f MB/s)" % (r["ulp"], 100.0 * utail / max(usize, 1), uraw / 1e6 / ute, uraw / 1e6 / utd)
    if fraw: line += "  FM-Delta %.4f (%.0f %% of the bytes; one thread %.0f / %.0f MB/s)" % (r["fmd"], 100.0 * fraw / raw, fraw / 1e6 / fte, fraw / 1e6 / ftd)
    line += "  [peak memory %.1f GB, free now %.1f GB%s]" % (mem()[0], mem()[1], "; FM-Delta skipped %.0f MB for lack of memory" % (fskip / 1e6) if fskip else "")
    if time_one_thread:
        mb = raw / 1e6; r.update(te=te, td=td, zte=zte, ztd=ztd)
        line += "   | one thread, MB/s encode / decode: fast %.0f / %.0f, compact %.0f / %.0f" % (mb / te[0], mb / td[0], mb / te[1], mb / td[1]) + (", ZipNN %.0f / %.0f (its encode time includes copying the buffers)" % (mb / zte, mb / ztd) if zok and ztd else "")
    print(line, flush=True); return r
def mean(rs, key):
    v = [r[key] for r in rs if r and r.get(key) is not None]; return sum(v) / len(v) if v else float("nan")
def row(name, rs, paper):
    rs = [r for r in rs if r]
    if not rs: print("== %s: nothing measured" % name); return
    ur = [r for r in rs if r.get("ulp") is not None]
    if ur:
        um = sum(r["uraw"] for r in ur) / 1e6
        print("== %s (%d pair%s): ULPack, our reimplementation, %.4f (paper's own figure %.4f; difference %+.4f) | one thread %.0f / %.0f MB/s encode / decode | mlcodec compact %.4f, fast %.4f" % (
            name, len(ur), "" if len(ur) == 1 else "s", mean(ur, "ulp"), paper[0], mean(ur, "ulp") - paper[0], um / sum(r["ute"] for r in ur), um / sum(r["utd"] for r in ur), mean(rs, "compact"), mean(rs, "fast")), flush=True)
    fr = [r for r in rs if r.get("fmd") is not None]; fm = sum(r["fraw"] for r in fr) / 1e6
    print("== %s (%d pair%s): mlcodec fast %.4f, compact %.4f, ZipNN here %.4f, FM-Delta here %s   | paper: ULPack %.4f, FM-Delta %.4f, ZipNN %.4f" % (
        name, len(rs), "" if len(rs) == 1 else "s", mean(rs, "fast"), mean(rs, "compact"), mean(rs, "zipnn"),
        ("%.4f on %d pair%s, one thread %.0f / %.0f MB/s encode / decode" % (mean(fr, "fmd"), len(fr), "" if len(fr) == 1 else "s", fm / sum(r["fte"] for r in fr), fm / sum(r["ftd"] for r in fr))) if fr else "not measured",
        paper[0], paper[1], paper[2]), flush=True)

print("job %d | machine: %d threads; %s" % (JOB, NP, subprocess.run("lscpu | grep -m1 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip()), flush=True)

print("\n######## Pythia-70m, 100k -> 101k, complete model as float16 ########", flush=True)
try:
    from safetensors.torch import load_file
    ok = SMALL and fetch("EleutherAI/pythia-70m", "step100000", "model.safetensors", "p100.st") and fetch("EleutherAI/pythia-70m", "step101000", "model.safetensors", "p101.st")
    if ok: row("Pythia-70m", [pair("100k -> 101k", load_file("p101.st"), load_file("p100.st"), cast16=True, time_one_thread=True)], (0.6012, 0.6412, 0.6791))
except Exception as e: print("  Pythia failed: %r" % (repr(e)[:160],))
for f in ("p100.st", "p101.st"):
    if os.path.exists(f): os.remove(f)

print("\n######## MultiBERTs, 80k -> 100k, complete model, float32 (seed 0; the paper does not state the seed) ########", flush=True)
try:
    ok = SMALL and fetch("google/multiberts-seed_0-step_80k", "main", "pytorch_model.bin", "mb80.bin") and fetch("google/multiberts-seed_0-step_100k", "main", "pytorch_model.bin", "mb100.bin")
    if ok: row("MultiBERTs", [pair("80k -> 100k", load("mb100.bin"), load("mb80.bin"), time_one_thread=True)], (0.7920, 0.8116, 0.8099))
except Exception as e: print("  MultiBERTs failed: %r" % (repr(e)[:160],))
for f in ("mb80.bin", "mb100.bin"):
    if os.path.exists(f): os.remove(f)

print("\n######## Amber-7B, ckpt_100 -> ckpt_101, shard 2 of 2, bfloat16 ########", flush=True)
try:
    fn = "pytorch_model-00002-of-00002.bin"
    ok = SMALL and fetch("LLM360/Amber", "ckpt_100", fn, "a100.bin") and fetch("LLM360/Amber", "ckpt_101", fn, "a101.bin")
    if ok: row("Amber", [pair("ckpt_100 -> ckpt_101", load("a101.bin"), load("a100.bin"), time_one_thread=True)], (0.4167, 0.4660, 0.5152))
except Exception as e: print("  Amber failed: %r" % (repr(e)[:160],))
for f in ("a100.bin", "a101.bin"):
    if os.path.exists(f): os.remove(f)

print("\n######## BLOOM, bigscience/bloom-intermediate, shard 36 of 72, bfloat16 ########", flush=True)
REPO, FN = "bigscience/bloom-intermediate", "pytorch_model_00036-of-00072.bin"; revs = {}
try:
    refs = get_json(H + "/api/models/" + REPO + "/refs"); names = [b["name"] for b in refs.get("branches", [])] + [t["name"] for t in refs.get("tags", [])]
    for nme in names:
        m = re.search(r"(\d+)\s*k\b", nme) if re.search(r"\d+\s*k\b", nme) else re.search(r"(\d{4,})", nme)
        if m: revs[int(m.group(1)) * (1000 if "k" in nme[m.start():m.end() + 1].lower() else 1)] = nme
    print("  %d revisions listed; steps recognised: %s" % (len(names), sorted(revs)[:60]), flush=True)
    if not revs: print("  revision names:", names[:60])
except Exception as e: print("  could not list revisions: %r" % (repr(e)[:120],))
have = {}
def shard(step):
    if step not in have:
        if step not in revs: print("    no revision for step %d" % step); return None
        p = "bloom_%d.bin" % step
        if not fetch(REPO, revs[step], FN, p): return None
        have[step] = p
    return load(have[step])
def drop(step):
    p = have.pop(step, None)
    if p and os.path.exists(p): os.remove(p)
r1k, r5k, r10k = [], [], []
try:
    for a, b in (((90000, 91000), (91000, 92000), (92000, 93000)) if SMALL else ()):                      # the 1k row first: it is the paper's largest margin
        if left() < 900: print("  time budget reached before %d -> %d" % (a, b)); break
        ra, rb = shard(a), shard(b)
        if ra is not None and rb is not None: r1k.append(pair("%dk -> %dk" % (a // 1000, b // 1000), rb, ra))
        del ra, rb
        if a != 90000: drop(a)
    for s in (91000, 92000, 93000): drop(s)
    row("BLOOM 1k", r1k, (0.3255, 0.3677, 0.4483))
    for tgt in TGTS:                                            # from late training backwards; 90k is already here
        if left() < 1500: print("  time budget reached before target %dk" % (tgt // 1000)); break
        t = shard(tgt)
        if t is None: continue
        r5 = shard(tgt - 5000)
        if r5 is not None: r5k.append(pair("%dk -> %dk" % ((tgt - 5000) // 1000, tgt // 1000), t, r5))
        del r5; drop(tgt - 5000)
        r10 = shard(tgt - 10000)
        if r10 is not None: r10k.append(pair("%dk -> %dk" % ((tgt - 10000) // 1000, tgt // 1000), t, r10, time_one_thread=True))
        del r10, t; drop(tgt)
    row("BLOOM 5k", r5k, (0.5267, 0.5679, 0.5880)); row("BLOOM 10k", r10k, (0.5705, 0.6130, 0.6197))
    rs = [r for r in r10k if r]
    if rs:
        mb = sum(r["raw"] for r in rs) / 1e6
        print("== speed, one thread, the %d BLOOM 10k pairs together (payload / total time), MB/s encode / decode: mlcodec fast %.0f / %.0f, compact %.0f / %.0f%s   | paper (Xeon 8358): ULPack 43.2 / 38.9, FM-Delta 45.9 / 50.2, ZipNN 432.4 / 876.7" % (
            len(rs), mb / sum(r["te"][0] for r in rs), mb / sum(r["td"][0] for r in rs), mb / sum(r["te"][1] for r in rs), mb / sum(r["td"][1] for r in rs),
            ", ZipNN here %.0f / %.0f" % (mb / sum(r["zte"] for r in rs), mb / sum(r["ztd"] for r in rs)) if all(r.get("ztd") for r in rs) else ""), flush=True)
except Exception as e: print("  BLOOM failed: %r" % (repr(e)[:200],))
print("total time %.0f min" % ((time.time() - T0) / 60))
