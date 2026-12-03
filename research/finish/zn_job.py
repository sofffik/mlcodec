"""zn_job.py - one benchmark table: mlcodec fast/compact/auto vs ZipNN on one machine (gap A of the summary).
Written by OpenCode from research/finish/zn_SPEC.md; reviewed and changed by Claude: sizes to three decimals, job 1 = the
BLOOM pair alone (job 0 = everything else), so each row compares both coders on one machine. PREDICTION_zn.md."""
import json, os, platform, re, subprocess, sys, time
PKG = r"C:\tmp\finish-scratch\pkg_zn"
if os.path.isdir(PKG): sys.path.insert(0, PKG)                                 # private copy of the package on this machine
import numpy as np
import mlcodec
H = "https://huggingface.co"
T0 = time.time(); BUDGET = float(os.environ.get("BUDGET_MIN", "300")) * 60.0; WORK = os.environ.get("WORK", "/mnt/work")
THREADS = (1, 4); PROFILES = (("fast", 0), ("compact", 1), ("auto", "auto")); KINDS = ("bfloat16", "float16", "float32")
DT = {"F32": np.float32, "F16": np.float16, "BF16": np.int16}; REPS = 3
STATS = {"rows": 0, "WIN": 0, "TRADE": 0, "LOSS": 0}; LOSSES = []
try: from zipnn import ZipNN; import zipnn as _zipnn_mod
except Exception: ZipNN = None; _zipnn_mod = None
def emit(s): print(str(s)[:300], flush=True)
def left(): return BUDGET - (time.time() - T0)
def clean(s): return re.sub(r"[|\r\n\t]+", " ", str(s)).strip()
def wid(kind): return 32 if kind == "float32" else 16
def mb(raw, sec): return int(round(raw / 1e6 / max(sec, 1e-9)))
def asnp(a): return np.ascontiguousarray(mlcodec._as_numpy(a)[0])
def kindof(a): return mlcodec._as_numpy(a)[1]
def rm(p):
    try: os.remove(p)
    except OSError: pass
def orig_of(x, kind): return mlcodec.as_bf16(np.ascontiguousarray(x, np.int16)) if kind == "bfloat16" else np.ascontiguousarray(x, np.float16 if kind == "float16" else np.float32)
def zn_dts(kind): return ("bfloat16", "float16") if kind == "bfloat16" else (("float16",) if kind == "float16" else ("float32",))
def zipnn_version():
    if ZipNN is None: return "absent"
    v = getattr(_zipnn_mod, "__version__", None) or getattr(ZipNN, "__version__", None)
    if v: return str(v)
    try: import importlib.metadata; return importlib.metadata.version("zipnn")
    except Exception: return "unknown"
def cpu_model():
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"^Model name:\s*(.+)$", out, re.M)
        if m and m.group(1).strip(): return m.group(1).strip()
    except Exception: pass
    return next((c for c in (platform.processor(), platform.uname().processor, platform.machine()) if c), "unknown")
def load_st(p):                                                                # safetensors -> arrays (ref_module_speed)
    b = np.fromfile(p, np.uint8); n = int(b[:8].view("<u8")[0]); h = json.loads(bytes(b[8:8 + n])); out = {}
    for k in sorted(h, key=lambda k: h[k]["data_offsets"][0] if k != "__metadata__" else -1):
        if k == "__metadata__" or h[k]["dtype"] not in DT: continue
        a, e = h[k]["data_offsets"]; arr = b[8 + n + a:8 + n + e].copy().view(DT[h[k]["dtype"]]).reshape(h[k]["shape"])
        out[k] = mlcodec.as_bf16(arr) if h[k]["dtype"] == "BF16" else arr
    return out
def torch_model(p):                                                            # .bin torch checkpoint -> arrays (ref_fmd_job load + bits)
    import torch
    try: sd = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
    except Exception: sd = torch.load(p, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd; out = {}
    for k, v in sd.items():
        if not torch.is_tensor(v): continue
        if v.dtype == torch.bfloat16: out[k] = mlcodec.as_bf16(np.ascontiguousarray(v.contiguous().view(torch.int16).numpy(), np.int16))
        elif v.dtype == torch.float16: out[k] = np.ascontiguousarray(v.numpy(), np.float16)
        elif v.dtype == torch.float32: out[k] = np.ascontiguousarray(v.numpy(), np.float32)
    return out
def norm_model(model):                                                         # name -> (contiguous bit array, kind); float16/bfloat16/float32 only, non-empty
    out = {}
    for k, v in model.items():
        kd = kindof(v); x = asnp(v)
        if kd not in KINDS or x.size == 0: continue
        if kd == "bfloat16": x = np.ascontiguousarray(x.view(np.int16))
        elif kd == "float16": x = np.ascontiguousarray(x, np.float16)
        else: x = np.ascontiguousarray(x, np.float32)
        out[k] = (x, kd)
    return out
def single_items(norm): return [(k, x, kd, None) for k, (x, kd) in norm.items()]
def delta_items(t, r):                                                         # same name, same shape, same dtype
    return [(k, x, kd, r[k][0]) for k, (x, kd) in t.items() if k in r and r[k][1] == kd and r[k][0].shape == x.shape]
def fetch(repo, rev, fname, path):
    if os.path.exists(path): return True
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ok = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", path, "%s/%s/resolve/%s/%s" % (H, repo, rev, fname)]).returncode == 0
    if not ok: rm(path); return False
    return True
def lookup_revs(repo):                                                         # /api/models/<repo>/refs + regex (ref_fmd_job)
    import urllib.request
    req = urllib.request.Request(H + "/api/models/" + repo + "/refs", headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r: data = json.loads(r.read())
    names = [b["name"] for b in data.get("branches", [])] + [t["name"] for t in data.get("tags", [])]; revs = {}
    for nme in names:
        m = re.search(r"(\d+)\s*k\b", nme) if re.search(r"\d+\s*k\b", nme) else re.search(r"(\d{4,})", nme)
        if m: revs[int(m.group(1)) * (1000 if "k" in nme[m.start():m.end() + 1].lower() else 1)] = nme
    return revs
def peak_mem_gb():
    try: import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except Exception:
        try: import psutil; return psutil.Process(os.getpid()).memory_info().rss / 1e9
        except Exception: return float("nan")
def ml_tensors(items, th, level, reps, raw):                                   # one job per tensor, whole list passed (ref_module_speed)
    n = len(items); jobs = [(it[1], wid(it[2]), it[3]) for it in items]; raws = [it[1].tobytes() for it in items]
    best_te = None; pay = None
    for _ in range(reps):
        t0 = time.perf_counter(); pay = [bytes(q) for q in mlcodec._encode_stream(jobs, th, level)]; dt = time.perf_counter() - t0
        if best_te is None or dt < best_te: best_te = dt
    size = sum(len(p) for p in pay); best_td = None
    for _ in range(reps):
        outs = [np.empty(it[1].shape, it[1].dtype) for it in items]; djobs = [(np.frombuffer(pay[i], np.uint8), outs[i], items[i][3]) for i in range(n)]
        t0 = time.perf_counter(); list(mlcodec._decode_stream(djobs, th)); dt = time.perf_counter() - t0
        if best_td is None or dt < best_td: best_td = dt
        if not all(outs[i].tobytes() == raws[i] for i in range(n)): raise ValueError("decode mismatch in mlcodec tensors mode")
    return (100.0 * size / raw, mb(raw, best_te), mb(raw, best_td))
def ml_module(items, th, level, reps, raw, tmp, delta):                        # whole model through the module (file on /dev/shm)
    state = {}; prev = {} if delta else None; xb = {}
    for (k, x, kd, y) in items:
        state[k] = orig_of(x, kd); xb[k] = x.tobytes()
        if delta: prev[k] = orig_of(y, kd)
    best_ts = None; size = None
    for _ in range(reps):
        t0 = time.perf_counter(); fs, _ = mlcodec.save_state(tmp, state, prev=prev, threads=th, level=level); dt = time.perf_counter() - t0
        if best_ts is None or dt < best_ts: best_ts = dt; size = fs
    best_tl = None
    for _ in range(reps):
        t0 = time.perf_counter(); g = mlcodec.load_state(tmp, prev=prev, threads=th); dt = time.perf_counter() - t0
        if best_tl is None or dt < best_tl: best_tl = dt
        if not all(k in g and asnp(g[k]).tobytes() == xb[k] for k in state): raise ValueError("decode mismatch in mlcodec module mode")
    return (100.0 * size / raw, mb(raw, best_ts), mb(raw, best_tl))
def zn_build(kind, delta, th, probe_x, probe_ref):                             # try dtype 'bfloat16' then 'float16' (ref_fmd_job zn)
    last = None
    for dt in zn_dts(kind):
        try:
            z = ZipNN(bytearray_dtype=dt, threads=th, **({"delta_compressed_type": "byte"} if delta else {}))
            z.compress(bytearray(probe_x), **({"delta_second_data": bytearray(probe_ref)} if delta else {})); return z
        except Exception as e: last = e
    raise last
def zn_tensors(items, th, reps, raw, delta):                                   # one compress/decompress per tensor; bytearrays built before the clock
    n = len(items); raws = [it[1].tobytes() for it in items]; refs = [it[3].tobytes() if it[3] is not None else None for it in items]
    zs = [zn_build(it[2], delta, th, raws[i], refs[i] if delta else b"") for i, it in enumerate(items)]
    kw = lambda i, src: {"delta_second_data": src[i]} if delta else {}; pad = [None] * n
    def build_inputs(): return [bytearray(b) for b in raws], ([bytearray(b) for b in refs] if delta else pad)   # fresh copies per repetition
    inp, refin = build_inputs(); snap = bytes(inp[0]); snapref = bytes(refin[0]) if delta and refin[0] is not None else None
    zs[0].compress(inp[0], **kw(0, refin))                                     # check by comparing whether ZipNN modifies its input
    modifies = inp[0] != snap or (snapref is not None and refin[0] != snapref); best_te = None; cs = None   # check by comparing
    for _ in range(reps):
        inp, refin = build_inputs()                                            # fresh copies per repetition; no bytearray construction inside the clock
        t0 = time.perf_counter(); out = [zs[i].compress(inp[i], **kw(i, refin)) for i in range(n)]; dt = time.perf_counter() - t0
        if best_te is None or dt < best_te: best_te = dt; cs = [bytes(c) for c in out]
    size = sum(len(c) for c in cs); best_td = None
    for _ in range(reps):
        cin = [bytearray(c) for c in cs]; rin = [bytearray(b) for b in refs] if delta else pad   # fresh copies per repetition
        t0 = time.perf_counter(); outs = [zs[i].decompress(cin[i], **kw(i, rin)) for i in range(n)]; dt = time.perf_counter() - t0
        if best_td is None or dt < best_td: best_td = dt
        if not all(bytes(o) == raws[i] for i, o in enumerate(outs)): raise ValueError("decode mismatch in ZipNN")
    return (100.0 * size / raw, mb(raw, best_te), mb(raw, best_td))
def rowline(key, mode, th, coder, r):
    STATS["rows"] += 1; return "ZN row | %s | %s | %d thr | %s | %.3f %% | enc %d | dec %d" % (key, mode, th, coder, r[0], r[1], r[2])
def emit_verdict(key, mode, th, profile, ours, zn):
    so, sz = ours[0], zn[0]; eo, ez, do, dz = ours[1], zn[1], ours[2], zn[2]
    smaller = "ours" if so < sz else ("ZipNN" if sz < so else "equal"); behind = [s for s, b in (("enc", eo < ez), ("dec", do < dz)) if b]
    encx = eo / ez if ez else float("inf"); decx = do / dz if dz else float("inf"); word = "TRADE"
    if so <= sz and eo >= ez and do >= dz: word = "WIN"
    elif sz <= so and (ez > eo or dz > do): word = "LOSS"
    line = "ZN verdict | %s | %s | %d thr | %s vs ZipNN | size %+.3f | enc x%.2f | dec x%.2f | %s" % (key, mode, th, profile, so - sz, encx, decx, word)
    if word == "TRADE": line += " | smaller=%s | behind=%s" % (smaller, "+".join(behind) if behind else "none")
    STATS[word] += 1; LOSSES.append("%s|%s|%d thr|%s" % (key, mode, th, profile)) if word == "LOSS" else None; emit(line)
def emit_verdicts(key, mode, th, profiles, rows):
    zn = rows.get("ZipNN"); [emit_verdict(key, mode, th, p, rows["mlcodec " + p], zn) for p, _ in profiles if zn is not None and rows.get("mlcodec " + p) is not None]
def safe(key, fn):                                                             # a row-level error prints ZN ERROR and that row is not reported
    try: return fn()
    except Exception as e: emit("ZN ERROR %s: %s" % (key, repr(e)[:200])); return None
def run_dataset(key, items, reps, tmp):
    raw = sum(it[1].nbytes for it in items); kinds = sorted(set(it[2] for it in items))
    emit("ZN data | %s | %d tensors | %.4f MB | %s" % (key, len(items), raw / 1e6, "+".join(kinds)))
    if not raw: return
    delta = any(it[3] is not None for it in items); profiles = [p for p in PROFILES if not (key == "d-bloom" and p[0] == "auto")]
    for th in THREADS:
        rows = {}                                                              # ---- tensors mode ----
        for pname, level in profiles:
            r = safe(key, lambda pname=pname, level=level: ml_tensors(items, th, level, reps, raw)); coder = "mlcodec " + pname
            if r is not None: emit(rowline(key, "tensors", th, coder, r)); rows[coder] = r
        zt = None
        if ZipNN is None: emit("ZN row | %s | tensors | %d thr | ZipNN | absent" % (key, th)); STATS["rows"] += 1
        else:
            zt = safe(key, lambda: zn_tensors(items, th, reps, raw, delta))
            if zt is not None: emit(rowline(key, "tensors", th, "ZipNN", zt)); rows["ZipNN"] = zt
        emit_verdicts(key, "tensors", th, profiles, rows)
        if key != "d-bloom":                                                   # ---- module mode ----
            mrows = {}
            for pname, level in profiles:
                r = safe(key, lambda pname=pname, level=level: ml_module(items, th, level, reps, raw, tmp, delta)); coder = "mlcodec " + pname
                if r is not None: emit(rowline(key, "module", th, coder, r)); mrows[coder] = r
            if ZipNN is None: emit("ZN row | %s | module | %d thr | ZipNN | absent" % (key, th)); STATS["rows"] += 1
            elif zt is not None: emit(rowline(key, "module", th, "ZipNN", zt) + " | same as tensors"); mrows["ZipNN"] = zt
            emit_verdicts(key, "module", th, profiles, mrows)
def guard(key, fn):
    if left() < 900: emit("ZN SKIP %s: time budget" % key); return
    try: fn()
    except Exception as e: emit("ZN ERROR %s: %s" % (key, repr(e)[:200]))
def key_single_st(key, repo, rev, workdir, tmp):
    p = os.path.join(workdir, key + ".safetensors")
    if not fetch(repo, rev, "model.safetensors", p): emit("ZN SKIP %s: download failed" % key); return
    try: run_dataset(key, single_items(norm_model(load_st(p))), REPS, tmp)
    finally: rm(p)
def key_delta(key, repo_t, rev_t, repo_r, rev_r, workdir, tmp, fname="model.safetensors", bin=False, cast16=False):
    ext = "bin" if bin else "safetensors"; pt = os.path.join(workdir, key + "_target." + ext); pr = os.path.join(workdir, key + "_ref." + ext)
    got = fetch(repo_t, rev_t, fname, pt); got = fetch(repo_r, rev_r, fname, pr) and got
    if not got: emit("ZN SKIP %s: download failed" % key); rm(pt); rm(pr); return
    try:
        L = torch_model if bin else load_st; t = norm_model(L(pt)); r = norm_model(L(pr))
        if cast16:                                                             # d-pythia16: .astype(np.float16) then filter same dtype/shape
            t = {k: (np.ascontiguousarray(x.astype(np.float16)), "float16") for k, (x, kd) in t.items() if kd == "float32"}
            r = {k: (np.ascontiguousarray(x.astype(np.float16)), "float16") for k, (x, kd) in r.items() if kd == "float32"}
        run_dataset(key, delta_items(t, r), REPS, tmp)
    finally: rm(pt); rm(pr)
def key_dbloom(workdir, tmp):                                                  # run LAST; only if >=5 GB free after loading
    key = "d-bloom"; repo = "bigscience/bloom-intermediate"; fname = "pytorch_model_00036-of-00072.bin"
    revs = lookup_revs(repo); tgt = revs.get(90000); ref = revs.get(80000); pt = os.path.join(workdir, key + "_target.bin"); pr = os.path.join(workdir, key + "_ref.bin")
    got = bool(tgt) and bool(ref) and fetch(repo, tgt, fname, pt) and fetch(repo, ref, fname, pr)
    if not got: emit("ZN SKIP %s: download failed" % key); rm(pt); rm(pr); return
    try:
        t = norm_model(torch_model(pt)); rm(pt); r = norm_model(torch_model(pr)); rm(pr); import psutil
        if psutil.virtual_memory().available / 1e9 < 5.0: emit("ZN SKIP %s: insufficient memory (<5 GB free)" % key); return
        run_dataset(key, delta_items(t, r), 1, tmp); emit("ZN memory | d-bloom peak memory %.2f GB" % peak_mem_gb())   # best of 1; no auto; no module
    finally: rm(pt); rm(pr)
def cast_kind(v, kind):
    if kind == "float32": return np.ascontiguousarray(v, np.float32)
    if kind == "float16": return np.ascontiguousarray(v.astype(np.float16))
    u = np.ascontiguousarray(v, np.float32).view(np.uint32); return mlcodec.as_bf16(np.ascontiguousarray(mlcodec._cast_bits(u, "float32", "bfloat16").view(np.int16).copy(), np.int16))
def smoke_models():                                                            # two synthetic models in memory; 6 tensors each; sizes 1000..3,000,000; 2 per dtype
    rng = np.random.default_rng(0); sizes = [1000, 50000, 250000, 1000000, 2000000, 3000000]; m1 = {}; m2 = {}
    for i, sz in enumerate(sizes):
        kd = KINDS[i % 3]; name = "t%d" % i; base = (rng.standard_normal(sz) * 0.1).astype(np.float32)
        m1[name] = cast_kind(base, kd); m2[name] = cast_kind(base + (0.001 * rng.standard_normal(sz)).astype(np.float32), kd)
    return m1, m2
def run_smoke(only, tmp):                                                      # no network; keys smoke-bf16/smoke-f16/smoke-f32 as singles and deltas
    m1, m2 = smoke_models()
    for kd, key in (("bfloat16", "smoke-bf16"), ("float16", "smoke-f16"), ("float32", "smoke-f32")):
        if only and key not in only: continue
        n1 = norm_model({k: v for k, v in m1.items() if kindof(v) == kd}); n2 = norm_model({k: v for k, v in m2.items() if kindof(v) == kd})
        guard(key, lambda n1=n1: run_dataset(key, single_items(n1), REPS, tmp)); guard(key, lambda n1=n1, n2=n2: run_dataset(key, delta_items(n1, n2), REPS, tmp))
def run_full(only, workdir, tmp):
    os.makedirs(workdir, exist_ok=True)
    jobs = [                                                                   # (key, fn); d-bloom appended last
        ("bf16", lambda: key_single_st("bf16", "Qwen/Qwen2.5-0.5B", "main", workdir, tmp)),
        ("f16", lambda: key_single_st("f16", "ShadyAdham0/smol-sft-test", "main", workdir, tmp)),
        ("f32", lambda: key_single_st("f32", "openai-community/gpt2", "main", workdir, tmp)),
        ("f32as16", lambda: key_single_st("f32as16", "EleutherAI/pythia-70m", "step101000", workdir, tmp)),
        ("d-bf16", lambda: key_delta("d-bf16", "HuggingFaceTB/SmolLM2-360M-Instruct", "main", "HuggingFaceTB/SmolLM2-360M", "main", workdir, tmp)),
        ("d-pythia", lambda: key_delta("d-pythia", "EleutherAI/pythia-70m", "step101000", "EleutherAI/pythia-70m", "step100000", workdir, tmp)),
        ("d-pythia16", lambda: key_delta("d-pythia16", "EleutherAI/pythia-70m", "step101000", "EleutherAI/pythia-70m", "step100000", workdir, tmp, cast16=True)),
        ("d-mberts", lambda: key_delta("d-mberts", "google/multiberts-seed_0-step_100k", "main", "google/multiberts-seed_0-step_80k", "main", workdir, tmp, fname="pytorch_model.bin", bin=True)),
    ]
    for key, fn in jobs:
        if only and key not in only: continue
        guard(key, fn)
    if (not only) or ("d-bloom" in only): guard("d-bloom", lambda: key_dbloom(workdir, tmp))
def main():
    args = sys.argv[1:]; smoke = "--smoke" in args; only = None
    if args and args[0] in ("0", "1"):                                           # runner job id: 1 = the BLOOM pair, 0 = the rest
        only = {"d-bloom"} if args[0] == "1" else {"bf16", "f16", "f32", "f32as16", "d-bf16", "d-pythia", "d-pythia16", "d-mberts"}; args = args[1:]
    for i, a in enumerate(args):
        if a == "--only" and i + 1 < len(args): only = set(x for x in args[i + 1].split(",") if x)
        elif a.startswith("--only="): only = set(x for x in a.split("=", 1)[1].split(",") if x)
    emit("ZN machine | %s | %d cores | python %s | numpy %s | mlcodec %s | zipnn %s" % (clean(cpu_model()), os.cpu_count() or 1, platform.python_version(), np.__version__, getattr(mlcodec, "__version__", "unknown"), zipnn_version()))
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else os.getcwd(); tmp = os.path.join(shm, "zn_job_%d.bin" % os.getpid())
    try:
        if smoke: run_smoke(only, tmp)
        else: run_full(only, WORK, tmp)
    finally: rm(tmp)
    emit("ZN summary | rows %d | WIN %d | TRADE %d | LOSS %d" % (STATS["rows"], STATS["WIN"], STATS["TRADE"], STATS["LOSS"]))
    emit("ZN losses | %s" % "; ".join(LOSSES))
if __name__ == "__main__": main()