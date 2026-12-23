"""What does one more fine-tuned version of a model cost when the base model is already there?
For a few base models, takes the most downloaded public full fine-tunes listed on Hugging Face (found at run time, not
hand-picked; the official Instruct version always included), and codes each against its base.
Two views of every fine-tune:
  as stored   the file as published (often float32 although the base is bfloat16), against the base widened to that type;
  as served   cast to the base's 16-bit type, the form a model server keeps on the card, against the base.
Everything is decoded again and compared bit for bit. usage: ft_density.py            (on the server)
                                                             ft_density.py --local base.safetensors ft.safetensors"""
import json, os, struct, subprocess, sys, time, urllib.request, urllib.parse, statistics
import numpy as np
import mlcodec
NP = os.cpu_count() or 1
LAD = []; LADB = []
ZipNN = None
try:
    from zipnn import ZipNN
except Exception as e: print("ZipNN not available:", repr(e)[:80])
BASES = [("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", 8), ("HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct", 8), ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", 4)]
H = "https://huggingface.co"
NPDT = {"F32": np.float32, "F16": np.uint16, "BF16": np.uint16}

def get_json(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60) as r: return json.loads(r.read())
        except Exception as e:
            err = e; time.sleep(2 + 3 * i)
    raise err

def st_size(repo):
    """(bytes of model.safetensors, gated) or (None, reason)"""
    try: info = get_json(H + "/api/models/" + repo + "?blobs=true")
    except Exception as e: return None, "no info (%s)" % repr(e)[:40]
    if info.get("gated") not in (False, None): return None, "gated"
    files = {s.get("rfilename"): s.get("size") for s in info.get("siblings", [])}
    if "model.safetensors" not in files: return None, "no single model.safetensors"
    return files["model.safetensors"], None

def fetch(repo, path):
    return subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", path, H + "/" + repo + "/resolve/main/model.safetensors"]).returncode == 0

def open_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    mm = np.memmap(path, np.uint8, "r"); out = {}
    for k, v in h.items():
        if k == "__metadata__" or v["dtype"] not in NPDT: continue
        a, b = v["data_offsets"]
        if b > a: out[k] = (v["dtype"], tuple(v["shape"]), mm[8 + n + a:8 + n + b])
    return out

def arr(t):
    dt, shape, buf = t; return np.frombuffer(buf, NPDT[dt]).reshape(-1)
def widen_bf(u16): return (u16.astype(np.uint32) << 16).view(np.float32)
def to_bf(f32):
    u = f32.view(np.uint32).astype(np.uint64); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)       # round to nearest, ties to even
def to_16(f32, kind): return to_bf(f32) if kind == "BF16" else f32.astype(np.float16).view(np.uint16)
def widen(u16, kind): return widen_bf(u16) if kind == "BF16" else u16.view(np.float16).astype(np.float32)

def code(jobs, level=0):
    """jobs: list of (array, W, ref or None). Returns coded bytes, decode seconds (or None); checks the round trip."""
    jobs = [(np.ascontiguousarray(a), w, None if r is None else np.ascontiguousarray(r)) for a, w, r in jobs]
    pay = [bytes(p) for p in mlcodec._encode_stream(jobs, NP, level)]
    outs = [np.empty(a.shape, a.dtype) for a, _, _ in jobs]; t0 = time.perf_counter()
    list(mlcodec._decode_stream([(np.frombuffer(p, np.uint8), o, r) for p, o, (a, w, r) in zip(pay, outs, jobs)], NP)); td = time.perf_counter() - t0
    assert all(o.tobytes() == a.tobytes() for o, (a, _, _) in zip(outs, jobs)), "round trip failed"
    return sum(len(p) for p in pay), td

def zipnn_16(pairs):
    """ZipNN on 16-bit data: (alone bytes, delta bytes) over the tensors"""
    if ZipNN is None: return None
    try:
        za, zd = ZipNN(bytearray_dtype="float16", threads=NP), ZipNN(bytearray_dtype="float16", threads=NP, delta_compressed_type="byte"); sa = sd = 0
        for a, r in pairs:
            sa += len(za.compress(bytearray(a.tobytes())))
            sd += len(zd.compress(bytearray(a.tobytes()), delta_second_data=bytearray(r.tobytes()))) if r is not None else len(za.compress(bytearray(a.tobytes())))
        return sa, sd
    except Exception as e:
        print("      ZipNN failed: %r" % (repr(e)[:80],)); return None

def measure(name, base, ft, with_zipnn):
    """base, ft: dicts from open_st. Prints one block; returns served-view cost as a share of the 16-bit size."""
    kind = next(iter(base.values()))[0]; serve = kind if kind in ("BF16", "F16") else "BF16"
    stored_raw = stored_alone = stored_delta = 0; srv_jobs_a = []; srv_jobs_d = []; st_jobs_a = []; st_jobs_d = []; pairs = []
    same = total = newt = 0; exact16 = n32 = 0; crossed = 0; st = [0, 0, 0, 0, 0, 0]; PB = [0.0, np.zeros(6)]
    for k, t in ft.items():
        a = arr(t); total += a.size; b = base.get(k)
        if b is not None and b[1] != t[1]: b = None                       # resized (new tokens): no reference for this tensor
        if b is None: newt += a.size
        bk = b[0] if b is not None else None; rb = arr(b) if b is not None else None
        # as stored
        if t[0] == "F32":
            ref = None if b is None else (rb if bk == "F32" else widen(rb, bk)); st_jobs_a.append((a, 32, None)); st_jobs_d.append((a, 32, ref))
            s16 = to_16(a, serve); n32 += a.size; exact16 += int((widen(s16, serve).view(np.uint32) == a.view(np.uint32)).sum())
        else:
            NAME = {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}
            ref = None if b is None else (rb if bk == t[0] else mlcodec._cast_bits(np.ascontiguousarray(rb).view(np.uint32 if bk == "F32" else np.uint16), NAME[bk], NAME[t[0]]))   # the package converts a reference of another float type
            if b is not None and bk != t[0]: crossed += a.size
            st_jobs_a.append((a, 16, None)); st_jobs_d.append((a, 16, ref)); s16 = a if t[0] == serve else to_16(widen(a, t[0]), serve)
        # as served: both in the base's 16-bit type
        r16 = None if b is None else (rb if bk == serve else to_16(rb if bk == "F32" else widen(rb, bk), serve))
        srv_jobs_a.append((s16, 16, None)); srv_jobs_d.append((s16, 16, r16)); pairs.append((s16, r16))
        if r16 is not None:                                              # steps between version and base, as ordered integers (what a card would add to the base)
            oa = (s16 ^ np.where(s16 >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.int32); ob = (r16 ^ np.where(r16 >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.int32)
            ad = np.abs((oa - ob).astype(np.int16).astype(np.int32)); st[0] += int((ad == 0).sum()); st[1] += int((ad <= 7).sum()); st[2] += int((ad <= 127).sum()); st[3] += ad.size; st[5] += int((ad <= 1).sum())
            # the same ladder with the first width chosen per block of 4096 values: 0 bits (block unchanged), 1 (changed or not), 2, 4, 8 or 16;
            # 17 bytes of header per block (a width byte and where its four streams start, so that blocks unpack independently)
            BL = 4096; nb = (ad.size + BL - 1) // BL; edges = np.arange(0, ad.size, BL); m = np.diff(np.append(edges, ad.size)).astype(np.float64)
            c0 = np.add.reduceat((ad > 0).astype(np.int32), edges).astype(np.float64); g1 = np.add.reduceat((ad > 1).astype(np.int32), edges).astype(np.float64)
            g7 = np.add.reduceat((ad > 7).astype(np.int32), edges).astype(np.float64); g127 = np.add.reduceat((ad > 127).astype(np.int32), edges).astype(np.float64)
            tail = g7 + 2 * g127
            opts = np.stack((np.where(c0 == 0, 0.0, 1e18), m / 8 + c0 / 4 + g1 / 2 + tail, m / 4 + g1 / 2 + tail, m / 2 + tail, m + 2 * g127, 2 * m))
            pick = opts.argmin(0); PB[0] += float(opts.min(0).sum()) + 17.0 * nb; PB[1] += np.bincount(pick, weights=m, minlength=6)
        else: st[4] += a.size
        if r16 is not None and s16.tobytes() == r16.tobytes(): same += a.size
    stored_raw = sum(a.nbytes for a, _, _ in st_jobs_a); srv_raw = sum(a.nbytes for a, _, _ in srv_jobs_a)
    sa, _ = code(st_jobs_a); sd, _ = code(st_jobs_d); va, _ = code(srv_jobs_a); vd, td = code(srv_jobs_d); vd1, td1 = code(srv_jobs_d, 1)
    ftk = sorted({t[0] for t in ft.values()})
    print("  %s" % name)
    print("      %.0f M values, stored as %s (%.0f MB)%s; new or resized tensors %.1f%%, identical to the base after casting %.1f%%%s" % (
        total / 1e6, "+".join(ftk), stored_raw / 1e6, "; float32 values that are exact %s numbers: %.1f%%" % (serve, 100.0 * exact16 / n32) if n32 else "", 100.0 * newt / total, 100.0 * same / total,
        "; %.1f%% coded against a base tensor of another 16-bit type" % (100.0 * crossed / total) if crossed else ""))
    print("      as stored:  alone %6.2f%%   against the base %6.2f%%   of its own %.0f MB  -> %.0f MB" % (100.0 * sa / stored_raw, 100.0 * sd / stored_raw, stored_raw / 1e6, sd / 1e6))
    line = "      as served (%s, %.0f MB): alone %6.2f%%   against the base: fast %6.2f%% -> %.0f MB, decoded in %.2f s (%.0f MB/s); compact %6.2f%%, decoded in %.2f s (%.0f MB/s); %d threads" % (
        serve, srv_raw / 1e6, 100.0 * va / srv_raw, 100.0 * vd / srv_raw, vd / 1e6, td, srv_raw / 1e6 / td, 100.0 * vd1 / srv_raw, td1, srv_raw / 1e6 / td1, NP)
    if st[3]:
        n = st[3]; g1 = n - st[5]; g7 = n - st[1]; g127 = n - st[2]
        lad = {"2-4-8-16": n / 4 + g1 / 2 + g7 + 2 * g127, "4-8-16": n / 2 + g7 + 2 * g127, "8-16": n + 2 * g127, "16": 2 * n}
        best = min(lad, key=lad.get); fixed = lad[best] + st[4] * 2
        print("      on a card without a decoder, ladder of fixed-width streams, exceptions taken in order: unchanged %.1f%%, within 1 step %.1f%%, within 7 %.1f%%, within 127 %.1f%% -> ladder %s = %.1f%% of a full copy" % (
            100.0 * st[0] / n, 100.0 * st[5] / n, 100.0 * st[1] / n, 100.0 * st[2] / n, best, 100.0 * fixed / srv_raw))
        LAD.append(fixed / srv_raw); pbc = PB[0] + st[4] * 2; LADB.append(pbc / srv_raw)
        print("      the same with the first width chosen per block of 4096 values (0 / 1 / 2 / 4 / 8 / 16 bits, 17 bytes of header per block): %.1f%% of a full copy; share of values in blocks starting at 0 bits %.1f%%, 1 bit %.1f%%, 2 bits %.1f%%, 4 bits %.1f%%, 8 bits %.1f%%, 16 bits %.1f%%" % (
            (100.0 * pbc / srv_raw,) + tuple(100.0 * x / n for x in PB[1])))
    if with_zipnn:
        z = zipnn_16(pairs)
        if z: line += "   | ZipNN alone %6.2f%%, against the base %6.2f%%" % (100.0 * z[0] / srv_raw, 100.0 * z[1] / srv_raw)
    print(line, flush=True)
    return vd / srv_raw, va / srv_raw, same / total

if len(sys.argv) > 3 and sys.argv[1] == "--local":
    measure("local pair", open_st(sys.argv[2]), open_st(sys.argv[3]), True); sys.exit(0)

print("machine: %d threads" % NP); allres = []
for base_id, official, limit in BASES:
    bsize, why = st_size(base_id)
    if bsize is None: print("\nbase %s skipped: %s" % (base_id, why)); continue
    try:
        lst = get_json(H + "/api/models?filter=" + urllib.parse.quote("base_model:finetune:" + base_id, safe="") + "&sort=downloads&direction=-1&limit=60")
        found = [m.get("id") or m.get("modelId") for m in lst]
    except Exception as e:
        found = []; print("listing failed for %s: %r" % (base_id, repr(e)[:60]))
    cands = [official] + [m for m in found if m and m != official and m != base_id]
    print("\n######## base %s (%.0f MB); %d fine-tunes listed, taking up to %d by downloads ########" % (base_id, bsize / 1e6, len(found), limit), flush=True)
    if not fetch(base_id, "base.st"): print("  base download failed"); continue
    base = open_st("base.st"); done = 0; res = []
    for repo in cands:
        if done >= limit: break
        size, why = st_size(repo)
        if size is None or not 0.45 * bsize <= size <= 2.3 * bsize:
            print("  %s: skipped (%s)" % (repo, why or "file is %.0f MB" % (size / 1e6))); continue
        if not fetch(repo, "ft.st"): print("  %s: download failed" % repo); continue
        try:
            ft = open_st("ft.st"); r = measure(repo, base, ft, done < 3); res.append(r); done += 1; del ft
        except Exception as e: print("  %s: failed %r" % (repo, repr(e)[:100]))
        try: os.remove("ft.st")
        except OSError: pass
    del base
    try: os.remove("base.st")
    except OSError: pass
    if res:
        d = sorted(x[0] for x in res)
        print("  == %s: %d fine-tunes; cost of one more version as served, share of its 16-bit size: median %.1f%%, best %.1f%%, worst %.1f%%; alone median %.1f%%" % (
            base_id, len(res), 100 * statistics.median(d), 100 * d[0], 100 * d[-1], 100 * statistics.median(x[1] for x in res)), flush=True)
        allres += res
if allres:
    d = sorted(x[0] for x in allres)
    print("\nALL %d fine-tunes: one more version against its base, as served: median %.1f%% of the 16-bit size (quartiles %.1f%% .. %.1f%%); stored alone it is %.1f%% (median)" % (
        len(d), 100 * statistics.median(d), 100 * d[len(d) // 4], 100 * d[(3 * len(d)) // 4], 100 * statistics.median(x[1] for x in allres)))
    if LAD: print("on a card without a decoder, the fine-tunes that share tensors with their base (%d): one ladder per model, median %.1f%% of a full copy; first width per block of 4096 values, median %.1f%%" % (len(LAD), 100 * float(np.median(LAD)), 100 * float(np.median(LADB))))
print("for scale: a GPU decompressor that codes each model alone keeps it at about 65-70% of the 16-bit size")
