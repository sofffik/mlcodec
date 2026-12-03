"""Census: of the most-downloaded GGUF repositories, how many files are an exact derivation of the float weights
their card names - build environment NOT recorded anywhere, found by search (PREDICTION_census.md).
For every repository of census_repos.json with index % JOBS == job: one Q4_K_M-class file and one codebook-type file;
for each, up to 8 quantised tensors; for each tensor whole rows from its middle (about 2^18 weights) are fetched by
range requests from the quant file and from the upstream safetensors, and every block is re-derived under every build
class (derive_exact.py). Also: does the file's chat template equal the upstream one?
A SAMPLE IS NOT A VERDICT: it finds files that cannot be exact derivations and counts those that may be.
No token is used: a gated upstream is recorded as gated. Nothing is written to the Hub.
usage: census_job.py <job> [jobs=8] [only this repository]"""
import collections, difflib, json, mmap, os, re, sys, time, traceback
import numpy as np, requests
from huggingface_hub import hf_hub_download, hf_hub_url
import xscore_job as X
import xscore2_job as X2
from mlcodec import gguf_repo as G, _ggufq as C, imatrix as IMX
from derive_exact import exact_blocks, tie_pass
TIE = float(os.environ.get("CENSUS_TIE", "0.8"))          # run the tie pass on tensors at least this exact (1.1 = never)

NET = [0]; T0 = time.time(); LIMIT = float(os.environ.get("CENSUS_HOURS", "4.6")) * 3600
CAP = 300 << 20                                                      # no single request above 300 MB
MAXT = int(os.environ.get("CENSUS_TENSORS", "8")); WEIGHTS = int(os.environ.get("CENSUS_WEIGHTS", str(1 << 18)))


def fetch(repo, fn, a, b, f):
    """bytes [a, b) of a Hub file into f at the same offset; retried when the Hub throttles; False when refused.
    The answer is streamed and never read past b - a bytes: a server that ignores the range cannot fill the memory."""
    if b - a > CAP: return False
    for k in range(4):
        try:
            with X.S.get(hf_hub_url(repo, fn), headers={"Range": "bytes=%d-%d" % (a, b - 1)}, timeout=180, allow_redirects=True, stream=True) as r:
                if r.status_code in (401, 403, 404, 416): return False
                if r.status_code == 200 and a > 0: return False             # the range was ignored
                if r.status_code in (200, 206):
                    got = bytearray()
                    for chunk in r.iter_content(1 << 20):
                        got += chunk
                        if len(got) >= b - a: break
                    if len(got) >= min(b - a, 1):
                        f.seek(a); f.write(bytes(got[:b - a])); NET[0] += b - a; return True
        except requests.RequestException: pass
        time.sleep(8 * (k + 1))
    return False


X.fetch = fetch                                                      # Remote and RemoteST call the module's name


def info_of(repo):
    for k in range(4):
        try: return X.api.model_info(repo, files_metadata=True)
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", 0)
            if code in (401, 403, 404): return None
            time.sleep(8 * (k + 1))
    return None


def named(fn, pat): return re.search(r"(?i)(^|[-._/])%s([-._]|$)" % re.escape(pat), fn) is not None


def pick(files):
    """the files to check: one K-type file (Q4_K_M first) and one codebook-type file, single-file quants before shards"""
    quants = [(fn, sz) for fn, sz in files if "mmproj" not in fn.lower() and "imatrix" not in fn.lower() and sz > 0]
    single = [x for x in quants if not re.search(r"-\d{5}-of-\d{5}", x[0])]
    def first(pats, pool):
        for p in pats:
            for fn, sz in pool:
                if named(fn, p): return fn, sz
        return None
    K = ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q4_K", "Q5_K_S", "Q6_K", "Q4_0", "Q3_K_M", "Q8_0"]; Q = ["IQ3_XXS", "IQ3_M", "IQ2_M", "IQ3_XS", "IQ3_S", "IQ2_XS", "IQ2_S", "IQ4_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"]
    k = first(K, single); q = first(Q, single); out = [x for x in (k, q) if x]
    if not out:
        rest = [x for x in single if not any(named(x[0], p) for p in ("F16", "F32", "BF16", "FP16"))] or [x for x in quants if re.search(r"-0000[12]-of-", x[0])]
        if rest: out = [min(rest, key=lambda x: x[1])]
    return out


def upstream(info):
    """(repository, its safetensors files, notes): the card's base models, followed up to three steps"""
    notes = []; seen = []; queue = X2.bases_of(info)[:4]
    if os.environ.get("CENSUS_UPSTREAM"): queue = [os.environ["CENSUS_UPSTREAM"]]      # negative control: the wrong weights on purpose
    for depth in range(3):
        nxt = []
        for b in queue:
            if b in seen: continue
            seen.append(b); bi = info_of(b)
            if bi is None: notes.append("%s not reachable" % b); continue
            if getattr(bi, "gated", False): notes.append("%s gated" % b); continue
            st = [(s.rfilename, s.size or 0) for s in bi.siblings if s.rfilename.endswith(".safetensors") and (s.size or 0) > 0]
            top = [x for x in st if "/" not in x[0]]; st = top or st
            if st and len(st) <= 120: return b, st, notes
            notes.append("%s has no safetensors" % b); nxt += X2.bases_of(bi)[:3]
        queue = nxt
        if not queue: break
    return None, None, notes


def matrix_of(repo, info):
    """({tensor: importance}, file name) from the repository's own matrix file (a bartowski twin for lmstudio-community)"""
    tries = [(repo, info)]
    if repo.split("/")[0] in ("lmstudio-community",): tries.append(("bartowski/" + repo.split("/")[1], None))
    for r, inf in tries:
        inf = inf or info_of(r)
        if inf is None: continue
        for s in inf.siblings:
            fn = s.rfilename
            if re.search(r"(?i)imatrix", fn) and re.search(r"(?i)\.(dat|imatrix|gguf|gguf_file)$", fn) and 0 < (s.size or 0) < 150e6 and not re.search(r"(?i)[-._](I?Q\d|F16|BF16|F32)", fn):
                try:
                    p = hf_hub_download(r, fn, local_dir=os.path.join(X.WORK, "imx")); NET[0] += s.size
                    with open(p, "rb") as f: m = IMX.parse(f.read())
                    os.remove(p)
                    if m: return m, "%s/%s" % (r, fn)
                except Exception: pass
    return None, None


def kv_of(path, limit):
    """a few header strings of a GGUF file, read from the first `limit` bytes that were fetched (no library, bounded)"""
    import struct
    want = ("tokenizer.chat_template", "general.architecture", "quantize.imatrix.file", "general.quantized_by"); out = {}
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                if mm[:4] != b"GGUF": return out
                nkv = struct.unpack_from("<Q", mm, 16)[0]; o = 24
                if nkv > 1 << 20: return out
                def string(o):
                    n = struct.unpack_from("<Q", mm, o)[0]
                    if n > limit or o + 8 + n > limit: raise ValueError
                    return o + 8, n
                for _ in range(nkv):
                    o, n = string(o); key = bytes(mm[o:o + n]).decode("utf-8", "replace"); o += n
                    vt = struct.unpack_from("<I", mm, o)[0]; o += 4
                    if vt == 8:
                        o, n = string(o)
                        if key in want: out[key] = bytes(mm[o:o + n]).decode("utf-8", "replace")
                        o += n
                    elif vt == 9:
                        et, cnt = struct.unpack_from("<IQ", mm, o); o += 12
                        if cnt > 1 << 26: raise ValueError
                        if et in SZ: o += SZ[et] * cnt
                        elif et == 8:
                            for _i in range(cnt):
                                o, n = string(o); o += n
                        else: raise ValueError
                    elif vt in SZ: o += SZ[vt]
                    else: raise ValueError
                    if o > limit: raise ValueError
            finally: mm.close()
    except Exception as e: out["error"] = type(e).__name__
    return out


def template_of(up):
    """the chat templates the upstream repository publishes"""
    out = []
    for fn in ("chat_template.jinja", "tokenizer_config.json", "chat_template.json"):
        try:
            p = hf_hub_download(up, fn, local_dir=os.path.join(X.WORK, "tok")); s = open(p, encoding="utf-8", errors="replace").read(); os.remove(p)
        except Exception: continue
        if fn.endswith(".jinja"): out.append(s); continue
        try: j = json.loads(s).get("chat_template")
        except Exception: continue
        if isinstance(j, str): out.append(j)
        elif isinstance(j, list): out += [d.get("template") for d in j if isinstance(d, dict) and isinstance(d.get("template"), str)]
    return out


def template_verdict(tg, tus):
    if tg is None: return "file has none"
    if not tus: return "upstream has none"
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    if any(tg == t for t in tus): return "equal"
    if any(norm(tg) == norm(t) for t in tus): return "equal but for white space"
    r = max(difflib.SequenceMatcher(None, norm(tg)[:12000], norm(t)[:12000], autojunk=False).quick_ratio() for t in tus)
    return "differs (similarity %.2f, %d against %d characters)" % (r, len(tg), max(len(t) for t in tus))


def choose(tl):
    """up to MAXT quantised matrices of a file: the types that hold most of its bytes, the largest tensors of each"""
    by = collections.defaultdict(list)
    for t in tl:
        name, ty, n, off, nb, ne0 = t[:6]
        if ty in G.FLOAT or ty in G.INTERLEAVED or not (ty in C.CBX or C.supported(ty)) or ty not in G.BLOCK: continue
        wpb = G.BLOCK[ty][1]
        if ne0 <= 0 or n % ne0 or ne0 % wpb or n // ne0 < 2: continue
        by[ty].append(t)
    order = sorted(by, key=lambda ty: -sum(t[4] for t in by[ty])); out = []; per = max(1, MAXT // max(1, min(len(order), 3)))
    for ty in order[:3]:
        ts = sorted(by[ty], key=lambda t: -t[4]); step = max(1, len(ts) // per); out += ts[::step][:per]
    share = {ty: sum(t[4] for t in by[ty]) for ty in by}
    return out[:MAXT], share


def pair(F, mm, t, st):
    """the upstream tensor t was made from: same element count, best on a small sample (the same layer number first)"""
    name, ty, n, off, nb = t[:5]; bsz, wpb = G.BLOCK[ty][0], G.BLOCK[ty][1]; cands = st.bycount.get(n) or []
    if not cands: return None, "no upstream tensor with %d elements" % n
    num = re.findall(r"\d+", name)[:1]; first = [c for c in cands if re.findall(r"\d+", c[1][0])[:1] == num]; rest = [c for c in cands if c not in first]
    nblk = nb // bsz; mp = min(nblk, max(16, (1 << 14) // wpb)); ip = (nblk - mp) // 2
    if not F.need(off + ip * bsz, off + (ip + mp) * bsz): return None, "the quant file refused a range"
    for group in (first[:16], rest[:16]):
        live = []
        for p, ct in group:
            a, b = X.span(ct, ip * wpb, (ip + mp) * wpb)
            if st.need(p, a, b): live.append((p, ct))
        maps = []
        for p, ct in live:
            cf = open(p["path"], "rb"); maps.append((mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ), cf, p, ct))
        try: r = G._pair(C, mm, tuple(t[:5]), [(cm, p["path"], ct) for cm, cf, p, ct in maps], None)
        finally:
            for cm, cf, p, ct in maps: cm.close(); cf.close()
        if r is not None: return next((p, ct) for cm, cf, p, ct in maps if p["path"] == r[0] and ct[3] == r[1][3]), None
    return None, "no upstream tensor predicts 30 %% of its codes (%d candidates)" % len(cands)


def check_file(repo, fn, size, st, imx):
    """-> record of one quant file"""
    rec = {"file": fn, "GB": round(size / 1e9, 2), "tensors": []}
    F = X.Remote(repo, fn, size)
    try:
        if F.tl is None: rec["status"] = "header not readable"; return rec
        kv = kv_of(F.path, F.got); rec["arch"] = kv.get("general.architecture"); rec["imatrix_named_in_file"] = os.path.basename(kv["quantize.imatrix.file"]) if kv.get("quantize.imatrix.file") else None
        rec["_template"] = kv.get("tokenizer.chat_template")
        pickd, share = choose(F.tl); tot = sum(t[4] for t in F.tl) or 1
        rec["bytes_after_last_tensor"] = int(size - max(t[3] + t[4] for t in F.tl)) if F.tl else None      # more than the alignment = something that is no tensor
        rec["types"] = {ty: round(100.0 * b / tot, 1) for ty, b in sorted(share.items(), key=lambda kv: -kv[1])}
        if not pickd: rec["status"] = "no quantised matrix of a known type"; return rec
        if st is None: rec["status"] = "no upstream"; return rec
        build = collections.Counter(); nblocks = 0; free = 0; ties_f = 0; tam_f = [0, 0]
        for t in pickd:
            name, ty, n, off, nb, ne0 = t[:6]; bsz, wpb = G.BLOCK[ty][0], G.BLOCK[ty][1]; one = {"name": name, "type": ty}
            with open(F.path, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                try: got, why = pair(F, mm, t, st)
                finally: mm.close()
            if got is None: one["status"] = why; rec["tensors"].append(one); continue
            p, ct = got; rows = n // ne0; nrow = max(1, min(rows, WEIGHTS // ne0)); r0 = (rows - nrow) // 2; w0 = r0 * ne0; w1 = (r0 + nrow) * ne0; i0 = w0 // wpb; m = (w1 - w0) // wpb
            a, b = X.span(ct, w0, w1)
            if not (F.need(off + i0 * bsz, off + (i0 + m) * bsz) and st.need(p, a, b)): one["status"] = "a range was refused"; rec["tensors"].append(one); continue
            with open(F.path, "rb") as f, open(p["path"], "rb") as cf:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); cm = mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    act = np.frombuffer(mm, np.uint8, m * bsz, off + i0 * bsz).reshape(-1, bsz).copy(); xx = G._ref_values(cm, ct, w0, w1).astype(np.float32).copy()
                finally: mm.close(); cm.close()
            x = xx.reshape(-1, wpb); qv = imx.get(name) if imx else None
            q = np.ascontiguousarray(np.tile(qv.astype(np.float32), nrow).reshape(-1, wpb)) if qv is not None and qv.size == ne0 else None
            res = exact_blocks(ty, x, act, q, [(ne0, xx, m)])
            if not res: one["status"] = "no derivation built for this type"; rec["tensors"].append(one); continue
            lab, key, ok = max(res, key=lambda r: int(r[2].sum())); hs = {k2[1] for l2, k2, o2 in res}
            for fz2 in C.FZ_TRY:                                     # blocks exact under each build: a result with no build of its own counts for all;
                for h2 in (0, 1):                                    # a tensor whose values pass fp16 unchanged counts for both readings
                    hh = h2 if h2 in hs else 0
                    build[(fz2, h2)] += max([int(o2.sum()) for l2, k2, o2 in res if k2[1] == hh and k2[0] in (None, fz2)] or [0])
            nblocks += m; free += int(ok.sum())
            if TIE <= ok.mean() < 1.0:
                tie, tacc, tn = tie_pass(ty, x, act, q, [(ne0, xx, m)], key, ok); one.update(tie=int(tie.sum()), tamper_accepted=tacc, tamper_tried=tn)
                ties_f += int(tie.sum()); tam_f[0] += tacc; tam_f[1] += tn
            one.update(status="checked", upstream=ct[0], upstream_type=ct[1], blocks=m, exact=int(ok.sum()), cls=lab, matrix=q is not None); rec["tensors"].append(one)
        rec["blocks"] = nblocks; rec["exact_free"] = free; rec["tie"] = ties_f; rec["tamper_accepted"] = tam_f[0]; rec["tamper_tried"] = tam_f[1]
        if nblocks:
            k, v = build.most_common(1)[0]; rec["exact_one_build"] = v; rec["build"] = "%x%s" % (k[0], " via fp16" if k[1] else "")
            allp = all(t.get("status") == "checked" for t in rec["tensors"])
            sh = v / nblocks
            rec["status"] = ("exact on the sample" if sh == 1.0 and allp else "exact on the paired tensors, some tensors not paired" if sh == 1.0 else
                             "near (>= 99.9 %)" if sh >= 0.999 else "partly (>= 90 %)" if sh >= 0.9 else "not derived (< 90 %)")
        else: rec["status"] = "no tensor paired with the upstream"
        return rec
    finally: F.close()


def main(job, jobs, only=None):
    try:
        import resource; resource.setrlimit(resource.RLIMIT_DATA, (9 << 30, 9 << 30))      # a runaway allocation raises MemoryError here instead of killing the runner
    except Exception: pass
    L = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "census_repos.json")))["repos"]
    todo = [(i, r) for i, r in enumerate(L) if (only and r["repo"] == only) or (not only and i % jobs == job)]
    if only and not todo: todo = [(-1, {"repo": only, "downloads": 0})]                   # a control repository outside the sample
    out = open("census_results_%d.jsonl" % job, "a"); stat = collections.Counter()
    print("CE job %d of %d: %d repositories | samples of %d weights, up to %d tensors a file" % (job, jobs, len(todo), WEIGHTS, MAXT), flush=True)
    for i, r in todo:
        repo = r["repo"]; rec = {"rank": i, "repo": repo, "downloads": r["downloads"], "files": []}; t0 = time.time(); n0 = NET[0]
        if time.time() - T0 > LIMIT: rec["status"] = "not reached (time)"; out.write(json.dumps(rec) + "\n"); stat["not reached"] += 1; continue
        out.write(json.dumps(dict(rec, status="started, not finished")) + "\n"); out.flush()      # the last record of a repository counts
        try:
            info = info_of(repo)
            if info is None: rec["status"] = "repository not reachable"
            else:
                files = [(s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.lower().endswith(".gguf")]; chosen = pick(files)
                up, stf, notes = upstream(info); rec["upstream"] = up; rec["notes"] = notes[:4]
                st = X2.RemoteST(up, stf) if up else None
                if st is not None and (not st.ok or not st.parts): st.close(); st = None; rec["notes"].append("upstream safetensors headers not readable")
                imx, imn = matrix_of(repo, info); rec["matrix"] = imn; tus = template_of(up) if up else []
                try:
                    for fn, size in chosen:
                        fr = check_file(repo, fn, size, st, imx); tg = fr.pop("_template", None); fr["template"] = template_verdict(tg, tus); rec["files"].append(fr)
                finally:
                    if st is not None: st.close()
                rec["status"] = "no gguf file chosen" if not chosen else "done"
        except (Exception, MemoryError) as e:
            rec["status"] = "error: %s %s" % (type(e).__name__, str(e)[:120]); rec["trace"] = traceback.format_exc()[-600:]
        rec["seconds"] = round(time.time() - t0, 1); rec["MB"] = round((NET[0] - n0) / 1e6, 1); out.write(json.dumps(rec) + "\n"); out.flush()
        for fr in rec["files"] or [{"status": rec.get("status"), "file": "-"}]:
            stat[fr.get("status")] += 1
            print("CE %3d %-58s %-44s %s | exact %s of %s blocks (one build %s), %d tensors | template %s | after the last tensor %s bytes | upstream %s%s | matrix %s | %.0f s, %.0f MB"
                  % (i, repo[:58], os.path.basename(fr.get("file", "-"))[:44], fr.get("status"), fr.get("exact_free", "-"), fr.get("blocks", "-"), fr.get("exact_one_build", "-"),
                     len(fr.get("tensors", [])), fr.get("template", "-"), fr.get("bytes_after_last_tensor", "-"), rec.get("upstream"), (" (" + "; ".join(rec.get("notes") or []) + ")") if rec.get("notes") else "",
                     "yes" if rec.get("matrix") else "no", rec["seconds"], rec["MB"]), flush=True)
    print("CE job %d done in %.0f min, %.1f GB fetched | %s" % (job, (time.time() - T0) / 60, NET[0] / 1e9, dict(stat)), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8, sys.argv[3] if len(sys.argv) > 3 else None)
