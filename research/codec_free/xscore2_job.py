"""Second pass of the reference search for repositories with no float file. PREDICTION_xscore.md (second part).
Changes against xscore_job.py, each for a measured failure of the first pass:
 - discovery goes TWO steps through the model tree (base -> its fine-tunes and variants -> their quantisations) and
   ranks the candidates by name similarity to the target before scoring. The first pass never reached the right
   reference for HauhauCS (best score 0.14; a reference with score 1.0 exists).
 - the model's ORIGINAL safetensors weights (the card's base_model chain) are candidates too, scored remotely:
   tensors paired by element count and a sample, as in mlcodec.gguf_repo._pair.
 - a reference whose file name equals the target's is renamed locally (the first pass stopped on HyperCLOVAX).
 - the full measurement is taken whenever the disk allows it (target x 2 + reference + 4 GB), not under fixed caps.
usage: xscore2_job.py <case index>"""
import json, mmap, os, re, shutil, struct, sys, time
import numpy as np
from huggingface_hub import hf_hub_download
import xscore_job as X
from mlcodec import gguf_repo as G, _ggufq as GQ

CASES = X.CASES + ["DeepBeepMeep/MiniMax-H3", "leejet/MiniMax-H3-GGUF", "jimmy31chen/RVN-Qwen3.8-Flash-Next-Abliterated-Uncensored-IQ3_S-Strata"]
MAXC = int(os.environ.get("MAXC", "24")); api = X.api


def tri(s):
    s = re.sub(r"[^a-z0-9]", "", s.lower()); return {s[i:i + 3] for i in range(len(s) - 2)}


def sim(a, b):
    x, y = tri(a.split("/")[-1]), tri(b.split("/")[-1]); return len(x & y) / max(1, len(x | y))


def bases_of(info):
    out = []; cd = getattr(info, "card_data", None); b = getattr(cd, "base_model", None) if cd else None
    for x in ([b] if isinstance(b, str) else (b or [])): out.append(x)
    for t in info.tags or []:
        if t.startswith("base_model:"):
            x = t.split(":")[-1] if t.count(":") == 1 else t.split(":", 2)[2]
            if "/" in x and x not in out: out.append(x)
    return out


def discover(repo, info):
    """[(candidate repository, how it was found, name similarity)], most similar name first; and the base repositories"""
    found = {}

    def add(r, why):
        if r and r != repo and r not in found: found[r] = why
    if repo.endswith("-i1-GGUF"): add(repo[:-len("-i1-GGUF")] + "-GGUF", "name rule: static sibling of an imatrix repository")
    bases = bases_of(info); up = []
    for b in bases[:3]:
        add(b, "the base model itself")
        try: up += [x for x in bases_of(api.model_info(b)) if x not in bases and x not in up]
        except Exception: pass
    roots = (bases + up)[:5]; kids = []
    for b in roots:
        for rel in ("quantized", "finetune", "merge", "adapter"):
            try:
                for m in api.list_models(filter="base_model:%s:%s" % (rel, b), sort="downloads", limit=30):
                    add(m.id, "%s of %s" % (rel, b))
                    if rel != "quantized": kids.append(m.id)
            except Exception: pass
    for k in sorted(dict.fromkeys(kids), key=lambda r: -sim(r, repo))[:12]:          # second step: quantisations of the nearest variants
        try:
            for m in api.list_models(filter="base_model:quantized:%s" % k, sort="downloads", limit=8): add(m.id, "quantisation of %s (a variant of the base)" % k)
        except Exception: pass
    stems = [re.sub(r"(?i)[-_.]?(i1-)?gguf$", "", x.split("/")[-1]) for x in [repo] + bases[:2]]
    for st in dict.fromkeys(stems):
        words = [w for w in re.split(r"[-_]", st) if w][:4]; qs = [" ".join(words), " ".join(words[:3]), " ".join(words[:2])]
        qs += [re.sub(r"([A-Za-z])(\d)", r"\1-\2", q) for q in qs]                         # "Gemma4" is written "gemma-4" elsewhere
        for q in dict.fromkeys(qs):
            if len(q) < 5: continue
            try:
                for m in api.list_models(search=q, filter="gguf", sort="downloads", limit=12): add(m.id, "name search '%s'" % q)
            except Exception: pass
    ranked = sorted(((r, w, sim(r, repo)) for r, w in found.items()), key=lambda x: -x[2])
    return ranked, roots


class RemoteST:
    """the safetensors files of a repository as sparse local files: headers fetched at once, tensor data on request"""
    def __init__(s, repo, files):
        s.repo = repo; s.parts = []; s.bytes = 0; s.ok = True; os.makedirs(X.SP, exist_ok=True)
        for fn, size in files:
            path = os.path.join(X.SP, re.sub(r"[^A-Za-z0-9_.-]", "_", repo + "__" + fn))
            if not path.endswith(".safetensors"): path += ".safetensors"
            with open(path, "wb") as f: f.truncate(size)
            f = open(path, "r+b")
            if not X.fetch(repo, fn, 0, 8, f): s.ok = False; f.close(); os.remove(path); break
            f.flush(); f.seek(0); n = struct.unpack("<Q", f.read(8))[0]
            if n > 1 << 28 or not X.fetch(repo, fn, 8, 8 + n, f): s.ok = False; f.close(); os.remove(path); break
            f.flush(); s.bytes += 8 + n; tl = G._st_tensors(path)
            if tl is None: s.ok = False; f.close(); os.remove(path); break
            s.parts.append({"fn": fn, "size": size, "path": path, "f": f, "tl": tl, "got": []})
        s.bycount = {}
        for p in s.parts:
            for t in p["tl"]: s.bycount.setdefault(t[2], []).append((p, t))

    def need(s, p, a, b):
        if any(x <= a and b <= y for x, y in p["got"]): return True
        if not X.fetch(s.repo, p["fn"], a, b, p["f"]): return False
        p["f"].flush(); p["got"].append((a, b)); s.bytes += b - a; return True

    def close(s):
        for p in s.parts:
            p["f"].close()
            try: os.remove(p["path"])
            except OSError: pass


def score_st(tpath, big, st):
    """as X.score, against upstream safetensors: each sampled tensor is first paired (same element count, best on a
    small sample; same layer number tried first), then scored on the large sample. -> share of codes exact, tensors paired"""
    hit = tot = found = 0
    with open(tpath, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for t in big:
                name, ty, n, off, nb = t[:5]; bsz, wpb, nc, m, i0 = X.sample(t); tot += m * nc
                cands = st.bycount.get(n) or []
                if not cands: continue
                num = re.findall(r"\d+", name)[:1]; first = [c for c in cands if re.findall(r"\d+", c[1][0])[:1] == num]; rest = [c for c in cands if c not in first]
                nblk = nb // bsz; mp = min(nblk, max(16, (1 << 14) // wpb)); ip = (nblk - mp) // 2; got = None
                for group in (first[:16], rest[:16]):
                    live = []
                    for p, ct in group:
                        a, b = X.span(ct, ip * wpb, (ip + mp) * wpb)
                        if st.need(p, a, b): live.append((p, ct))
                    maps = []
                    for p, ct in live:
                        cf = open(p["path"], "rb"); maps.append((mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ), cf, p, ct))
                    try:
                        r = G._pair(GQ, mm, tuple(t[:5]), [(cm, p["path"], ct) for cm, cf, p, ct in maps], None)     # five fields: no row-order search on a sparse file
                    finally:
                        for cm, cf, p, ct in maps: cm.close(); cf.close()
                    if r is not None: got = next((p, ct) for cm, cf, p, ct in maps if p["path"] == r[0] and ct[3] == r[1][3]); break
                if got is None: continue
                p, ct = got; a, b = X.span(ct, i0 * wpb, (i0 + m) * wpb)
                if not st.need(p, a, b): continue
                found += 1
                with open(p["path"], "rb") as cf:
                    cm = mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ)
                    try:
                        smp = np.frombuffer(mm, np.uint8, m * bsz, off + i0 * bsz).reshape(-1, bsz)
                        hit += GQ.encode(ty, smp, G._ref_values(cm, ct, i0 * wpb, (i0 + m) * wpb).reshape(-1, wpb))[1]; smp = None
                    finally: cm.close()
        finally: mm.close()
    return hit / max(tot, 1), found


def main(k):
    repo = CASES[k]; t0 = time.time(); files, info = X.ggufs(repo)
    if not files: print("XSCORE2 %s | cannot be listed without a token (gated or gone)" % repo); return
    main_files = sorted((f for f in files if "mmproj" not in f[0].lower()), key=lambda x: -x[1])
    print("target repository %s | %d GGUF files, %.1f GB" % (repo, len(files), sum(s for _, s in files) / 1e9), flush=True)
    T = None
    for fn, sz in main_files[:4]:
        r = X.Remote(repo, fn, sz)
        if r.tl is None: r.close(); continue
        big = sorted((t for t in r.tl if t[1] in G.BLOCK and GQ.supported(t[1])), key=lambda t: -t[4])[:8]
        if len(big) < 4: print("   %s: fewer than 4 quantised tensors of a supported type (types: %s)" % (fn, sorted({t[1] for t in r.tl})[:8])); r.close(); continue
        T = r; break
    if T is None: print("XSCORE2 %s | no file with supported quantised tensors" % repo); return
    for t in big:
        bsz, wpb, nc, m, i0 = X.sample(t); T.need(t[3] + i0 * bsz, t[3] + (i0 + m) * bsz)
    print("target file %s (%.1f GB): sampled 8 tensors of type %s" % (T.fn, T.size / 1e9, sorted({t[1] for t in big})), flush=True)
    ranked, roots = discover(repo, info); rows = []; scored = 0
    print("candidates: %d repositories (two steps through the model tree + name search), scoring the %d most similar by name that hold GGUF files; bases: %s" % (len(ranked), MAXC, roots[:4]), flush=True)
    for crepo, why, sm_ in ranked:
        if scored >= MAXC: break
        cf, cinfo = X.ggufs(crepo)
        cf = [x for x in cf or [] if "mmproj" not in x[0].lower() and X.kind(x[0]) < 99 and x[1]]
        if not cf: continue
        scored += 1; heads = {}
        for fn, sz in cf: heads.setdefault(re.sub(r"-\d{5}-of-\d{5}\.gguf$", ".gguf", fn), []).append((fn, sz))
        for h, parts in sorted(heads.items(), key=lambda kv: (X.kind(kv[0]), -sum(s for _, s in kv[1])))[:2]:
            rs = [X.Remote(crepo, fn, sz) for fn, sz in sorted(parts)]
            if all(r.tl is not None for r in rs):
                sc, nf = X.score(T.path, big, rs); gb = sum(r.size for r in rs) / 1e9; rows.append((sc, crepo, h, parts, gb, why, nf, "gguf"))
                print("   score %.4f | %-56s %-38s %6.1f GB | %d of 8 found | name similarity %.2f | %s" % (sc, crepo[:56], h[-38:], gb, nf, sm_, why[:70]), flush=True)
            for r in rs: r.close()
    for b in roots[:4]:                                                # the original weights of the model, as safetensors
        try: bi = api.model_info(b, files_metadata=True)
        except Exception: continue
        stf = [(s.rfilename, s.size or 0) for s in bi.siblings if s.rfilename.endswith(".safetensors") and "adapter" not in s.rfilename.lower() and (s.size or 0) > 0]
        if not stf or len(stf) > 60: continue
        st = RemoteST(b, sorted(stf))
        if st.ok and st.parts:
            sc, nf = score_st(T.path, big, st); gb = sum(s for _, s in stf) / 1e9; rows.append((sc, b, "%d safetensors file(s)" % len(stf), sorted(stf), gb, "upstream weights of the card's base", nf, "st"))
            print("   score %.4f | %-56s %-38s %6.1f GB | %d of 8 paired | upstream safetensors | fetched %.0f MB" % (sc, b[:56], "%d safetensors file(s)" % len(stf), gb, nf, st.bytes / 1e6), flush=True)
        else: print("   %-56s upstream safetensors not readable without a token (gated) or malformed" % b[:56])
        st.close()
    rows.sort(key=lambda x: -x[0])
    if not rows: print("XSCORE2 %s | target %s | no candidate" % (repo, T.fn)); T.close(); return
    best = rows[0]; tfn, tsize = T.fn, T.size; T.close()
    print("XSCORE2 %s | target %s %.1f GB | best reference: %s / %s (%.1f GB, %s), score %.4f, found by: %s | %d references scored in %.0f s"
          % (repo, tfn, tsize / 1e9, best[1], best[2], best[4], best[7], best[0], best[5], len(rows), time.time() - t0), flush=True)
    free = shutil.disk_usage(X.WORK).free; need = 2 * tsize + best[4] * 1e9 + 4e9
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", tfn) or best[0] < 0.2 or need > free or os.environ.get("FULL", "1") == "0":
        print("full measurement skipped: sharded target %s, score %.2f, needs %.0f GB of %.0f free" % (bool(re.search(r"-\d{5}-of-\d{5}\.gguf$", tfn)), best[0], need / 1e9, free / 1e9)); print("XSCORE2 DONE"); return
    tp = hf_hub_download(repo, tfn, local_dir=os.path.join(X.WORK, "dlt")); ext = []
    for fn, sz in best[3]:
        p = hf_hub_download(best[1], fn, local_dir=os.path.join(X.WORK, "dlr"))
        if os.path.basename(p) == os.path.basename(tp) or os.path.basename(p) in {os.path.basename(e) for e in ext}:
            q = os.path.join(os.path.dirname(p), "ref%d__%s" % (len(ext), os.path.basename(p))); os.replace(p, q); p = q
        ext.append(p)
    box = os.path.join(X.WORK, "a.fdlg"); t = time.time(); G.pack([tp], box, log=lambda s: None); ta = time.time() - t; alone = os.path.getsize(box); os.remove(box)
    box = os.path.join(X.WORK, "x.fdlg"); res = {}
    tsha = X.sha(tp)
    for laws in ("predict", "fast"):
        lb = []; t = time.time(); G.pack([tp], box, log=lb.append, external=ext, laws=laws); tb = time.time() - t; size = os.path.getsize(box)
        if laws == "predict":
            for l in lb:
                if "upstream weights" in str(l): print("  " + str(l).strip()[:200])
            print("   pack log: " + str(lb[-1])[:330])
        hold = tp + ".hold"; os.replace(tp, hold); out = os.path.join(X.WORK, "rbx"); t = time.time(); G.unpack(box, out, log=lambda s: None, external=ext); tu = time.time() - t
        ok = X.sha(os.path.join(out, os.path.basename(tfn))) == tsha; shutil.rmtree(out); os.replace(hold, tp); os.remove(box)
        res[laws] = (size, tb, tu, ok)
    print("XMEASURED2 %s | reference kind %s, score %.4f | alone %.2f %% | with the reference named: laws=predict %.2f %% of the target, pack %.0f MB/s, rebuild %.0f MB/s, %s | laws=fast %.2f %%, pack %.0f MB/s, rebuild %.0f MB/s, %s"
          % (repo, best[7], best[0], 100.0 * alone / tsize, 100.0 * res["predict"][0] / tsize, tsize / 1e6 / res["predict"][1], tsize / 1e6 / res["predict"][2], "EXACT" if res["predict"][3] else "DIFFERENT",
             100.0 * res["fast"][0] / tsize, tsize / 1e6 / res["fast"][1], tsize / 1e6 / res["fast"][2], "EXACT" if res["fast"][3] else "DIFFERENT"), flush=True)
    print("XSCORE2 DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
