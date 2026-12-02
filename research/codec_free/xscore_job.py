"""Repositories with neither a float file nor a Q8: is there a usable reference in ANOTHER repository of the Hub?
PREDICTION_xscore.md. For one repository (job k):
 1. discovery: candidate repositories through the Hub API (quantisations of the same base model, the base's base,
    a name search, the "-i1-GGUF" -> "-GGUF" rule), the finest GGUF files of each
 2. remote scoring: only the headers and a sample of 8 tensors are fetched (range requests into sparse local files);
    score = share of the target's codes that the candidate predicts exactly (the same measure as rank_external)
 3. if the files fit on this machine: the real container with the best candidate NAMED, not stored, and the rebuild
Nothing is written to the Hub. Gated repositories are skipped (no token here)."""
import hashlib, json, os, re, shutil, sys, time
import numpy as np, requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from mlcodec import gguf_repo as G, _ggufq as GQ

CASES = ["HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced", "rippertnt/HyperCLOVAX-SEED-Text-Instruct-1.5B-Q4_K_M-GGUF", "InternScience/Sage-A1.5-Q4_K_M-GGUF",
         "DeepBeepMeep/MiniMax-H3", "peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF", "mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF",
         "ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF", "Kujira/Underdog-Saluki-27B-1.0-MTP-GGUF", "google/gemma-4-12B-it-qat-q4_0-gguf",
         "antirez/deepseek-v4.1-flash-gguf", "SyndicateLabs/GLM-5.3-Flash-CYBERSECURITY-GGUF", "AngelSlim/Hy4-preview-GGUF", "peasantsmith/Hy4-Flash-Maya-GGUF",
         "mudler/Ornith-1.5-35B-A3B-APEX-GGUF", "FINAL-Bench/POCKET-Darwin-180B-GGUF", "cyjin-yl/Qwen3.8-27B-Uncensored-Cyber-agentic-imatrix-GGUF"]
WORK = os.environ.get("WORK", "/mnt/work"); SP = os.path.join(WORK, "sparse"); api = HfApi(); S = requests.Session()
ORDER = ["F32", "BF16", "F16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0", "Q3_K_L", "Q3_K_M"]
FULL_T = float(os.environ.get("FULL_T", "26")) * 1e9; FULL_R = float(os.environ.get("FULL_R", "45")) * 1e9; MAXC = int(os.environ.get("MAXC", "14"))


def ggufs(repo):
    """[(file name, size)] of a repository, or None when it cannot be listed"""
    try: info = api.model_info(repo, files_metadata=True)
    except Exception as e: return None, None
    return [(s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.lower().endswith(".gguf")], info


def kind(fn):
    """position of the file's quantisation in ORDER (lower = finer), read from its name; 99 = unknown"""
    parts = re.split(r"[-.]", os.path.basename(fn).upper())
    for i, t in enumerate(ORDER):
        if t in parts: return i
    return 2 if ("FP16" in parts or "FLOAT16" in parts) else 0 if ("FP32" in parts or "FLOAT32" in parts) else 99


def discover(repo, info):
    out = []; seen = {repo}

    def add(r, why):
        if r and r not in seen: seen.add(r); out.append((r, why))
    if repo.endswith("-i1-GGUF"): add(repo[:-len("-i1-GGUF")] + "-GGUF", "name rule: static sibling of an imatrix repository")
    bases = []
    cd = getattr(info, "card_data", None); b = getattr(cd, "base_model", None) if cd else None
    for x in ([b] if isinstance(b, str) else (b or [])): bases.append(x)
    for t in info.tags or []:
        if t.startswith("base_model:") and t.count(":") >= 1:
            x = t.split(":")[-1] if t.count(":") == 1 else t.split(":", 2)[2]
            if "/" in x and x not in bases: bases.append(x)
    up = []
    for b in bases[:3]:
        add(b, "the base model itself")
        try:
            bi = api.model_info(b); cb = getattr(getattr(bi, "card_data", None), "base_model", None)
            for x in ([cb] if isinstance(cb, str) else (cb or [])): up.append(x)
        except Exception: pass
    for b in (bases + up)[:5]:
        for flt in ("base_model:quantized:" + b, "base_model:finetune:" + b):
            try:
                for m in api.list_models(filter=flt, sort="downloads", limit=12):
                    add(m.id, "%s of %s" % ("quantisation" if "quantized" in flt else "fine-tune", b))
            except Exception: pass
    stems = [re.sub(r"(?i)[-_.]?(i1-)?gguf$", "", x.split("/")[-1]) for x in [repo] + bases[:2]]
    for st in dict.fromkeys(stems):
        words = [w for w in re.split(r"[-_]", st) if w][:4]
        for q in dict.fromkeys((" ".join(words), " ".join(words[:3]))):
            if len(q) < 5: continue
            try:
                for m in api.list_models(search=q, filter="gguf", sort="downloads", limit=10): add(m.id, "name search '%s'" % q)
            except Exception: pass
    return out


def fetch(repo, fn, a, b, f):
    """bytes [a, b) of a Hub file into the open local file f at the same offset; False when refused"""
    r = S.get(hf_hub_url(repo, fn), headers={"Range": "bytes=%d-%d" % (a, b - 1)}, timeout=300, allow_redirects=True)
    if r.status_code not in (200, 206) or len(r.content) < min(b - a, 1): return False
    f.seek(a); f.write(r.content[:b - a]); return True


class Remote:
    """a Hub file as a sparse local file: its header parsed, tensor data fetched on request"""
    def __init__(s, repo, fn, size):
        s.repo, s.fn, s.size = repo, fn, size; s.path = os.path.join(SP, re.sub(r"[^A-Za-z0-9_.-]", "_", repo + "__" + fn)); os.makedirs(SP, exist_ok=True); s.got = 0; s.tl = None
        with open(s.path, "wb") as f: f.truncate(size)
        s.f = open(s.path, "r+b"); n = 4 << 20
        while size and n <= 256 << 20:
            n = min(n, size)
            if not fetch(repo, fn, s.got, n, s.f): break
            s.got = n; s.f.flush(); s.tl = G._tensors(s.path)
            if s.tl is not None or n == size: break
            n *= 4
        s.bytes = s.got

    def need(s, a, b):
        a = max(a, s.got); b = min(b, s.size)
        if b > a:
            if not fetch(s.repo, s.fn, a, b, s.f): return False
            s.bytes += b - a; s.f.flush()
        return True

    def close(s):
        s.f.close()
        try: os.remove(s.path)
        except OSError: pass


def sample(t):
    name, ty, n, off, nb = t[:5]; bsz, wpb, nc = GQ.info(ty); nblk = nb // bsz; m = min(nblk, max(64, (1 << 18) // wpb)); i0 = (nblk - m) // 2
    return bsz, wpb, nc, m, i0


def span(r, w0, w1):
    """byte range of weights w0..w1 of a reference tensor"""
    name, ty, n, off, nb = r[:5]
    if ty == "F32": return off + 4 * w0, off + 4 * w1
    if ty in ("F16", "BF16"): return off + 2 * w0, off + 2 * w1
    bs, wpb = GQ.info(ty)[:2]; return off + (w0 // wpb) * bs, off + (-(-w1 // wpb)) * bs


def score(tpath, big, cands):
    """share of the sampled codes of the target that the candidate files (one model, perhaps in shards) predict exactly"""
    import mmap
    by = {}
    for c in cands:
        for t in c.tl or []:
            if t[1] in G.FLOAT or GQ.supported(t[1]): by.setdefault((t[0], t[2]), (c, t))
    hit = tot = found = 0
    with open(tpath, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for t in big:
                name, ty, n, off, nb = t[:5]; bsz, wpb, nc, m, i0 = sample(t); tot += m * nc; r = by.get((name, n))
                if r is None: continue
                c, rt = r; a, b = span(rt, i0 * wpb, (i0 + m) * wpb)
                if not c.need(a, b): continue
                found += 1
                with open(c.path, "rb") as cf:
                    cm = mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ)
                    try:
                        smp = np.frombuffer(mm, np.uint8, m * bsz, off + i0 * bsz).reshape(-1, bsz)
                        hit += GQ.encode(ty, smp, G._ref_values(cm, rt, i0 * wpb, (i0 + m) * wpb).reshape(-1, wpb))[1]; smp = None
                    finally: cm.close()
        finally: mm.close()
    return hit / max(tot, 1), found


def shards(files, fn):
    """the files that belong with fn (its other shards), fn first"""
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", fn)
    if not m: return [fn]
    return [fn] + sorted(x for x, _ in files if x != fn and x.startswith(m.group(1) + "-") and x.endswith("-of-%s.gguf" % m.group(3)))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main(k):
    repo = CASES[k]; t0 = time.time(); files, info = ggufs(repo)
    if not files: print("XSCORE %s | cannot be listed without a token (gated or gone)" % repo); return
    sizes = dict(files); main_files = [f for f in files if "mmproj" not in f[0].lower()]
    # the target: the largest quantised file that is not a float file (for a sharded model: the shard with the largest tensors)
    cand_t = sorted(main_files, key=lambda x: -x[1])
    print("target repository %s | %d GGUF files, %.1f GB | largest: %s" % (repo, len(files), sum(s for _, s in files) / 1e9, ", ".join("%s %.1f GB" % (f, s / 1e9) for f, s in cand_t[:3])), flush=True)
    T = None
    for fn, sz in cand_t[:4]:
        r = Remote(repo, fn, sz)
        if r.tl is None: print("   %s: header not readable (%d MB fetched)" % (fn, r.got >> 20)); r.close(); continue
        big = sorted((t for t in r.tl if t[1] in G.BLOCK and GQ.supported(t[1])), key=lambda t: -t[4])[:8]
        if len(big) < 4: print("   %s: fewer than 4 quantised tensors of a supported type (types: %s)" % (fn, sorted({t[1] for t in r.tl})[:8])); r.close(); continue
        T = r; break
    if T is None: print("XSCORE %s | no file with supported quantised tensors" % repo); return
    for t in big:
        bsz, wpb, nc, m, i0 = sample(t); T.need(t[3] + i0 * bsz, t[3] + (i0 + m) * bsz)
    print("target file %s (%.1f GB): %d tensors, sampled 8 of type %s | fetched %.0f MB" % (T.fn, T.size / 1e9, len(T.tl), sorted({t[1] for t in big}), T.bytes / 1e6), flush=True)
    found = discover(repo, info); print("candidates found: %d repositories (scoring the first %d that hold a GGUF file)" % (len(found), MAXC), flush=True)
    rows = []; scored = 0; nogguf = []
    for crepo, why in found:
        if scored >= MAXC: break
        cf, cinfo = ggufs(crepo)
        cf = [x for x in cf or [] if "mmproj" not in x[0].lower() and kind(x[0]) < 99 and x[1]]
        if not cf: nogguf.append(crepo); continue
        scored += 1
        heads = {}
        for fn, sz in cf:
            h = re.sub(r"-\d{5}-of-\d{5}\.gguf$", ".gguf", fn); heads.setdefault(h, []).append((fn, sz))
        pick = sorted(heads.items(), key=lambda kv: (kind(kv[0]), -sum(s for _, s in kv[1])))[:2]      # the two finest files (or shard sets)
        for h, parts in pick:
            rs = [Remote(crepo, fn, sz) for fn, sz in sorted(parts)]
            if any(r.tl is None for r in rs):
                print("   %-60s %-34s header not readable" % (crepo[:60], h[-34:]))
                for r in rs: r.close()
                continue
            sc, nf = score(T.path, big, rs); gb = sum(r.size for r in rs) / 1e9
            rows.append((sc, crepo, h, parts, gb, why, nf))
            print("   score %.4f | %-58s %-40s %6.1f GB | %d of 8 tensors found | %s | fetched %.0f MB" % (sc, crepo[:58], h[-40:], gb, nf, why[:60], sum(r.bytes for r in rs) / 1e6), flush=True)
            for r in rs: r.close()
    print("   candidates without a GGUF file of a known type: %d (%s)" % (len(nogguf), ", ".join(nogguf[:6])))
    rows.sort(key=lambda x: -x[0])
    if not rows: print("XSCORE %s | target %s | no candidate with a readable GGUF file" % (repo, T.fn)); T.close(); return
    best = rows[0]
    print("XSCORE %s | target %s %.1f GB | best reference: %s / %s (%.1f GB), score %.4f, found by: %s | %d candidates scored in %.0f s"
          % (repo, T.fn, T.size / 1e9, best[1], best[2], best[4], best[0], best[5], len(rows), time.time() - t0), flush=True)
    tfn, tsize = T.fn, T.size; T.close()
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", tfn) or tsize > FULL_T or best[4] * 1e9 > FULL_R or best[0] < 0.2 or len(best[3]) > 1:
        print("full measurement skipped: target %.1f GB (limit %.0f), reference %.1f GB (limit %.0f), score %.2f (limit 0.20), shards %d" % (tsize / 1e9, FULL_T / 1e9, best[4], FULL_R / 1e9, best[0], len(best[3]))); print("XSCORE DONE"); return
    tp = hf_hub_download(repo, tfn, local_dir=os.path.join(WORK, "dlt")); rp = hf_hub_download(best[1], best[3][0][0], local_dir=os.path.join(WORK, "dlr"))
    box = os.path.join(WORK, "a.fdlg"); t = time.time(); a = G.pack([tp], box, log=lambda s: None); ta = time.time() - t; alone = os.path.getsize(box); os.remove(box)
    box = os.path.join(WORK, "x.fdlg"); lb = []; t = time.time(); G.pack([tp], box, log=lb.append, external=[rp]); tb = time.time() - t; size = os.path.getsize(box); tsha = sha(tp)
    print("   pack log: " + str(lb[-1])[:330])
    print("XMEASURED %s | score %.4f | alone %.2f %% | with the reference named %.2f %% of the target (%.3f GB) | pack %.0f MB/s (alone %.0f MB/s)"
          % (repo, best[0], 100.0 * alone / tsize, 100.0 * size / tsize, size / 1e9, tsize / 1e6 / tb, tsize / 1e6 / ta), flush=True)
    os.remove(tp); out = os.path.join(WORK, "rbx"); t = time.time(); G.unpack(box, out, log=lambda s: None, external=[rp]); tu = time.time() - t
    print("rebuild: %s | %.0f MB/s" % ("EXACT (sha256 equal)" if sha(os.path.join(out, os.path.basename(tfn))) == tsha else "DIFFERENT", tsize / 1e6 / tu))
    print("XSCORE DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
