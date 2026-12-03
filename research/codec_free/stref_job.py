"""Whole repositories with the model's ORIGINAL safetensors weights as the external reference. PREDICTION_stref.md.
The eleven benchmark repositories (ours 43.40 % of raw, Xet 81.28 %) plus the two probe repositories.
Upstream is found automatically: the card's base_model, followed upward until a repository with safetensors files.
Job k: container without the upstream / with it; rebuild from container + upstream; every file compared by sha256."""
import hashlib, os, shutil, sys, time
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
from mlcodec import gguf_repo as G

REPOS = ["handy-computer/Qwen3-ASR-1.7B-gguf", "prism-ml/Ternary-Bonsai-2-9B-gguf", "turintech/gemma-4-E2B-it-Artemis-GGUF", "peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF",
         "CompendiumLabs/bge-large-en-v1.5-gguf", "HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "openbmb/MiniCPM5-2B-GGUF",
         "ccore/Qwen3.5-4B-3D-Coder", "Serveurperso/OmniVoice-GGUF", "unsloth/Qwen3.5-0.8B-GGUF", "bartowski/Qwen2.5-0.5B-Instruct-GGUF", "bartowski/SmolLM2-360M-Instruct-GGUF"]
WORK = os.environ.get("WORK", "/mnt/work"); api = HfApi(); CAP = float(os.environ.get("ST_CAP", "40")) * 1e9


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def upstream(repo):
    """(repository, [safetensors files], note): the card's base_model followed upward (at most 4 steps)"""
    seen = [repo]; cur = repo
    for _ in range(4):
        try: info = api.model_info(cur, files_metadata=True)
        except Exception as e: return None, [], "cannot list %s (%s)" % (cur, type(e).__name__)
        st = [(s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors") and "adapter" not in s.rfilename.lower()]
        if st and (cur != repo or os.environ.get("ST_SELF")):      # ST_SELF: the repository's own safetensors may be the reference (ccore)
            st.sort(key=lambda x: -x[1]); keep = []; tot = 0
            for fn, sz in st:
                if tot + sz <= CAP and len(keep) < 16: keep.append(fn); tot += sz
            return cur, keep, "%d of %d safetensors files, %.2f GB, chain %s" % (len(keep), len(st), tot / 1e9, " -> ".join(seen))
        cd = getattr(info, "card_data", None); b = getattr(cd, "base_model", None) if cd else None
        b = b if isinstance(b, str) else (b[0] if b else None)
        if not b:
            tags = [t.split(":")[-1] for t in (info.tags or []) if t.startswith("base_model:") and "/" in t.split(":")[-1]]
            b = tags[0] if tags else None
        if not b and cur == repo:                                    # no base_model on the card: the most downloaded repository of the same name that holds safetensors
            import re
            stem = re.sub(r"(?i)[-_.]?(i1-)?gguf$", "", repo.split("/")[-1])
            try:
                for m in api.list_models(search=stem, sort="downloads", limit=8):
                    if m.id != repo and "gguf" not in m.id.lower() and m.id.split("/")[-1].lower() == stem.lower(): b = m.id; break
            except Exception: pass
        if not b or b in seen: return None, [], "no base_model with safetensors (chain %s)" % " -> ".join(seen)
        seen.append(b); cur = b
    return None, [], "chain too long (%s)" % " -> ".join(seen)


def main(k):
    repo = REPOS[k]; t0 = time.time(); DL = os.path.join(WORK, "dl"); UP = os.path.join(WORK, "up")
    d = snapshot_download(repo, local_dir=DL, allow_patterns=["*.gguf"])
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(DL) for f in fs if f.endswith(".gguf")); raw = sum(os.path.getsize(p) for p in files)
    base, stf, note = upstream(repo)
    print("%s: %d GGUF files, %.2f GB | upstream: %s | %s" % (repo, len(files), raw / 1e9, base, note), flush=True)
    box = os.path.join(WORK, "a.fdlg"); la = []; t = time.time(); a = G.pack(files, box, log=la.append); ta = time.time() - t; alone = os.path.getsize(box); os.remove(box)
    fa = {x["file"]: x["pct"] for x in a["files"]}
    print("without upstream: %.2f %% of raw | pack %.0f s = %.0f MB/s" % (100.0 * alone / raw, ta, raw / 1e6 / ta), flush=True)
    if not stf: print("STREPO %s | no upstream found | %.2f %% (unchanged)" % (repo, 100.0 * alone / raw)); print("STREF DONE"); return
    try: ext = [hf_hub_download(base, fn, local_dir=UP) for fn in stf]
    except Exception as e:
        print("STREPO %s | upstream %s cannot be downloaded without a token (%s) | %.2f %% (unchanged)" % (repo, base, type(e).__name__, 100.0 * alone / raw)); print("STREF DONE"); return
    esz = sum(os.path.getsize(p) for p in ext)
    taken = {os.path.basename(p) for p in files}                         # a container names files by their base name: make them distinct
    for i, p in enumerate(ext):
        if os.path.basename(p) in taken:
            q = os.path.join(os.path.dirname(p), "up%d__%s" % (i, os.path.basename(p))); os.replace(p, q); ext[i] = q
        taken.add(os.path.basename(ext[i]))
    lb = []; t = time.time(); b = G.pack(files, box, log=lb.append, external=ext); tb = time.time() - t; size = os.path.getsize(box)
    for l in lb:
        if "upstream weights" in str(l): print("  " + str(l).strip()[:200])
    fb = {x["file"]: x["pct"] for x in b["files"]}; big = sorted(fa, key=lambda f: fa[f] - fb.get(f, fa[f]), reverse=True)[:4]
    for f in big: print("   %-58s %6.2f %% -> %6.2f %% of its size" % (f[:58], fa[f], fb.get(f, float("nan"))))
    hashes = {os.path.basename(p): sha(p) for p in files}; shutil.rmtree(DL, ignore_errors=True)
    out = os.path.join(WORK, "rb"); t = time.time(); G.unpack(box, out, log=lambda s: None, external=ext); tu = time.time() - t
    ok = sorted(os.listdir(out)) == sorted(hashes) and all(sha(os.path.join(out, f)) == h for f, h in hashes.items())
    print("STREPO %s | upstream %s (%.2f GB, named, not stored) | without it %.2f %% of raw -> with it %.2f %% | pack %.0f MB/s (without: %.0f) | rebuild %s, %.0f MB/s | total %.0f s"
          % (repo, base, esz / 1e9, 100.0 * alone / raw, 100.0 * size / raw, raw / 1e6 / tb, raw / 1e6 / ta, "EXACT (all %d files, sha256)" % len(hashes) if ok else "DIFFERENT", raw / 1e6 / tu, time.time() - t0), flush=True)
    print("STREF DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
