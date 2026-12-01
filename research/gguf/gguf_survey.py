"""Which share of GGUF bytes on the Hub could be rebuilt exactly from the repo's own F16? Metadata only (file lists +
README), no model download. For the top-N GGUF repos by downloads: total .gguf bytes; has an F16/BF16/F32 file; has
an imatrix file in the repo; README names a llama.cpp release (b1234); README says imatrix was used.
Groups: A = F16 + named release + (imatrix published or not used) -> exact rebuild route (~1 % target);
B = F16 present otherwise -> law-stored route (v0, 6-12 % predicted); C = no F16 -> Q8_0 reference (13-15 %);
D = no Q8_0 and no F16 -> only links / zstd. usage: gguf_survey.py OUT N"""
import os, re, sys, json, time
from huggingface_hub import HfApi, hf_hub_download
OUT = sys.argv[1]; N = int(sys.argv[2]); api = HfApi()
rows = []
models = list(api.list_models(filter="gguf", sort="downloads", limit=N))
for i, m in enumerate(models):
    try:
        info = api.model_info(m.id, files_metadata=True)
    except Exception as e:
        print("skip %s %r" % (m.id, e)); continue
    files = [(s.rfilename, s.size or 0) for s in info.siblings or []]
    gg = [(f, s) for f, s in files if f.lower().endswith(".gguf")]
    tot = sum(s for f, s in gg)
    low = [f.lower() for f, s in gg]
    f16 = any(re.search(r"(^|[-_.])(f16|fp16|bf16|f32)([-_.]|$)", os.path.basename(f)) for f in low)
    q8 = any("q8_0" in f for f in low)
    imat_file = any("imatrix" in f.lower() for f, s in files)
    readme = ""
    try:
        readme = open(hf_hub_download(m.id, "README.md"), encoding="utf-8", errors="replace").read()
    except Exception:
        pass
    rel = re.findall(r"(?i)llama\.cpp[^\n]{0,80}?\bb(\d{3,5})\b", readme) or re.findall(r"(?i)\brelease\s+b(\d{3,5})\b", readme)
    imat_used = bool(re.search(r"(?i)imatrix|importance matrix", readme)) or imat_file
    split = any(re.search(r"-\d{5}-of-\d{5}", f) for f in low)
    if f16 and rel and (imat_file or not imat_used): g = "A"
    elif f16: g = "B"
    elif q8: g = "C"
    else: g = "D"
    rows.append({"id": m.id, "downloads": m.downloads, "bytes": tot, "files": len(gg), "f16": f16, "q8": q8, "imatrix_file": imat_file,
                 "imatrix_used": imat_used, "release": rel[0] if rel else None, "split": split, "group": g})
    if i % 25 == 0: print("%d/%d %s" % (i, len(models), m.id), flush=True)
json.dump(rows, open(os.path.join(OUT, "gguf_survey.json"), "w"), indent=0)
tb = sum(r["bytes"] for r in rows) or 1
print("=== %d GGUF repos (top by downloads), %.1f TB of .gguf" % (len(rows), tb / 1e12))
for g, txt in [("A", "F16 + named llama.cpp release + imatrix published or not used (exact-rebuild route)"), ("B", "F16 present, toolchain unknown (law-stored route)"),
               ("C", "no F16, Q8_0 present (Q8_0 reference)"), ("D", "neither F16 nor Q8_0")]:
    rs = [r for r in rows if r["group"] == g]
    print("  %s %-80s %4d repos, %5.1f %% of bytes" % (g, txt, len(rs), 100.0 * sum(r["bytes"] for r in rs) / tb))
own = {}
for r in rows: own.setdefault(r["id"].split("/")[0], []).append(r)
print("  by uploader (top 12 by bytes): uploader | repos | % bytes | groups")
for o, rs in sorted(own.items(), key=lambda kv: -sum(r["bytes"] for r in kv[1]))[:12]:
    gs = {}
    for r in rs: gs[r["group"]] = gs.get(r["group"], 0) + r["bytes"]
    print("   %-22s %4d %5.1f %%  %s" % (o, len(rs), 100.0 * sum(r["bytes"] for r in rs) / tb, " ".join("%s %.0f%%" % (k, 100.0 * v / sum(gs.values())) for k, v in sorted(gs.items()))))
