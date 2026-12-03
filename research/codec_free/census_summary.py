"""Summary of the census (census_job.py). usage: census_summary.py <results .jsonl> [more ...]"""
import collections, json, sys
R = {}
for f in sys.argv[1:]:
    for l in open(f, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); R[r["repo"]] = r
repos = sorted(R.values(), key=lambda r: r["rank"]); n = len(repos)
print("CS repositories: %d" % n)
st = collections.Counter(r.get("status") if not r.get("files") else "files checked" for r in repos)
print("CS repository outcome:", dict(st))
up = sum(1 for r in repos if r.get("upstream")); why = collections.Counter()
for r in repos:
    if not r.get("upstream"):
        ns = " ".join(r.get("notes") or []); why["gated upstream" if "gated" in ns else "base named but no safetensors / not reachable" if ns else "no base model on the card"] += 1
print("CS float upstream found for %d of %d (%.0f %%); without: %s" % (up, n, 100.0 * up / max(n, 1), dict(why)))
print("CS importance matrix shipped in the repository: %d of %d" % (sum(1 for r in repos if r.get("matrix")), n))
files = [(r, f) for r in repos for f in r.get("files") or []]
def kind(f): return "codebook file" if any(k.startswith("IQ1") or k.startswith("IQ2") or k.startswith("IQ3") for k in (f.get("types") or {})) else "K-type file"
for grp in ("K-type file", "codebook file", "all"):
    fs = [(r, f) for r, f in files if grp == "all" or kind(f) == grp]; c = collections.Counter(f.get("status") for r, f in fs)
    chk = [f for r, f in fs if f.get("blocks")]; ex = sum(1 for f in chk if f["status"].startswith("exact on the sample")); near = sum(1 for f in chk if f["status"].startswith("near") or f["status"].startswith("exact on the paired"))
    print("CS %-13s %3d files | %s" % (grp, len(fs), ", ".join("%s: %d" % kv for kv in c.most_common())))
    if chk: print("CS %-13s of the %d files with paired tensors: exact on the sample %d (%.0f %%), exact or near %d (%.0f %%)" % ("", len(chk), ex, 100.0 * ex / len(chk), ex + near, 100.0 * (ex + near) / len(chk)))
    withup = [f for r, f in fs if r.get("upstream")]
    if withup: print("CS %-13s of the %d files whose upstream was found: exact on the sample %d (%.0f %%)" % ("", len(withup), ex, 100.0 * ex / len(withup)))
au = collections.defaultdict(collections.Counter)
for r, f in files: au[r["repo"].split("/")[0]][f.get("status")] += 1
for a, c in sorted(au.items(), key=lambda kv: -sum(kv[1].values()))[:14]: print("CS author %-22s %s" % (a, ", ".join("%s: %d" % kv for kv in c.most_common())))
ty = collections.defaultdict(lambda: [0, 0, 0])
for r, f in files:
    for t in f.get("tensors") or []:
        if t.get("status") == "checked": ty[t["type"]][0] += 1; ty[t["type"]][1] += t["exact"]; ty[t["type"]][2] += t["blocks"]
print("CS by type (paired tensors): " + " | ".join("%s %d tensors, %.2f %% of blocks exact" % (k, v[0], 100.0 * v[1] / max(v[2], 1)) for k, v in sorted(ty.items(), key=lambda kv: -kv[1][0])))
tp = collections.Counter((f.get("template") or "-").split(" (")[0] for r, f in files)
print("CS chat template against the upstream one:", dict(tp))
tail = [(r["repo"], f["file"], f["bytes_after_last_tensor"]) for r, f in files if (f.get("bytes_after_last_tensor") or 0) > 64]
print("CS files with more than 64 bytes after the last tensor: %d of %d %s" % (len(tail), len(files), tail[:8]))
print("CS traffic %.1f GB, machine time %.0f min" % (sum(r.get("MB", 0) for r in repos) / 1e3, sum(r.get("seconds", 0) for r in repos) / 60))
