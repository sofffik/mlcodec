"""The sample of the census: the most-downloaded GGUF repositories of the Hub, as the public API lists them today.
Writes census_repos.json (repository, downloads, author, the card's base models, gated flag) and prints the mix.
usage: census_list.py <how many> <out.json>"""
import collections, json, sys, time
from huggingface_hub import HfApi
api = HfApi(); n = int(sys.argv[1]); out = []
try: it = api.list_models(filter="gguf", sort="downloads", direction=-1, limit=n, full=True)
except TypeError: it = api.list_models(filter="gguf", sort="downloads", limit=n, full=True)
for m in it:
    bases = []
    for t in m.tags or []:
        if t.startswith("base_model:"):
            x = t.split(":")[-1] if t.count(":") == 1 else t.split(":", 2)[2]
            if "/" in x and x not in bases: bases.append(x)
    rel = sorted({t.split(":")[1] for t in (m.tags or []) if t.startswith("base_model:") and t.count(":") >= 2})
    out.append({"repo": m.id, "downloads": int(m.downloads or 0), "author": m.id.split("/")[0], "bases": bases, "relations": rel, "gated": bool(getattr(m, "gated", False)),
                "pipeline": getattr(m, "pipeline_tag", None), "created": str(getattr(m, "created_at", ""))[:10]})
json.dump({"listed": time.strftime("%Y-%m-%d %H:%M"), "repos": out}, open(sys.argv[2], "w"), indent=0)
au = collections.Counter(r["author"] for r in out); yr = collections.Counter(r["created"][:4] for r in out)
print("CL %d repositories, downloads %d .. %d" % (len(out), out[0]["downloads"], out[-1]["downloads"]))
print("CL authors:", ", ".join("%s %d" % kv for kv in au.most_common(14)), "| others", sum(v for k, v in au.items() if (k, v) not in au.most_common(14)))
print("CL created in:", ", ".join("%s %d" % kv for kv in sorted(yr.items())))
print("CL with a base model on the card: %d | gated themselves: %d | relation tags: %s" % (sum(bool(r["bases"]) for r in out), sum(r["gated"] for r in out), dict(collections.Counter(x for r in out for x in r["relations"]))))
print("CL pipelines:", dict(collections.Counter(str(r["pipeline"]) for r in out).most_common(8)))
