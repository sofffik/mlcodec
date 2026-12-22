"""What share of a robot dataset is numeric? Repository sizes from the Hugging Face API, nothing is downloaded.

    python share.py OUT.json      our list plus the most downloaded datasets tagged LeRobot
"""
import json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = "https://huggingface.co"


def g(u):
    for k in range(6):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=40).read())
        except urllib.error.HTTPError as e:
            if e.code != 429: return None
            time.sleep(10)
        except Exception: time.sleep(3)


def one(d):
    size = lambda p: (g(f"{H}/api/datasets/{d}/treesize/main{p}") or {}).get("size")
    total, data, video, images = size(""), size("/data"), size("/videos"), size("/images")
    info = g(f"{H}/datasets/{d}/resolve/main/meta/info.json") or {}
    feats = info.get("features", {})
    return dict(id=d, total=total, data=data, videos=video, images=images, hours=round(info["total_frames"] / info["fps"] / 3600, 2) if info.get("fps") else None,
                images_in_parquet=any(v.get("dtype") == "image" for v in feats.values()), cameras=sum(v.get("dtype") in ("video", "image") for v in feats.values()))


ours = [s["repo"] for s in json.loads((Path(__file__).parent / "datasets.json").read_text())["sets"].values() if s["kind"] == "lerobot"]
top = [x["id"] for x in g(f"{H}/api/datasets?" + urllib.parse.urlencode({"filter": "LeRobot", "sort": "downloads", "limit": 60}))]
with ThreadPoolExecutor(6) as p: r = list(p.map(one, dict.fromkeys(ours + top)))
json.dump(r, open(sys.argv[1], "w"), indent=1)
ok = [x for x in r if x["total"] and x["data"]]
sh = sorted(x["data"] / x["total"] for x in ok if not x["images_in_parquet"] and x["videos"])
print(len(r), "listed;", len(ok), "with sizes;", len(sh), "with separate video; numeric share median %.2f%%, quartiles %.2f%% - %.2f%%" % (100 * sh[len(sh) // 2], 100 * sh[len(sh) // 4], 100 * sh[3 * len(sh) // 4]))
print("sum of those: data %.1f GB of %.1f GB" % tuple(sum(x[k] for x in ok if not x["images_in_parquet"] and x["videos"]) / 1e9 for k in ("data", "total")))
for x in ok:
    if x["id"] in ours: print("  %-52s total %9.1f MB  data %8.1f MB  %5.2f%%  %s h%s" % (x["id"], x["total"] / 1e6, x["data"] / 1e6, 100 * x["data"] / x["total"], x["hours"], "  IMAGES IN PARQUET" if x["images_in_parquet"] else ""))
