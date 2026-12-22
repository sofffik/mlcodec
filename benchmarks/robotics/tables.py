"""The tables of docs/robotics.md from the raw results.     python tables.py"""
import json, os, statistics as st
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); J = lambda f: json.load(open(os.path.join(R, f), encoding="utf8")); n = lambda v: f"{v:,}"
S = json.load(open(os.path.join(R, "..", "datasets.json"), encoding="utf8"))["sets"]; won = {}
for lay, title in (("recording", "Whole recording"), ("episode", "Each episode alone")):
    print(f"\n{title}\n\n| Dataset | Raw bytes | Parquet as shipped | mlcodec.rules | Best rival | Rival | Difference |\n|---|---:|---:|---:|---:|---|---:|")
    for k in S:
        z = J(f"size_{k}.json"); t = J(f"tools_{k}.json"); r = {a: b for a, b in z["size"][lay].items() if a != "raw" and not a.startswith("mlcodec")}
        r.update({"OpenZL " + a: b for a, b in t["openzl"].get(lay, {}).items() if a in ("default", "level 9", "trained") and b})
        if t.get("alp", {}).get(lay): r["ALP"] = t["alp"][lay]["bytes"]
        w = min((b, a) for a, b in r.items() if b); m = z["size"][lay]["mlcodec.rules"]; won[lay] = won.get(lay, 0) + (m < w[0]); f = z["info"].get("shipped_bytes")
        print(f"| {k} | {n(z['info']['raw_bytes'])} | {n(f) if f else '-'} | {n(m)} | {n(w[0])} | {w[1]} | {100 * (m / w[0] - 1):+.1f} % |")
print("\nsmallest on", won, "of", len(S))
sh = [x for x in J("share.json") if x["total"] and x["data"] and x["videos"] and not x["images_in_parquet"]]      # sets with video whose layout could be read
p = sorted(100 * x["data"] / x["total"] for x in sh); q = st.quantiles(p, n=4); a, b = (sum(x[k] for x in sh) / 1e9 for k in ("data", "total"))
print(f"\nnumbers in {len(sh)} public LeRobot sets with video: median {q[1]:.2f} % of the bytes, quartiles {q[0]:.2f} and {q[2]:.2f}, largest {p[-1]:.1f}; together {a:.1f} of {b:,.0f} GB ({100 * a / b:.1f} %)")
