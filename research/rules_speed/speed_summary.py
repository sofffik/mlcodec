"""Summary of rules_speed_job rows: per tree the median plain decode, per-round deltas new vs old (median, range), and
the median time inside each front-end wrapper. usage: speed_summary.py <rules_speed_results.txt>"""
import collections
import statistics as st
import sys

plain = collections.defaultdict(lambda: collections.defaultdict(list))   # tree -> round -> [seconds]
split = collections.defaultdict(lambda: collections.defaultdict(list))   # tree -> wrapper -> [seconds]
bad = 0
for ln in open(sys.argv[1], encoding="utf-8"):
    if not ln.startswith("ROW |"):
        continue
    p = [x.strip() for x in ln.split("|")]
    tree, rnd, kind = p[1], p[2], p[3]
    if kind == "PLAIN":
        plain[tree][rnd].append(float(p[4]))
    elif kind == "SPLIT":
        split[tree]["total (timed)"].append(float(p[4]))
        for item in p[5:]:
            n, v = item.rsplit(" ", 1)
            split[tree][n].append(float(v))
    elif "NOT EXACT" in ln or "Traceback" in ln or "Error" in ln:
        bad += 1
print("SUMMARY | child lines reporting a failure: %d" % bad)
for t in ("old", "new"):
    allv = [v for r in plain[t].values() for v in r]
    if allv:
        print("SUMMARY | %s | plain decode median %.3f ms over %d decodes" % (t, 1e3 * st.median(allv), len(allv)))
rounds = sorted(set(plain["old"]) & set(plain["new"]), key=lambda r: int(r[1:]))
d = [100 * (st.median(plain["new"][r]) / st.median(plain["old"][r]) - 1) for r in rounds]
if d:
    print("SUMMARY | new vs old, per-round median deltas: median %+.2f %% [%+.2f..%+.2f] over %d rounds, %d of them faster"
          % (st.median(d), min(d), max(d), len(d), sum(x < 0 for x in d)))
names = sorted({n for t in split for n in split[t]})
for n in names:
    o = split["old"].get(n, []); w = split["new"].get(n, [])
    print("SUMMARY | inside %-14s | old %7.3f ms | new %7.3f ms" % (n, 1e3 * st.median(o) if o else 0.0, 1e3 * st.median(w) if w else 0.0))
