"""share of GGUF tensor bytes by quantisation type over the surveyed repositories; usage: typeshare_summary.py <out folder>"""
import collections, glob, json, sys
rows = []; sup = None
for f in glob.glob(sys.argv[1] + "/*/result.txt"):
    for l in open(f, encoding="utf-8", errors="replace"):
        if l.startswith("TYPES "):
            try: rows.append(json.loads(l[6:]))
            except Exception: pass
        elif l.startswith("SUPPORTED "): sup = set(json.loads(l[10:]))
ok = [r for r in rows if "types" in r]; bad = [r for r in rows if "types" not in r]
tot = collections.Counter(); bygroup = collections.defaultdict(collections.Counter); repo_b = read_b = unread = 0
for r in ok:
    repo_b += r["repo_bytes"]; read_b += r["read_bytes"]; unread += r["unread_bytes"]
    for k, v in r["types"].items(): tot[k] += v; bygroup[r["group"]][k] += v
T = sum(tot.values())
print("%d repositories read, %d not listable | file bytes %.1f TB, headers read for %.1f TB (%.1f %%), not read %.1f TB | tensor bytes summed %.1f TB"
      % (len(ok), len(bad), repo_b / 1e12, read_b / 1e12, 100.0 * read_b / max(repo_b, 1), unread / 1e12, T / 1e12))
print("share of tensor bytes by type (types the coder predicts today marked +):")
for k, v in tot.most_common(28): print("   %s %-12s %6.2f %%  %8.1f GB" % ("+" if k in sup else " ", k, 100.0 * v / T, v / 1e9))
s = sum(v for k, v in tot.items() if k in sup); print("predicted today: %.2f %% of the bytes | not predicted: %.2f %%" % (100.0 * s / T, 100.0 * (T - s) / T))
cb = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS"); c = sum(tot.get(k, 0) for k in cb)
print("codebook types not predicted (%s): %.2f %% | everything else not predicted: %.2f %%" % (", ".join(cb), 100.0 * c / T, 100.0 * (T - s - c) / T))
for g in sorted(bygroup):
    t = sum(bygroup[g].values()); sg = sum(v for k, v in bygroup[g].items() if k in sup)
    print("group %s: %.1f TB, predicted today %.1f %% | largest unpredicted: %s" % (g, t / 1e12, 100.0 * sg / t, ", ".join("%s %.1f %%" % (k, 100.0 * v / t) for k, v in bygroup[g].most_common(40) if k not in sup)[:160]))
# which repositories hold the unpredicted bytes
un = sorted(((sum(v for k, v in r["types"].items() if k not in sup), r["repo"]) for r in ok), reverse=True)[:8]
print("repositories holding the most unpredicted bytes: " + "; ".join("%s %.0f GB" % (n, b / 1e9) for b, n in un))
