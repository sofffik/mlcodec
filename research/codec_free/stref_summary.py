"""table of the whole-repository run with upstream weights; usage: stref_summary.py <out folder>"""
import glob, re, sys
XET = {"handy-computer/Qwen3-ASR-1.7B-gguf": (90.43, 18.90), "prism-ml/Ternary-Bonsai-2-9B-gguf": (79.16, 66.24), "unsloth/Qwen3.5-0.8B-GGUF": (47.94, 12.37),
       "turintech/gemma-4-E2B-it-Artemis-GGUF": (67.76, 47.83), "peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF": (82.74, 45.95), "CompendiumLabs/bge-large-en-v1.5-gguf": (81.43, 22.14),
       "HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced": (98.69, 95.29), "Qwen/Qwen2.5-1.5B-Instruct-GGUF": (80.70, 22.80), "openbmb/MiniCPM5-2B-GGUF": (99.91, 46.30),
       "ccore/Qwen3.5-4B-3D-Coder": (98.66, 64.17), "Serveurperso/OmniVoice-GGUF": (88.88, 38.87)}
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*/result.txt")):
    t = open(f, encoding="utf-8", errors="replace").read(); m0 = re.search(r"^(\S+): (\d+) GGUF files, ([\d.]+) GB \| upstream: (\S+)", t, re.M); m1 = re.search(r"without upstream: ([\d.]+) % of raw \| pack \d+ s = (\d+) MB/s", t)
    if not m0: rows.append((f, None)); continue
    repo, nf, gb, up = m0.group(1), int(m0.group(2)), float(m0.group(3)), m0.group(4); wo = float(m1.group(1)) if m1 else float("nan")
    m2 = re.search(r"with it ([\d.]+) % \| pack (\d+) MB/s \(without: (\d+)\) \| rebuild (\S+).*?, (\d+) MB/s", t); pm = re.search(r"upstream weights: (\d+) of (\d+) tensors paired", t)
    note = "" if m2 else (re.search(r"STREPO [^|]*\| (.*)", t).group(1)[:70] if re.search(r"STREPO [^|]*\| (.*)", t) else "no result line")
    rows.append((repo, gb, nf, up, wo, float(m2.group(1)) if m2 else wo, m2.group(4) if m2 else "-", int(m2.group(5)) if m2 else 0, "%s/%s" % (pm.group(1), pm.group(2)) if pm else "-", note))
print("%-52s %6s %5s | %7s %7s %7s %7s | %-9s %6s | %s" % ("repository", "GB", "files", "Xet %", "run 6 %", "now %", "+upstr %", "paired", "MB/s", "rebuild / note"))
tot = {"raw": 0, "xet": 0, "old": 0, "wo": 0, "w": 0}; t11 = dict(tot)
for r in rows:
    if r[1] is None: print("unreadable: " + r[0]); continue
    repo, gb, nf, up, wo, w, ok, sp, pr, note = r; x = XET.get(repo)
    print("%-52s %6.2f %5d | %7s %7s %7.2f %7.2f | %-9s %6d | %s %s" % (repo[:52], gb, nf, "%.2f" % x[0] if x else "-", "%.2f" % x[1] if x else "-", wo, w, pr, sp, ok, note))
    if x:
        for k, v in (("raw", gb), ("xet", gb * x[0]), ("old", gb * x[1]), ("wo", gb * wo), ("w", gb * w)): t11[k] += v
if t11["raw"]:
    print("the benchmark repositories present (%.1f GB): real Xet %.2f %% | ours before tonight %.2f %% | ours now, no upstream %.2f %% | with upstream weights named %.2f %%"
          % (t11["raw"], t11["xet"] / t11["raw"], t11["old"] / t11["raw"], t11["wo"] / t11["raw"], t11["w"] / t11["raw"]))
