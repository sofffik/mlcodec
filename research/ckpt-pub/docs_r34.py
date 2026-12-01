import glob, shutil
R = "C:/tmp/mlcodec-pkg/"; p = R + "CHANGELOG.md"; s = open(p, encoding="utf-8").read()
a = '''- bfloat16 kept in float32, single encode: x0.89-0.95 of 0.2.9 in round 33; the change that tests zero low halves at
  once is in the source and gives the same bytes, its timing is round 34.
'''
assert s.count(a) == 1; s = s.replace(a, "")
b = '''- Single encode of 16-bit-valued float32 against 0.2.9, one thread, round 33: fast x1.10 (EPYC 9V74) and x1.15
  (Neoverse-N2), compact x1.03 and x1.07 (0.2.10: x0.85-0.92).
'''
assert s.count(b) == 1
s = s.replace(b, '''- Single encode against 0.2.9, one thread, fast profile, round 34 (EPYC 7763 / Neoverse-N2; sanitizers 52 runs
  clean on each, bytes equal to round 30 on four systems): 16-bit-valued float32 x1.19 / x1.15 (0.2.10: x0.85-0.92);
  bfloat16 kept in float32 x1.02 / x0.98 (round 33, before zero low halves were tested at once: x0.93 / x0.88);
  true float32 x1.03 / x1.12; float16 x1.02 / x0.97.
''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
for f in glob.glob("C:/tmp/ckpt-pub/results/r34_result-*.txt"): shutil.copy(f, R + "benchmarks/results/server-0.2.11/")
print("changelog updated")
