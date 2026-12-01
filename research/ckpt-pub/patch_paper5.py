p = "C:/tmp/mlcodec-pkg/paper/mlcodec.tex"; s = open(p, encoding="utf-8").read()
a = r"""first measurements on Pythia models show fine-tuning keeps 97.7--99.8\% of its progress with 16-bit weights and a compact optimizer state, while training from scratch loses about 8\%."""
assert a in s
s = s.replace(a, r"""first measurements (Pythia-410m fine-tuned for 200 steps, two data orders) keep 98.6--99.1\% of the progress of exact training with 16- or 12-bit weights and a compact optimizer state; the remaining gap (0.004--0.006 in held-out loss) is 7--10 times the spread between data orders. Training Pythia-160m from scratch loses about 8\%, which traces to dropping the first moment.""")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
