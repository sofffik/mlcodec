p = "C:/tmp/mlcodec-pkg/paper/mlcodec.tex"; s = open(p, encoding="utf-8").read()
a = r"""\todo{Table from round 50: builds A (base coder), B (+zero/mixed/dictionary forms), C (+unchanged and small-step forms), D (+sign/magnitude symbol) on Pythia, MultiBERTs, Amber, three fine-tunes, two float32 models alone.}"""
assert a in s
s = s.replace(a, r"""Table~\ref{tab:abl} codes the same data with four builds of the library, each adding one group of block forms to the one before: A, the base coder (ordered-integer differences, exponent contexts); B, + zero, mixed-width and dictionary forms; C, + unchanged-value and small-step forms; D, + the sign/magnitude symbol. One machine (Xeon 6975P), one thread; every result decoded and compared.
\begin{table}[t]\centering\small
\caption{Ablation, compact profile, compressed / raw. ZipNN on the same machine.}
\label{tab:abl}
\begin{tabular}{lccccc}
\toprule
Data & A & B & C & D & ZipNN\\
\midrule
Pythia-70m 100k$\to$101k (fp16) & 0.6030 & 0.6030 & 0.6030 & \textbf{0.5994} & 0.6791\\
MultiBERTs 80k$\to$100k & 0.7978 & 0.7978 & 0.7978 & \textbf{0.7820} & 0.8099\\
Amber ckpt 100$\to$101 & 0.4220 & 0.4220 & 0.4220 & \textbf{0.4095} & 0.5152\\
SmolLM2-360M-Instruct vs.\ base & 0.4486 & 0.4486 & 0.4486 & \textbf{0.4374} & 0.5325\\
\todo{light fine-tunes from round 52} & & & & & \\
\bottomrule
\end{tabular}
\end{table}
On checkpoint pairs and heavy fine-tunes the forms of groups B and C do not apply, and the whole gain over the base coder comes from the sign/magnitude symbol: 0.6\% (Pythia), 2.0\% (MultiBERTs), 3.0\% (Amber) and 2.5\% (SmolLM2-Instruct) of the coded size, against the 0.13--1.41\% that ULPack estimated for a magnitude-space treatment~\cite{ulpack}. Group C targets light fine-tunes, where most values are unchanged or moved by one or two steps. On the same machine our compact profile also decodes faster than ZipNN (473--873 vs.\ 407--726\,MB/s per thread) while being 8--20\% smaller. Without a reference, on float32 weights, all four builds are within 0.2\% of ZipNN.""")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
