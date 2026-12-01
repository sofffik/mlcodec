p = "C:/tmp/mlcodec-pkg/paper/mlcodec.tex"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b)
rep(r"""\item exact recovery of the rule that generated stored values---16-bit numbers carried in float32, low halves fixed by repeated weight decay, optimizer moments decayed by a known factor---as a general principle that also applies outside machine learning (\S\ref{sec:recovery});""",
    r"""\item exact recovery of the rule that generated stored values, found from the data and verified bit for bit: low halves fixed by repeated float32 multiplication by the weight-decay factor, and optimizer moments decayed by a known factor (\S\ref{sec:recovery}); detecting 16-bit values carried in float32 is known~\cite{pcodec,zipnn} and is included only for completeness;""")
rep(r"""these are reported separately.""",
    r"""these are reported separately. Related detectors exist: pcodec~\cite{pcodec} finds multiples of a common base (without an additive offset), quantised low bits and dictionaries; ALP~\cite{alp} recovers decimal origins of doubles; MPEG-4 ALS~\cite{als} codes float audio with an approximate common multiplier; Brevis~\cite{brevis} searches, per checkpoint tensor, for a small program over concatenation, repetition and XOR or modular addition that rebuilds it. None of them replays floating-point multiplications of a training rule.""")
rep(r"""\bibitem{nvcomp}""", r"""\bibitem{pcodec} M. Loncaric et al. Pcodec: better compression for numerical sequences. arXiv:2502.06112, 2025.
\bibitem{alp} A. Afroozeh, L. Kuffo, P. Boncz. ALP: Adaptive lossless floating-point compression. SIGMOD 2024.
\bibitem{als} N. Harada et al. Lossless compression of IEEE floating-point audio in MPEG-4 ALS (common multiplier). AES 118th Convention, 2005.
\bibitem{brevis} \todo{author list}. Brevis. arXiv:2608.02162, 2026.
\bibitem{nvcomp}""")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
