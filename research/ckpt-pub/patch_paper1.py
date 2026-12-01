p = "C:/tmp/mlcodec-pkg/paper/mlcodec.tex"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b)

rep(r"(35.2\%, 42.7\%, 48.7\% without the forms of \S\ref{sec:forms} and \S\ref{sec:pred})",
    r"(35.2\%, 42.7\%, 48.7\% with version 0.2.10 of the codec, before the dictionary form and the data-derived prediction rules)")

rep(r"""\paragraph{Contributions.}
\begin{itemize}
\item A lossless block codec for floating-point tensors coded against a reference, with contexts from the reference value's exponent and a symbol that separates sign changes from magnitude changes (\S\ref{sec:method}).
\item Block forms for patterns that training leaves in checkpoints: unchanged values, one- or two-step moves, float32 tensors holding 16-bit values, and low halves from a small dictionary (\S\ref{sec:forms}).
\item Prediction of optimizer state across checkpoints from the optimizer's own decay rule, found from the data without optimizer names (\S\ref{sec:pred}), with an honest account of where it helps.
\item A per-block choice between two profiles by a model of load time (\S\ref{sec:auto}).
\item An evaluation on the published checkpoint benchmark of ULPack, on 20 public fine-tunes, and on optimizer state, with byte-exact verification and same-machine baselines (\S\ref{sec:eval}).
\end{itemize}""",
r"""\paragraph{Contributions.}
Our base coder follows the construction of ULPack~\cite{ulpack}: ordered-integer residuals against the reference, a symbol of bit length plus the two bits below the leading one, contexts from the reference value's exponent, and interleaved rANS. On top of it we contribute:
\begin{itemize}
\item a sign/magnitude symbol, which ULPack evaluated in an appendix and set aside on an estimated 0.13--1.41\% gain; we measure its effect in a full coder (\S\ref{sec:sign}, \S\ref{sec:ablation});
\item block forms for patterns that training leaves in checkpoints: unchanged values (a bitmap or gap list), one- or two-step moves (a byte code), float32 tensors holding 16-bit values, and low halves from a small dictionary formed by weight decay (\S\ref{sec:forms});
\item prediction of optimizer state across checkpoints from the optimizer's decay rule, found from the data, with a measured negative result on dense pre-training (\S\ref{sec:pred});
\item a per-block choice between a fast and a compact profile by a model of load time (\S\ref{sec:auto});
\item a coder 9--16$\times$ faster per thread than the figures reported for ULPack, at smaller sizes on all six of its benchmark rows, and an evaluation against FM-Delta, ZipNN, TensorDex and general-purpose compressors on one machine (\S\ref{sec:eval}).
\end{itemize}""")

a = s.index(r"\paragraph{Lossless coding of model tensors.}"); b = s.index(r"\paragraph{Lossy checkpoint and delta compression.}")
s = s[:a] + r"""\paragraph{Lossless coding against a reference.}
FM-Delta~\cite{fmdelta} maps floats to same-width integers, subtracts the base, and range-codes the sign of the difference and the position of its leading one with an adaptive model; the remaining bits are raw. It builds on fpzip~\cite{fpzip}.
ULPack~\cite{ulpack} codes rank distances (ordered-integer residuals) between checkpoints with a symbol of bit length and two further bits, in contexts from the reference exponent, with static interleaved rANS; it reports the best ratios we found on public checkpoint series, at 39--43\,MB/s per thread. Its Appendix~G evaluates differencing magnitudes and coding the sign transition separately, estimates a 0.13--1.41\% reduction, and does not adopt it.
ZipNN~\cite{zipnn} groups exponent bytes and entropy-codes them; in delta mode it XORs target and reference. ZipLLM/BitX~\cite{zipllm} combines tensor-level deduplication across a hub with XOR deltas and zstd. TensorDex~\cite{tensordex} adds similarity sketches to pick a base per tensor and a planner over FM-Delta-style and XOR codecs, and reports 70.5\% storage reduction on 2\,890 hub models. LMC~\cite{lmc} byte-groups snapshot differences with block Huffman coding and run-length coding. BitSnap~\cite{bitsnap} stores a packed bitmask of changed entries plus the changed values.
These systems choose a codec by data statistics or by stored size; none models load time, and none treats optimizer state as predictable.

\paragraph{Lossless coding of a single model.}
DFloat11~\cite{dfloat11}, ZipServ~\cite{zipserv}, ENEC~\cite{enec} and others entropy-code exponents for GPU or NPU decoding at about 70\% of the bfloat16 size. ZipServ and ENEC use fixed-width codes with in-order fallback or overflow buffers, the closest relatives of the on-GPU version format we sketch in \S\ref{sec:limits}.

\paragraph{Optimizer state.}
General-purpose GPU compressors reach about 1.06--1.11$\times$ on Adam moments~\cite{nvcomp}. ExCP~\cite{excp} and other checkpoint compressors that treat moments are lossy. We found no lossless method that predicts moments from the previous checkpoint.

""" + s[b:]

rep(r"""\section{Limitations}""", r"""\section{Limitations}
\label{sec:limits}""")

rep(r"""\bibitem{ulpack} \todo{authors}. ULPack. arXiv:2610.14184, 2026.""",
    r"""\bibitem{ulpack} \todo{author list}. ULPack. arXiv:2610.14184, 2026. Workshop on Neural Network Artifacts as a New Data Modality, NeurIPS 2026.
\bibitem{zipllm} \todo{author list}. ZipLLM: Efficient LLM storage via model-aware synergistic data deduplication and compression. NSDI 2026. arXiv:2505.06252.
\bibitem{tensordex} T. Lan, Z. Wang, Y. Zheng, Z. Su, J. Yang, Y. Cheng. TensorDex: A compact, tensor-centric storage system for modern AI models. SOSP 2026, pp.\ 379--394.
\bibitem{lmc} \todo{author list}. LMC. arXiv:2505.09810, 2025.
\bibitem{bitsnap} \todo{author list}. BitSnap. arXiv:2511.12376, 2025.
\bibitem{zipserv} \todo{author list}. ZipServ. ASPLOS 2026. arXiv:2603.17435.
\bibitem{enec} \todo{author list}. ENEC. ISCA 2026. arXiv:2604.03298.
\bibitem{nvcomp} NVIDIA. Cut checkpoint costs with about 30 lines of Python and NVIDIA nvCOMP. Technical blog, April 2026.""")
rep(r"""\bibitem{dfloat11} \todo{authors}. DFloat11. \todo{venue}.""", r"""\bibitem{dfloat11} \todo{author list}. DFloat11. NeurIPS 2025. arXiv:2504.11651.""")
rep(r"""\bibitem{excp} \todo{authors}. ExCP: Extreme LLM checkpoint compression. \todo{venue}.""", r"""\bibitem{excp} \todo{author list}. ExCP: Extreme LLM checkpoint compression via weight-momentum joint shrinking. ICML 2024.""")
rep(r"""\bibitem{deltazip} \todo{authors}. DeltaZip. \todo{venue}.""", r"""\bibitem{deltazip} \todo{author list}. DeltaZip. EuroSys 2025. arXiv:2312.05215.""")
rep(r"""Its Appendix~G evaluates a magnitude-space treatment""", r"""Its Appendix~G evaluates a magnitude-space treatment""") if r"Its Appendix~G evaluates a magnitude-space treatment" in s else None
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
