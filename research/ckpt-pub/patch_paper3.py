p = "C:/tmp/mlcodec-pkg/paper/mlcodec.tex"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b)

# contributions: the ideas that were missing
rep(r"""\item a per-block choice between a fast and a compact profile by a model of load time (\S\ref{sec:auto});""",
r"""\item a per-block choice between a fast and a compact profile by a model of load time (\S\ref{sec:auto});
\item exact recovery of the rule that generated stored values---16-bit numbers carried in float32, low halves fixed by repeated weight decay, optimizer moments decayed by a known factor---as a general principle that also applies outside machine learning (\S\ref{sec:recovery});
\item references of another float type (a bfloat16 fine-tune coded against a float32 base, and the reverse), converted with one rounding rule so every machine builds the same reference (\S\ref{sec:refcast});
\item a format for keeping many fine-tunes of one base on one GPU without a decoder, rebuilt bit-exactly with plain tensor arithmetic (\S\ref{sec:gpu});""")

# method: two new subsections before "Choosing a profile per block"
rep(r"""\subsection{Choosing a profile per block}""",
r"""\subsection{Exact recovery of generating rules}
\label{sec:recovery}
Several of the forms above share one idea: values stored at full width are often an exact function of fewer bits, and the coder should store the bits and the rule, not the values.
A float32 tensor converted from bfloat16 holds 16 bits of information; weights never reached by gradients hold their initial 16-bit value times $c^N$; an Adam second moment without gradient is the old value times $\beta_2^K$.
In each case the writer searches for the rule on a sample, verifies it bit for bit, records it, and codes only what the rule does not explain; the reader replays the rule with single IEEE operations.
The same principle recovered the 16-bit packing of ARCO-ERA5 weather fields (4.7--8.9 bits per value against 14--26 stored), counters divided by a shared window in server metrics (28\% smaller than pcodec on 18 held-out servers), and the step structure of the Silesia \texttt{sao} file (2.11\,MB against 3.52\,MB for a trained OpenZL); these are reported separately.

\subsection{References of another float type}
\label{sec:refcast}
Fine-tunes are often published in a different float type than their base (bfloat16 against a float32 base, or float16 against bfloat16). The writer converts the reference to the target's type---widening exactly, narrowing by round-to-nearest-even with infinities and NaNs kept---and records the reference type; the reader performs the same conversion. A float16 fine-tune of a bfloat16 base then takes 18.3\% instead of being coded without a reference (Table~\ref{tab:ft}, \emph{smol-sft-test}).

\subsection{Choosing a profile per block}""")

# GPU section: method + evaluation
rep(r"""\subsection{Weights alone}""",
r"""\subsection{Many fine-tunes of one base on one GPU}
\label{sec:gpu}
For serving, the base stays resident on the GPU and each further version is kept as a ladder of fixed-width streams of ordered-integer steps (1, 2, 4, 8 or 16 bits per value): every value has a short code, and a value that does not fit takes the next entry of the next wider stream, in order, so no positions are stored. Tensors identical to the base take nothing. The GPU adds or removes a version with plain tensor arithmetic (unpack, ordered fill, add), bit-exactly in both directions. The ladder per model is the cheapest of the 16 combinations of rungs, chosen from step counts.
\begin{table}[t]\centering\small
\caption{Versions beside one base on one GPU (weights only, 5\% kept free), all rebuilt and checked bit for bit.}
\label{tab:gpu}
\begin{tabular}{llcc}
\toprule
Base & GPU & Full copies & Ladder versions\\
\midrule
SmolLM2-360M & T4 16\,GB & 19 & 33--158\\
Qwen2.5-0.5B & T4 16\,GB & 14 & 23--81\\
Qwen2.5-1.5B & T4 16\,GB & 3 & 10\\
\bottomrule
\end{tabular}
\end{table}
A version takes 12.3--59.0\% of a full copy for the SmolLM2 fine-tunes, 40.9\% for Qwen2.5-7B-Instruct and 61.1\% for Qwen2.5-7B-Instruct-1M; continued pre-training (Coder, Math) gains nothing. Switching is slower than uploading a ready copy from pinned host memory (2.8\,s vs.\ 1.3\,s at 7B on an L4): the gain is density, not switching speed. A fused kernel and a planner that places each part of a model in the cheapest of GPU, host-memory and storage tiers are future work; a placement model from measured constants predicts a 1.2--1.3$\times$ gain only when the GPU holds 25--60\% of the model.

\subsection{Weights alone}""")

# limitations + future work: lossy companion and in-training state
rep(r"""Results on models above 7B parameters are limited to the BLOOM shards of Table~\ref{tab:ulpack}.""",
r"""Results on models above 7B parameters are limited to the BLOOM shards of Table~\ref{tab:ulpack}.

\paragraph{Future work.} Two directions build on the same machinery. (i) A lossy companion for resumable checkpoints: rounding the change since the previous checkpoint to a step chosen per tensor from the optimizer's second moment, in closed loop, with the damage to training predicted in advance to within about a factor of two; first measurements on Pythia models show fine-tuning keeps 97.7--99.8\% of its progress with 16-bit weights and a compact optimizer state, while training from scratch loses about 8\%. (ii) Keeping optimizer state compressed during training, since values without gradient are a known function of their last value and the steps since.""")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
