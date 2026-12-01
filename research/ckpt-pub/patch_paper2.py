p = "C:/tmp/mlcodec-pkg/paper/mlcodec.tex"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b)
rep(r"""\item a coder 9--16$\times$ faster per thread than the figures reported for ULPack,""",
    r"""\item a coder 9--16$\times$ faster per thread than the figures reported for ULPack (measured on different machines),""")
rep(r"""The compact profile therefore codes, for blocks of at least 4096 values, a wider symbol: whether the sign differs from the reference, the bit length of $z' = \mathrm{zigzag}(|t| - |r|)$, and the two bits below its leading one, again in the context of the reference's exponent class; the remaining bits of $z'$ are raw.
The two extra bits are far from uniform in practice, and a sign change costs about as much as the change in magnitude.""",
    r"""The compact profile therefore codes, for blocks of at least 4096 values, a wider symbol: whether the sign differs from the reference, the bit length of $z' = \mathrm{zigzag}(|t| - |r|)$, and the two bits below its leading one, again in the context of the reference's exponent class; the remaining bits of $z'$ are raw.
Bit length plus two further bits is the symbol of ULPack~\cite{ulpack}; the difference is that we form it from the magnitude difference and add a sign-change flag, so a sign change costs about as much as the change in magnitude.""")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
