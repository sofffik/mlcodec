# Round 60 predictions (written 2026-11-30 right after launch, before any result came back)
(a) Block law predicted from the reference too: the min and max of the reference values over the same weights almost give
    the small quant's law, so I expect the 16 non-code bytes of a Q4_K block to need ~4-7, taking a Q4_K_M file from
    ~12.9% to ~6-9% of its size.
(b) Chained reference (Q4 against Q6 instead of Q8): residual the same or slightly smaller (~0.05-0.10 bits/code), so a
    repo does not need one big reference - any neighbour works, which matters for serving.
(c) Re-quantising the repo's own F16 with llama-quantize: byte-identical for plain quants of the same llama.cpp version,
    NOT identical for importance-matrix quants (bartowski uses one). I expect the Qwen repo to reproduce and bartowski
    not to. If a repo reproduces, its quants cost ~0 next to the F16 and the whole idea gets much bigger.
