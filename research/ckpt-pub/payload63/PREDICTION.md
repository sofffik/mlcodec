# Round 63 prediction (written 2026-11-30 before running)
Round 60b's "a quant cannot be rebuilt from the repo's F16" was an INVALID test: I used today's llama.cpp and no
importance matrix, while bartowski states release b3821 and publishes the imatrix in the same repo. With b3821 + his
imatrix I expect Q8_0 (no imatrix involved) to be byte-identical, and Q4_K_M / Q6_K to be either identical or differ only
in a few tensors (threading in the quantiser can change the search order). If they are identical, every quant in such a
repo costs ~0 bytes next to the F16 + imatrix (a recipe line), which is far beyond the 12.9% cross-quant figure.
