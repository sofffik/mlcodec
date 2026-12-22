# Earlier and similar work (searched on 2026-12-22)

The idea is not new. Switching full fine-tunes by a lossless difference that is decoded on the
card has been published, and so has changing live weights in place bit for bit. Each source below is marked:
**read** (paper text, code or pull request was read) or **summary** (abstract, search result
or an automatic page summary only). Numbers are the authors' own.

| Work | What it does | Difference from Versions | Source |
|---|---|---|---|
| [cmx](https://github.com/scaleapi/cmx), Nov-Dec 2026, MIT | Difference to the base in units of the last place, rANS, decoded by CUDA kernels. Archives on the card or in pinned RAM. A fine-tune takes 30.4-43.7 % of its size. | Closest work. Smaller archives. The base has to stay intact on the card, so the running version needs a second full buffer. | read |
| [Miles / Weight Teleportation](https://humansand.ai/blog/gpu-accelerated-weight-teleportation), Nov-Dec 2026 | XOR differences packed with nvCOMP, applied in place by a Triton kernel. | One live copy, like here. Measured on reinforcement-learning updates (0.085 % of weights changed), not on fine-tunes. A to B is two steps through the base. | docs read, blog as summary |
| [prime-rl pull request 4085](https://github.com/PrimeIntellect-ai/prime-rl/pull/4085), 2026 | One Triton kernel adds integer differences of the raw bits to the live weights. | Same way of applying. Sparse training updates only. | read |
| [NeMo-DCR](https://arxiv.org/abs/2610.08430), Oct 2026 | XOR masks applied on the card, decoded on the host. | Training updates only. | read |
| [TorchTitan RFC 6178](https://github.com/pytorch/torchtitan/issues/6178), 2026 | XOR and nvCOMP, applied on the card. | Training updates only. | read |
| [DeltaZip](https://arxiv.org/abs/2312.05215), EuroSys 2025 | Serves many full fine-tunes from compressed differences, up to 10x smaller. | Lossy. Requests for different fine-tunes can share a batch, which Versions cannot do. | summary |
| [ZipLLM / BitX](https://arxiv.org/abs/2505.06252) | XOR to the base and zstd, for storage. | No decoder on the card found. | partly read |
| FM-Delta, NeurIPS 2024 | Integer difference and a range coder, for storage. | Decoded on the CPU. | partly read |
| [DFloat11](https://arxiv.org/abs/2504.11651) | Lossless BF16 weights decoded on the card. | No base model used: about 68 % of a copy each. | summary |
| [ZipServ](https://arxiv.org/abs/2603.17435), ASPLOS 2026 | Fixed-width codes with escapes, decoded inside the matrix product. | Similar code layout, no differences between models. | summary |
| [vLLM sleep mode](https://docs.vllm.ai/en/latest/features/sleep_mode.html), Aegaeon, Prism, ServerlessLLM | Move uncompressed models between host and card. | No compression, any mix of models. | summary, partly read |
| S-LoRA, vLLM multi-LoRA | Keep thousands of adapters, mix them in one batch. | LoRA only. For LoRA fine-tunes this is the better choice. | summary |

## What was not found

No published measurement was found of this combination: lossless differences of full fine-tunes, one live copy
of the weights with no second copy of the base, and A to B in one pass of one fixed-width kernel. Direct A-to-B
differences for serving were not found either, though cmx accepts any file as its reference.

This is an engineering combination and not a new principle. About 20 web searches were made and code search on GitHub
mostly failed, so "not found" is weak evidence.

Do not claim: the first lossless switching of fine-tunes on a card, the first in-place switching, or the best ratio.
