# Prior art for "a GGUF file as a function of files that are already on the Hub" (searched 2026-12-02, evening)

Two web searches only (queries: "deduplicate GGUF quantized models against original safetensors weights storage
compression model hub lineage"; "ZipLLM ... quantized GGUF derived from base model cross-format reconstruct").
This is a first look, not a survey.

Found
- modelDNA, arXiv 2607.10617 - lineage VERIFICATION from sampled weight fingerprints. It compares a quantised GGUF
  with its full-precision parent across formats, and it knows the row permutation the llama converter applies
  ("with that permutation reversed, a quantized copy compares against its full-precision parent with only
  quantization noise"; a Q4_K_M of Mistral-7B scores 0.998 against its bf16 parent, 0.003 against an unrelated model
  of the same shape). So two things built here today are NOT new as ideas: scoring relatedness from a sample of
  weights across formats (`rank_external`, `xscore_job.py`), and the fact that q / k rows are permuted.
  Not read in full yet - only the search summary.
- ZipLLM, NSDI 2026 (arXiv 2505.06252) - tensor-level deduplication plus BitX: XOR of a fine-tune against its base,
  same float type and shape, then zstd. Tensor boundaries are taken from safetensors or GGUF. The summaries found say
  nothing about predicting quantised codes from float weights or about rebuilding a GGUF float file from safetensors.
- gguf-clone (PyPI) - makes new quantisations using similar GGUF files as templates. A tool for producing quants, not
  for storing them.

Not found in these two searches
- storing a quantised GGUF file as (prediction from float weights + residual), exactly;
- storing a float GGUF file as a cast of the upstream safetensors, with the row order recovered;
- a container that names files of other repositories by hash instead of storing them.
"Not found in two searches" is not "does not exist" (memory rule: a negative search is not evidence).

What follows for the write-up: cite modelDNA for cross-format relatedness and the permutation; cite ZipLLM as the
storage baseline for same-format families; claim only the exact reconstruction and the measured sizes.
