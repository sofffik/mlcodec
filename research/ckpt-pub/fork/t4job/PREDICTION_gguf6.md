# Run 6: container v5 (seat per tensor) + the main session's law prediction, same 11 repos as run 3 - BEFORE the run
Run 3 (one reference file, no law): ALL 51.7 %. Expected per repo:
- standard repos (unsloth 15.6, Qwen3-ASR 21.1, bge 23.5, Qwen2.5-1.5B 24.7): law prediction takes the quants from
  5-9 % to 1-4 % of their size -> repos 12-20 % (the float seat itself, 66-84 %, is now most of what is left)
- ccore Qwen3.5-4B 94.1 -> 55-65 % (Q4_K_M from its own Q8_0; the Q8_0 seat stays ~96 % under zstd)
- Sharp-Spark 81.9 -> 45-60 % (Q5_K_XL served by Q6_K_XL)
- OmniVoice 50.4 -> 30-38 % (tokenizer quants from the tokenizer F32)
- gemma-4-E2B 59.1 -> 45-55 % (main model's finest file is Q3_K_L; IQ2/IQ3 files mostly IQ types we do not predict)
- HauhauCS 95.3 -> ~95 % (only one quant of the main model in the repo: nothing to predict from)
- Ternary-Bonsai 82.1 -> same (custom types)
- MiniCPM 48.9 -> 46-48 % (F16 seat dominates)
ALL 11: 38-45 %. Xet / zstd unchanged (81.0 / 82.6). Pack MB/s will DROP (law search), rebuild about the same.
