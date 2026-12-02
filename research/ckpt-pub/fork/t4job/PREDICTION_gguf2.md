# GGUF repo mode, C path, 10 repos picked by rule from the Hub survey + unsloth/Qwen3.5-0.8B-GGUF - prediction BEFORE the run (2026-12-01)
Ours, % of repo bytes: repos with an F16 and llama.cpp K/legacy/IQ4 quants 15-30 % (Qwen 18.6 %, bartowski 29.3 % measured
earlier); repos with ternary / unusual types (Ternary-Bonsai, ASR, voice) 40-80 % (types we do not predict go to zstd);
embedding repo with few files 50-70 % (mostly the F16 itself). All 11 combined: 25-40 %.
Xet emulation (CDC + chunk dedup + BG4-LZ4): 85-99 % (dedups only byte-identical chunks, so identical tensors across files
give some; quantised data does not compress). zstd-9 long window: 80-95 %.
Speed (Colab CPU, C path, threads): pack 80-250 MB/s, rebuild 100-300 MB/s; the F16 reference (mlcodec) and disk bound it.
Decision: ours <= 40 % on the mix and >= 2.5x better than Xet -> C path is the product core, next is the 4-runner round
and the merge; a repo far above prediction -> find which type costs before anything else.
