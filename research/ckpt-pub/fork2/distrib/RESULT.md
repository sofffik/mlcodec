# Replay log vs in-memory checkpoints at scale - result (2026-11-29)
Measured (laptop i5-12450HX, measure_replay.py, A100 Pythia-160m capture, 1/16 sample = 10.1 M params, step 22):
C replay = GPU 100.0000% w/m/v; step file 1.142 B/param (1.118 with exactly-bf16 grads); encode 0.25 s (1 thr) /
0.17 s (8 thr); decode 0.25 / 0.16 s; replay 177 M params/s on one thread, 461 M/s on 8 (memory-bound, ~13 GB/s).
(A first run on the first 2.5 M values gave 0.158 B/param: those were embedding rows whose gradients are mostly zero -
not representative; discarded.)
Published constants: see compare.py header (Gemini SOSP'23, ByteCheckpoint NSDI'25, CheckFreq FAST'21, JIT EuroSys'24
abstract only, Llama 3 sec. 3.3.4, AWS p5 price 2026-11-24, DGX H100 spec). Table: compare_out.md.
Simulated, not measured: everything at cluster scale (no multi-node cluster); step times from 6PT/(G x 400 TFLOP/s);
failures scaled linearly with GPU count from Llama 3; restart 10 min from Gemini's 7-12 min; host CPU speed = laptop.
Findings:
1. Lost work per failure: equal for Gemini (every step) and ours (<= 1 step). The failure cost is the restart (10 min x
   all GPUs): 5.4% of the run at 16k GPUs; checkpoint frequency changes it by <= 0.46% (storage every 100 steps vs every step).
2. Network: Gemini's per-step copy is 0.1-0.4% of a 400 Gbps NIC over the step; ours 0.01-0.04%. Not a bottleneck -> $0.
3. RAM: rolling-replica design (receiver applies each log) = Gemini's RAM; base+log design costs 7-10x more RAM.
4. Cost against us: writer CPU 0.07-1.14 s per step per rank on 8 laptop threads = 7-28% of the step time.
5. Prediction check: held on 1, 2, 6; the writer CPU load was bigger than my "fine" (28% at 1k ranks).
Verdict: no company would pay for this to replace in-memory checkpointing. The only defensible use: storing EVERY step
off-cluster for audit / bit-exact reproduction (1.14 vs 12 B/param per step), not failure recovery.
