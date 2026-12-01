"""Replay log vs in-memory checkpoints at scale: arithmetic from MEASURED (ours, laptop) and PUBLISHED constants.
Nothing here ran on a cluster. Every constant is labelled M (measured by us), P (published, source given) or A (assumed)."""
# ---- constants -------------------------------------------------------------------------------------------------
FULL_B   = 12.0     # A: fp32 master + m + v per param (the bf16 working copy can be rebuilt, so not counted)
LOG_B    = 1.142    # M: our step file, bytes/param (Pythia-160m, A100 torch 2.14 fused AdamW, 1/16 sample, 99.3% bf16 grads)
REPLAY   = 461e6    # M: C replay, params/s on the laptop with 8 threads (memory-bound, ~13 GB/s); 177e6 on one thread
ENCODE   = 60e6     # M: encode_step (replay + coding), params/s on the laptop with 8 threads (0.17 s per 10.1 M)
REPLICAS = 2        # P: Gemini keeps m = 2 copies, 1 local + 1 remote (SOSP'23 sec. 5.3, 7.2)
NIC      = 50e9     # P: 400 Gbps per GPU (Llama 3 sec. 3.3.1; AWS p5 3200 Gbps / 8 GPUs)
HOST_RAM = 2e12 / 8 # P: DGX H100 / p5: 2 TB host RAM per 8 GPUs -> 250 GB per GPU
PRICE    = 6.88     # P: AWS p5.48xlarge $55.04/h on demand us-east-1 (pricing file 2026-11-24) / 8 GPUs
FAIL_16K = 419 / 54 # P: Llama 3: 419 unexpected interruptions in 54 days on 16k H100 -> 7.76 per day; scaled with GPU count
RESTART  = 600.0    # P: Gemini sec. 7.3: one failure costs ~7 min (software) to ~12 min (hardware) in all; 10 min used
FLOPS    = 400e12   # A: effective H100 throughput (~40% MFU of 989 TFLOP/s bf16 dense)
N_STORE  = 100      # P: ByteCheckpoint evaluation saves every 100 steps (CheckFreq sustains 83-238 iterations)
N_FULL   = 100      # A: our full checkpoint interval for the base+log design (b2)
CASES = [("7B", 7e9, 1024, 4e6), ("7B", 7e9, 16384, 16e6), ("70B", 70e9, 1024, 4e6), ("70B", 70e9, 16384, 16e6)]   # A: tokens/step

rows = []
for name, P, G, T in CASES:
    shard = P / G; step = 6 * P * T / (G * FLOPS); fails = FAIL_16K * G / 16384
    def lost_gpuh(lost_steps, extra_s=0.0): return G * (RESTART + lost_steps * step + extra_s) / 3600
    # (a) Gemini: in-memory, every step, 2 replicas
    a = dict(lost=lost_gpuh(0.5), net=FULL_B * shard * (REPLICAS - 1), ram=FULL_B * shard * REPLICAS, restore=3.0)
    # (s) storage checkpoint every N_STORE steps (ByteCheckpoint-style), for reference
    s = dict(lost=lost_gpuh(N_STORE / 2), net=FULL_B * shard / N_STORE, ram=FULL_B * shard, restore=None)
    # (b1) ours, rolling replica: the peer applies each step log to its copy (CPU replay every step on the receiving host)
    b1 = dict(lost=lost_gpuh(0.5), net=LOG_B * shard * (REPLICAS - 1), ram=FULL_B * shard * REPLICAS, restore=3.0,
              host_cpu=shard / REPLAY, writer=shard / ENCODE)
    # (b2) ours, base + log: full every N_FULL steps + per-step log; restore replays N_FULL/2 steps on average
    rep = (N_FULL / 2) * shard / REPLAY
    b2 = dict(lost=lost_gpuh(0.5, rep), net=(LOG_B + FULL_B / N_FULL) * shard * (REPLICAS - 1),
              ram=(FULL_B + N_FULL * LOG_B) * shard * REPLICAS, restore=3.0 + rep, writer=shard / ENCODE)
    rows.append((name, G, shard, step, fails, a, s, b1, b2))

def gb(x): return "%.2f GB" % (x / 1e9) if x >= 1e8 else "%.0f MB" % (x / 1e6)
print("| model, GPUs | shard / rank | step (A) | failures / day | variant | lost per failure, GPU-h | network per step per rank (% of 400 Gbps over the step) | host RAM per rank (% of 250 GB) | restore | $ lost per day |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, G, shard, step, fails, a, s, b1, b2 in rows:
    for lab, v in (("(a) Gemini in-memory, every step", a), ("(s) storage every %d steps" % N_STORE, s), ("(b1) ours, rolling replica", b1), ("(b2) ours, base + log", b2)):
        pct = 100 * v["net"] / (NIC * step)
        rs = "~3 s + restart" if lab.startswith("(a)") or lab.startswith("(b1)") else ("load + restart" if v["restore"] is None else "%.0f s + restart" % v["restore"])
        extra = ""
        if "writer" in v: extra = " (writer CPU %.2f s/step = %.0f%% of the step%s)" % (v["writer"], 100 * v["writer"] / step, ", receiver replay %.2f s" % v["host_cpu"] if "host_cpu" in v else "")
        print("| %s, %dk | %.1f M | %.2f s | %.2f | %s | %.0f | %s (%.2f%%)%s | %s (%.1f%%) | %s | $%s |" % (
            name, G // 1024, shard / 1e6, step, fails, lab, v["lost"], gb(v["net"]), pct, extra, gb(v["ram"]), 100 * v["ram"] / HOST_RAM, rs,
            format(round(v["lost"] * fails * PRICE), ",")))
print()
for name, G, shard, step, fails, a, s, b1, b2 in rows:
    run_day = G * 24 * PRICE
    print("%s on %dk GPUs: run costs $%s/day; restarts alone $%s/day (%.1f%%); storage-every-100 minus Gemini = $%s/day (%.2f%% of the run); b1 minus Gemini = $0, b2 minus Gemini = $%s/day" % (
        name, G // 1024, format(round(run_day), ","), format(round(G * RESTART / 3600 * fails * PRICE), ","), 100 * RESTART * fails / 86400,
        format(round((s["lost"] - a["lost"]) * fails * PRICE), ","), 100 * (s["lost"] - a["lost"]) * fails * PRICE / run_day, format(round((b2["lost"] - a["lost"]) * fails * PRICE), ",")))
