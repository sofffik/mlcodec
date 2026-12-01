s = open("C:/tmp/ckpt-pub/fork2/colab/runner2.py", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep('"moe_scratch.py", "bench_opt.py"]', '"moe_scratch.py", "bench_opt.py", "big_scratch.py"]')
rep('"/content/moe_out/results.jsonl": "moe_results.jsonl"}', '"/content/moe_out/results.jsonl": "moe_results.jsonl", "/content/big_out/results.jsonl": "big_results.jsonl", "/content/big_out/curve.jsonl": "big_curve.jsonl"}')
rep('"/content/moe_out/log.txt": "moe_log.txt"}', '"/content/moe_out/log.txt": "moe_log.txt", "/content/big_out/log.txt": "big_log.txt"}')
open("C:/tmp/ckpt-pub/fork2/colab/runner3.py", "w", encoding="utf-8", newline="\n").write(s)
open("C:/tmp/ckpt-pub/fork2/colab/jobs_big.txt", "w", encoding="utf-8", newline="\n").write(
"# Pythia-1b architecture from scratch, 4000 steps x 8 x 512 tokens, arms exact / T12m8 (2 seeds each), then T12m8rc\n" +
"".join("big_%s_%d|ARM=%s SEED=%d STEPS=4000 python /content/big_scratch.py /content/big_out\n" % (a, s_, a, s_) for a, s_ in (("exact", 11), ("T12m8", 11), ("exact", 12), ("T12m8", 12), ("T12m8rc", 11), ("T12m8rc", 12))))
print("runner3.py and jobs_big.txt written")
