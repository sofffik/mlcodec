s = open("C:/tmp/ckpt-pub/fork2/colab/runner.py", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep('S = "fork2"; HERE', 'S = os.environ.get("RUNNER_SESSION", "fork2"); HERE')
rep('LOCAL = os.path.join(HERE, "runner_out");', 'LOCAL = os.path.join(HERE, os.environ.get("RUNNER_DIR", "runner_out"));')
rep('CODE = ["lossy_gpu5.py", "ft_home.py", "fused_opt.py", "test_fused.py"]', 'CODE = ["lossy_gpu5.py", "lossy_gpu6.py", "ft_home.py", "fused_opt.py", "test_fused.py", "moe_scratch.py", "bench_opt.py"]')
rep('"/content/fused_out/results.jsonl": "fused_results.jsonl"}', '"/content/fused_out/results.jsonl": "fused_results.jsonl", "/content/moe_out/results.jsonl": "moe_results.jsonl"}')
rep('"/content/fused_out/log.txt": "fused_log.txt"}', '"/content/fused_out/log.txt": "fused_log.txt", "/content/moe_out/log.txt": "moe_log.txt"}')
open("C:/tmp/ckpt-pub/fork2/colab/runner2.py", "w", encoding="utf-8", newline="\n").write(s)
print("runner2.py written")
