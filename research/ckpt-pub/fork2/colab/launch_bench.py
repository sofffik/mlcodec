import subprocess
cmd = ("cd /content; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader > /content/bench_out_gpu_before.txt; "
       "for v in adamw32 amp bwd16 cpt_py cpt_k2 cpt_k1 cpt_k0; do python /content/bench_opt.py /content/bench_out mem $v; done; "
       "python /content/bench_opt.py /content/bench_out time; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader >> /content/bench_out_gpu_before.txt; echo bench_done >> /content/jobs/done_side.txt")
subprocess.Popen("nohup bash -c '" + cmd + "' > /content/jobs/bench.log 2>&1 &", shell=True, cwd="/content"); print("bench started")
