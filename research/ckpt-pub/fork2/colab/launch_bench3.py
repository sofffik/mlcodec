import subprocess
cmd = ("cd /content; python /content/test_fused.py /content/fused_out 1 > /content/jobs/fused1b.log 2>&1; VARIANTS=amp,bwd16,cpt_py,cpt_k2,cpt_k1 python /content/bench_opt.py /content/bench_out3 time; echo bench3_done >> /content/jobs/done_side.txt")
subprocess.Popen("nohup bash -c '" + cmd + "' > /content/jobs/bench3.log 2>&1 &", shell=True, cwd="/content"); print("started")
