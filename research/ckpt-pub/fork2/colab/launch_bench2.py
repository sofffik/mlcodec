import subprocess
cmd = ("cd /content; VARIANTS=amp,bwd16,cpt_py,cpt_k2,cpt_k1 python /content/bench_opt.py /content/bench_out time; echo bench2_done >> /content/jobs/done_side.txt")
subprocess.Popen("nohup bash -c '" + cmd + "' > /content/jobs/bench2.log 2>&1 &", shell=True, cwd="/content"); print("timing run started")
