import subprocess
# after the first run prints "==== all done", run the post-mortem: which single change makes T16 fall behind from scratch
cmd = ("nohup bash -c 'while ! grep -q \"==== all done\" /content/out/log.txt; do sleep 30; done; "
       "VARIANTS=exact,W16,M0,VF,T16m8 EXPS=scratch TAG=_ablation python /content/lossy_gpu2.py /content/out 60 0' "
       "> /content/out/run2.log 2>&1 &")
subprocess.Popen(cmd, shell=True)
print("queued the post-mortem run after the first one")
