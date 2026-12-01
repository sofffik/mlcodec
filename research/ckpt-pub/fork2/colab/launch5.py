import subprocess
cmd = ("nohup bash -c 'VARIANTS=exact,T12mom200,T12mom400,mom400 EXPS=scratch TAG=_mom FIXED_STEPS=800 python /content/lossy_gpu4.py /content/out4 200 0' > /content/out4_run.log 2>&1 &")
subprocess.Popen(cmd, shell=True); print("keep-then-drop run started next to the ablation, own folder /content/out4")
