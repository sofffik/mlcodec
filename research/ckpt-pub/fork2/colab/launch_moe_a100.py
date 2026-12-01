import subprocess
cmd = ("cd /content; for j in 'DATA=edu SEEDS=11' 'DATA=wiki SEEDS=12' 'DATA=edu SEEDS=12'; do env $j STEPS=600 python /content/moe_scratch.py /content/moe_out; done; echo moe_all_done >> /content/jobs/done_side.txt")
subprocess.Popen("nohup bash -c \"" + cmd + "\" > /content/jobs/moe_a100.log 2>&1 &", shell=True, cwd="/content"); print("MoE jobs started on the A100")
