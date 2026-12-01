import subprocess
# after the scratch/finetune run and the ablation (two "==== all done" lines in /content/out/log.txt): the 7B home-card test
cmd = ("nohup bash -c 'while [ \"$(grep -c \"==== all done\" /content/out/log.txt)\" -lt 2 ]; do sleep 30; done; "
       "pip -q uninstall -y torchao > /content/pip3.log 2>&1; pip -q install peft bitsandbytes >> /content/pip3.log 2>&1; "
       "MODEL=Qwen/Qwen2.5-7B CAP_GB=24 STEPS=150 METHODS=full16,lora,qlora python /content/ft_home.py /content/ft_out' > /content/ft_7b.log 2>&1 &")
subprocess.Popen(cmd, shell=True); print("7B test queued after the two runs")
