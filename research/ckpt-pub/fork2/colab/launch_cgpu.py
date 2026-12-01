import subprocess
subprocess.Popen("nohup bash -c 'cd /content && python /content/colab_cgpu.py /content/out_cgpu /content/cr; echo cgpu_done > /content/out_cgpu/done.txt' > /content/cgpu.log 2>&1 &", shell=True, cwd="/content"); print("started")
