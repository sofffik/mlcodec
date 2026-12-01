import subprocess, sys
cmd = ("cd /content && (while ! grep -q 'ALL DONE' /content/card2_results.txt 2>/dev/null; do sleep 30; done; "
       "%s /content/moe_delta.py mlabonne/Beyonder-4x7B-v3 mistralai/Mistral-7B-v0.1; "
       "rm -rf /root/.cache/huggingface/hub/models--mlabonne--Beyonder-4x7B-v3; "
       "%s /content/moe_delta.py mlabonne/phixtral-4x2_8 microsoft/phi-2) > /content/moe.log 2>&1" % (sys.executable, sys.executable))
subprocess.Popen("nohup bash -c \"%s\" > /dev/null 2>&1 &" % cmd, shell=True); print("queued")
