import os, subprocess, sys
os.makedirs("/content/cr", exist_ok=True)
for f in ("replay.c", "creplay.py"): os.replace("/content/" + f, "/content/cr/" + f)
job = r'''set -x
PY=%s
mkdir -p /content/out
$PY /content/colab_cgpu.py /content/out /content/cr
OPTKIND=fused $PY /content/train_capture2.py /content/cap214 30 2 && $PY /content/cmp_capture.py /content/cap214 /content/cr /content/out small_torch214 >> /content/out/results.txt 2>&1
rm -rf /content/cap214
pip install --quiet --target /content/t25 "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121 > /content/t25.log 2>&1
PYTHONPATH=/content/t25 OPTKIND=fused $PY /content/train_capture2.py /content/cap251 30 2 && PYTHONPATH=/content/t25 $PY /content/cmp_capture.py /content/cap251 /content/cr /content/out small_torch251 >> /content/out/results.txt 2>&1
echo ALLFINISHED
''' % sys.executable
open("/content/job.sh", "w").write(job)
subprocess.Popen("nohup bash /content/job.sh > /content/job.log 2>&1 &", shell=True); print("full run started")
