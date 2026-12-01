"""Writes mlcodec_memtest.ipynb. Every cell imports what it needs and hardcodes its own paths; each scenario's output is
appended to Drive the moment it finishes (lesson of the lost Colab run)."""
import json, sys
D = "/content/drive/MyDrive/mlcodec_colab"
c1 = f'''# 1. Drive, machine, package
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, shutil, sys
D = "{D}"; W = "/content/mlw"; os.makedirs(W, exist_ok=True); os.makedirs(D + "/results", exist_ok=True)
for name in ("mlcodec_src.tar.gz", "memtest.py"):
    assert os.path.exists(D + "/" + name), "missing on Drive: " + name
    shutil.copy(D + "/" + name, W + "/" + name)
shutil.rmtree(W + "/pkg", ignore_errors=True); os.makedirs(W + "/pkg")
subprocess.run(["tar", "-xzf", W + "/mlcodec_src.tar.gz", "-C", W + "/pkg"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", W + "/pkg", "psutil"], capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-600:])
import psutil, torch, mlcodec
info = "mlcodec %s | torch %s | %d CPU threads | RAM %.1f GB | disk free %.0f GB | GPU: %s" % (mlcodec.__version__, torch.__version__, os.cpu_count(), psutil.virtual_memory().total / 1e9,
    shutil.disk_usage("/content").free / 1e9, torch.cuda.get_device_name(0) + " %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else "none")
print(info); open(D + "/results/machine.txt", "w").write(info + "\\n")
'''
c2 = f'''# 2. Memory of saving a checkpoint: five ways, tensors in RAM and on the GPU. Each result goes to Drive at once.
import os, subprocess, sys, time, psutil, torch
D = "{D}"; W = "/content/mlw"; OUT = D + "/results/memtest.txt"
ram = psutil.virtual_memory().total / 1e9
M_cpu = int(min(666, max(40, ram / 6.5 * 1000 / 12)))              # checkpoint of about RAM / 6.5, at most 8 GB
runs = [(sc, M_cpu, "cpu") for sc in ("plain", "single", "writer", "lightning", "fromfile")]
if torch.cuda.is_available():
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    M_gpu = int(min(M_cpu, vram / 2.2 * 1000 / 12))                 # state + gradients must fit on the card
    runs += [(sc, M_gpu, "cuda") for sc in ("plain", "single", "writer", "lightning", "fromfile")]
open(OUT, "a").write("\\n=== run started %s, RAM %.1f GB ===\\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), ram))
for sc, M, dev in runs:
    t0 = time.time(); r = subprocess.run([sys.executable, W + "/memtest.py", sc, str(M), W, dev], capture_output=True, text=True)
    text = r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "%s on %s (%d M parameters): FAILED rc=%d %s" % (sc, dev, M, r.returncode, r.stderr[-400:])
    print(text, "\\n   (%.0f s)" % (time.time() - t0)); open(OUT, "a").write(text + "\\n")
print("\\nsaved to", OUT, "-", os.path.getsize(OUT), "bytes")
'''
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["mlcodec: memory needed to save a checkpoint. Run both cells (Runtime > Run all). Results are written to Drive: mlcodec_colab/results/"]}] +
               [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(keepends=True)} for c in (c1, c2)]}
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1); print("notebook written")
