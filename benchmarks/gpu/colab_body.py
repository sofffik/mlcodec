"""Runs on the Colab machine. Results are printed as JSON lines, so the saved log is the raw data."""
import os, re, subprocess, sys
NAME, COMMIT, FAMS = "@NAME@", "@COMMIT@", "@FAMILIES@".split(",")
smoke = os.path.exists("/content/%s_smoke" % NAME)
log = open("/content/%s.log" % NAME, "a", buffering=1)


def sh(cmd, limit=3600):
    log.write("$ " + cmd + "\n")
    r = subprocess.run(["bash", "-lc", cmd + " 2>&1"], stdout=log, timeout=limit)
    log.write("[exit %d]\n" % r.returncode)
    return r.returncode


sh("nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,driver_version --format=csv; nproc; free -g | head -2")
sh("rm -rf /content/v && git clone -q -b mlcodec-versions https://github.com/sofffik/mlcodec /content/v && cd /content/v && git checkout -q %s && git log --oneline -1" % COMMIT)
sh("cd /content/v && pip install -q '.[test,safetensors]' triton peft && (pip install -q nvidia-nvcomp-cu13 || pip install -q nvidia-nvcomp-cu12); pip list | grep -i -E '^(torch|triton|transformers|peft|nvidia-nvcomp|mlcodec)'")
sh("mkdir -p /content/b && cp -r /content/v/benchmarks/gpu /content/b/ && cp -r /content/v/tests /content/v/benchmarks /content/v/examples /content/v/docs /content/v/*.md /content/v/pyproject.toml /content/b/ ; cd /content/b && python -c 'import mlcodec_versions as m; print(m.__file__, m._native)'")
# The published competitor, pinned. Its CUDA library is built for this card (sm_89 = L4, sm_75 = T4).
sh("rm -rf /content/cmx && git clone -q https://github.com/scaleapi/cmx /content/cmx && cd /content/cmx && git checkout -q 3b6af0f63cb1f17165a46df24957d5a4b9ffef81"
   " && export PATH=$PATH:/usr/local/cuda/bin && make -s CC=gcc cmx"
   " && make -s CUDA=1 CUDA_ARCH=sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d . | head -1) libcmxgpu.so && ls -la cmx libcmxgpu.so")
env = "cd /content/b && CMX_DIR=/content/cmx HF_HUB_DISABLE_PROGRESS_BARS=1 "
if smoke:
    sh(env + "python gpu/run.py --family smol_smoke --out s.jsonl --switches 10 --many 50 --rounds 1 --plan 1x1x4,4x1x4")
    sh(env + "python gpu/lora.py --family smol360 --out s.jsonl")
else:
    if "tests" in FAMS: sh(env + "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs -p no:cacheprovider tests")
    for fam in FAMS:
        if fam.startswith("lora:"): sh(env + "python gpu/lora.py --family %s --out r.jsonl" % fam[5:])
        elif fam != "tests": sh(env + "python gpu/run.py --family %s --out r.jsonl" % fam)
log.write("ALLDONE\n")
open("/content/%s.done" % NAME, "w").write("done")
