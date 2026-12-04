#!/usr/bin/env bash
# free public 4-core runner, jobs of the "finish" branch. Nothing sensitive may go to the job log: the workflow sends stdout into the encrypted result.
MODE=$1; ID=$2; cd "$(dirname "$0")"; W=$PWD
sudo mkdir -p /mnt/work && sudo chown "$USER" /mnt/work; export WORK=/mnt/work
echo "mode $MODE job $ID | $(date -u +%FT%TZ) | $(nproc) cpus | $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) | $(python -V) | free GB: / $(df -BG --output=avail / | tail -1) /mnt $(df -BG --output=avail /mnt | tail -1)"
python -m pip install -q numpy zstandard psutil gguf huggingface_hub > pip.log 2>&1 || tail -3 pip.log
mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && python -m pip install -q ./pkg > pip2.log 2>&1 || tail -5 pip2.log
python -c "import mlcodec, mlcodec.ints as i; print('mlcodec', mlcodec.__version__, 'integer coder', i.available())"
if [ "$MODE" = "gp" ]; then
  python -m pip install -q ggufpacker > pip3.log 2>&1 || tail -5 pip3.log
  echo "$(ggufpacker --version 2>&1 | head -1) | $(python -m pip show ggufpacker 2>/dev/null | grep -i '^license\|^version' | tr '\n' ' ')"
  python gp_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-700 | tail -400
elif [ "$MODE" = "m1112" ]; then
  clang --version | head -1
  python m1112_job.py 2>&1 | grep -v Warn | cut -c1-400 | tail -300
elif [ "$MODE" = "rec" ]; then
  BUDGET_MIN=60 python rec_job.py 2>&1 | grep -a "^REC\|^AFF\|Traceback\|Error" | cut -c1-400 | tail -400
elif [ "$MODE" = "reclm" ]; then
  REC_ONLY_LM=1 BUDGET_MIN=60 python rec_job.py 2>&1 | grep -a "^REC\|^AFF\|Traceback\|Error" | cut -c1-400 | tail -200
elif [ "$MODE" = "ulp" ]; then
  python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu > pipu.log 2>&1 || tail -3 pipu.log
  python -m pip install -q zipnn > /dev/null 2>&1
  WITH_ULP=1 NO_FMD=1 NO_ZIPNN=1 BUDGET_MIN=320 python fmd_job.py "$ID" 2>&1 | grep -av "Warning\\|warn(" | cut -c1-560
elif [ "$MODE" = "zdiag" ]; then
  python -m pip install -q zipnn > /dev/null 2>&1
  python zdiag_job.py 2>&1 | grep -a "^ZD\|Traceback\|Error" | cut -c1-400
elif [ "$MODE" = "zmeth" ]; then
  python -m pip install -q zipnn > /dev/null 2>&1
  python zmeth_job.py 2>&1 | grep -a "^ZM\|Traceback\|Error" | cut -c1-300
elif [ "$MODE" = "zn" ]; then
  python -m pip install -q zipnn torch --extra-index-url https://download.pytorch.org/whl/cpu > pipz.log 2>&1 || tail -3 pipz.log
  BUDGET_MIN=320 python zn_job.py "$ID" 2>&1 | grep -av "Warn" | cut -c1-300 | tail -400
elif [ "$MODE" = "jx" ]; then
  clang --version | head -1; python -m pip install -q zipnn > /dev/null 2>&1
  python jx_job.py 2>&1 | grep -v Warn | cut -c1-520 | tail -120
elif [ "$MODE" = "f14" ]; then
  clang --version | head -1
  python f14_job.py 2>&1 | grep -v Warn | cut -c1-400 | tail -60
elif [ "$MODE" = "claims" ]; then
  cp claims_job.py pkg/ && ( cd pkg && python - <<'PYEOF'
import sys; sys.argv = ["claims_job.py"]; sys.path.insert(0, ".")
import runpy; runpy.run_path("claims_job.py", run_name="__main__")
PYEOF
  ) 2>&1 | cut -c1-300 | tail -40
elif [ "$MODE" = "fmd" ]; then
  sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc > /dev/null 2>&1
  python -m venv env && . env/bin/activate
  for i in 1 2 3; do python -m pip install --quiet "numpy<2" "cython<3" setuptools wheel zstandard safetensors zipnn tqdm psutil > pipf.log 2>&1 && break; echo "pip attempt $i failed: $(tail -1 pipf.log | cut -c1-160)"; sleep 20; done
  python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
  python -m pip install -q ./pkg > pip4.log 2>&1 || tail -5 pip4.log
  python -c "import numpy, Cython, torch, mlcodec; print('numpy', numpy.__version__, 'cython', Cython.__version__, 'torch', torch.__version__, 'mlcodec', mlcodec.__version__)"
  git clone --quiet --depth 1 https://github.com/ningwanyi/FM-Delta.git fmdelta
  ( cd fmdelta && cython -3 --fast-fail --cplus ./fmd.pyx > cy.log 2>&1; echo "cython exit $?"; python setup.py build_ext --inplace > inst.log 2>&1; echo "build exit $?"; grep -a -m5 "error" inst.log | cut -c1-200; ls fmd*.so 2>/dev/null )
  echo "FM-Delta commit: $(cd fmdelta && git rev-parse --short HEAD)"
  mkdir -p /mnt/work/fmd && cp fmdelta/fmd*.so /mnt/work/fmd/ 2>/dev/null
  ( cd /mnt/work/fmd && python -c "import fmd, numpy as np; b=np.arange(8,dtype=np.float16); c=fmd.compress_param(b, b+np.float16(0.5)); print('FM-Delta import ok', len(c), bool((fmd.decompress_param(c, b)==b+np.float16(0.5)).all()))" 2>&1 | tail -1
    PYTHONPATH=/mnt/work/fmd REQUIRE_FMD=1 NO_ZIPNN=1 BUDGET_MIN=320 python "$W/fmd_job.py" "$ID" 2>&1 | grep -av "Warning\|warn(" | cut -c1-520 )
elif [ "$MODE" = "td" ]; then
  sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc > /dev/null 2>&1
  rustc --version 2>/dev/null || { curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y > /dev/null 2>&1; source "$HOME/.cargo/env"; rustc --version; }
  git clone --quiet --depth 1 https://github.com/ds2-lab/TensorDex.git td && echo "TensorDex commit: $(cd td && git rev-parse --short HEAD) | licence: $(ls td | grep -i licen | xargs)"
  ( cd td && python -m pip install --quiet . > ../td_install.log 2>&1; echo "install exit $?"; tail -2 ../td_install.log | cut -c1-200 )
  command -v tensordex || echo "no tensordex command"
  python td_job.py 2>&1 | grep -v Warn | cut -c1-700 | tail -300
elif [ "$MODE" = "phase" ]; then
  clang --version | head -1
  python -m pip install -q zipnn torch --extra-index-url https://download.pytorch.org/whl/cpu > pipp.log 2>&1 || tail -3 pipp.log
  python -c "import importlib.metadata as m; print('zipnn', m.version('zipnn'))" 2>&1 | tail -1
  PH_SETS="$ID" python phase_job.py 2>&1 | grep -a "^PH\|ALL DONE\|Traceback\|Error" | cut -c1-400
elif [ "$MODE" = "tests" ]; then
  for t in pkg/tests/test_*.py; do printf '%s: ' "$(basename "$t")"; python "$t" > t.log 2>&1; echo "exit $? | $(tail -1 t.log | cut -c1-160)"; done
fi
echo "FILES: $(ls *.txt *.jsonl 2>/dev/null | tr '\n' ' ')"
