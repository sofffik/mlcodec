#!/usr/bin/env bash
# round 59b: why GGUF gives our coder nothing. Part A = the floor inside one file; Part B = a smaller quant stored next
# to the Q8_0 of the SAME model. Smallest model first, so a mistake shows up in minutes. Linux x86 only.
cd "$(dirname "$0")"
S="$(uname -s)-$(uname -m)"; echo "system: $S"
[ "$S" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL > /dev/null 2>&1; df -h / | tail -1
python3 -m venv env && . env/bin/activate; PY=python
$PY -m pip install --quiet "numpy<2" huggingface_hub gguf > /dev/null 2>&1
$PY -c "import gguf, numpy; print('gguf ok, numpy', numpy.__version__)"
echo "cpu: $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'), $(nproc) threads, $(free -g | awk '/Mem/{print \$2}') GB RAM"
/usr/bin/time -v $PY gguf_why.py "Qwen/Qwen2.5-0.5B-Instruct-GGUF:q8_0.gguf,q4_k_m.gguf,q5_k_m.gguf" 2>&1 | grep -v "Warning\|warn(" | grep -v "^	[A-SU-Z]" | sed 's/^	Maximum resident/  peak memory/'
$PY gguf_why.py "bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0.gguf,Q4_K_M.gguf,Q6_K.gguf" 2>&1 | grep -v "Warning\|warn("
$PY gguf_why.py "Qwen/Qwen2.5-1.5B-Instruct-GGUF:q8_0.gguf,q4_k_m.gguf" 2>&1 | grep -v "Warning\|warn("
echo "ALL DONE"
