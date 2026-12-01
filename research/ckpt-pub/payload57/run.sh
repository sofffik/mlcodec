#!/usr/bin/env bash
# round 58 = round 57 test 1 only (cleanup fixed).
# round 57: test 1 (Xet BG4-LZ4 vs zstd -19 / ZipNN / ours on bf16 safetensors and GGUF) on Linux x86;
# test 2 (low-rank part + lossless residual of fine-tunes) on Linux ARM. Package = mlcodec working tree (51cc51c + NaN fix).
cd "$(dirname "$0")"
S="$(uname -s)-$(uname -m)"; echo "system: $S"
case "$S" in Linux-x86_64) ;; *) echo "not needed on this system"; exit 0;; esac
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL > /dev/null 2>&1; df -h / | tail -1
python3 -m venv env && . env/bin/activate; PY=python
$PY -m pip install --quiet "numpy<2" lz4 zstandard safetensors huggingface_hub gguf > /dev/null 2>&1
( cd pkg && $PY -m pip install . 2>&1 | tail -1 ); echo "cpu: $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'), $(nproc) threads, $(free -g | awk '/Mem/{print $2}') GB"
if [ "$S" = "Linux-x86_64" ]; then
  $PY -m pip install --quiet zipnn > /dev/null 2>&1; $PY -c "import zipnn; print('zipnn', zipnn.__version__ if hasattr(zipnn, '__version__') else 'ok')"
  curl -sL --fail https://raw.githubusercontent.com/srijs/rust-gearhash/adad44e7141cfd29d898cf6e0858f50b995db286/src/table.rs | grep -o "0x[0-9a-fA-F]\{16\}" | sed 's/0x//' > gear_table.txt; echo "gear table: $(wc -l < gear_table.txt) constants"
  cc -O2 -o gear gear.c
  # check the chunker against Xet's reference chunk list
  $PY -c "
from huggingface_hub import hf_hub_download as d, list_repo_files as l
fs = l('xet-team/xet-spec-reference-files', repo_type='dataset'); print('reference files:', [f for f in fs if 'Electric' in f])
c = d('xet-team/xet-spec-reference-files', 'Electric_Vehicle_Population_Data_20250917.csv', repo_type='dataset', cache_dir='/tmp/ref')
k = d('xet-team/xet-spec-reference-files', 'Electric_Vehicle_Population_Data_20250917.csv.chunks', repo_type='dataset', cache_dir='/tmp/ref')
import subprocess, re; ends = [int(x) for x in subprocess.run(['./gear', 'gear_table.txt', c], capture_output=True, text=True).stdout.split()]
sizes = [b - a for a, b in zip([0] + ends[:-1], ends)]; txt = open(k, errors='replace').read()
nums = [int(x) for x in re.findall(r'\b\d+\b', txt)]
print('ours: %d chunks, first sizes %s' % (len(sizes), sizes[:5])); print('reference head:', txt[:300].replace(chr(10), ' | '))
print('CHUNKER MATCH' if all(s in nums for s in sizes) and len(set(nums) & set(sizes)) == len(set(sizes)) else 'CHUNKER: sizes not all found in the reference file')
" 2>&1 | tail -6
  BUDGET=180 $PY hf_store.py 2>&1 | grep -v "Warning\|warn("
else
  $PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
  $PY lr_resid.py 2>&1 | grep -v "Warning\|warn("
fi
echo "ALL DONE"
