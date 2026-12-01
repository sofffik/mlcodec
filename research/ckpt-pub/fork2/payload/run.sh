#!/usr/bin/env bash
# fork 2, run 14: does the in-advance damage factor carry over to Pythia-160m? Analysis only, no codec source here.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); RAM $(free -g | awk '/Mem:/{print $2}') GB"
python3 -m pip install --quiet numpy > /dev/null 2>&1
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
python3 -m pip install --quiet transformers > /dev/null 2>&1
MODEL=EleutherAI/pythia-160m LRS=1e-5 QU=1e-3 NVAL=20 NROUND=8 WARM=150 HOP=60 timeout 5000 python3 delta_tensor14.py 2>&1 | grep -av "Warning\|warn(\|Loading weights\|loss = model\|tensor.detach"
echo "ALL DONE"
