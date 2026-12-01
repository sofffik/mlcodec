#!/usr/bin/env bash
# fork run 1: share of optimizer state left untouched by a step - bigger models, bigger and more varied batches.
# Analysis only, no codec source in this payload.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); RAM $(free -g | awk '/Mem:/{print $2}') GB"
python3 -m pip install --quiet numpy pyarrow > /dev/null 2>&1
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
python3 -m pip install --quiet transformers > /dev/null 2>&1
curl -sL --fail -o wt.parquet "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet" || echo "DOWNLOAD FAILED wikitext"
echo "######## part 1: rows of the input embedding a batch touches (counting only) ########"
timeout 1200 python3 vocab_coverage.py wt.parquet 2>&1 | grep -av "Warning\|warn(\|^$"
echo; echo "######## part 2: real training, second moments equal to the exact replay ########"
timeout 1900 python3 untouched_big.py EleutherAI/pythia-160m 8 128 30 1,10,50 1300 2>&1 | grep -av "Warning\|warn(\|Loading weights\|loss = model\|tensor.detach"
timeout 1700 python3 untouched_big.py EleutherAI/pythia-410m 4 128 20 1,10 1100 2>&1 | grep -av "Warning\|warn(\|Loading weights\|loss = model\|tensor.detach"
echo "ALL DONE"
