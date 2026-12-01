#!/usr/bin/env bash
# round 49: fine-tunes of Qwen2.5-7B against the base, sizes only (mlcodec fast/compact, card ladder); the two
# measured on Colab (Instruct, Coder) are skipped. Linux x86 only; disk is freed first.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL /usr/local/share/boost /usr/local/.ghcup > /dev/null 2>&1
df -h . | tail -1
PY=python3
$PY -m pip install --quiet numpy huggingface_hub > /dev/null 2>&1
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p work && cd work
$PY ../ft7b_sizes.py Qwen/Qwen2.5-7B 6 Qwen/Qwen2.5-7B-Instruct,Qwen/Qwen2.5-Coder-7B 2>&1 | grep -av "Warning\|warn(\|unauthenticated"
echo "ALL DONE"
