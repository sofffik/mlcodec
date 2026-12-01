#!/usr/bin/env bash
# round 26: three size checks, analysis only (the codec is used as it is).
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); RAM $(free -g | awk '/Mem:/{print $2}') GB; free disk $(df -BG --output=avail . | tail -1)"
python3 -m pip install --quiet numpy > /dev/null 2>&1
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
python3 -m pip install --quiet transformers > /dev/null 2>&1
( cd pkg && python3 -m pip install . 2>&1 | tail -1 )
H=https://huggingface.co
curl -sL --fail -o s_base.st $H/HuggingFaceTB/SmolLM2-360M/resolve/main/model.safetensors || echo "DOWNLOAD FAILED smol base"
curl -sL --fail -o s_ft.st $H/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/model.safetensors || echo "DOWNLOAD FAILED smol instruct"
curl -sL --fail -o q_base.st $H/Qwen/Qwen2.5-0.5B/resolve/main/model.safetensors || echo "DOWNLOAD FAILED qwen base"
curl -sL --fail -o q_ft.st $H/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors || echo "DOWNLOAD FAILED qwen instruct"
curl -sL --fail -r 0-700000000 -o olmo_part.st "$H/allenai/OLMo-2-1124-7B/resolve/stage1-step928000-tokens3893B/model-00003-of-00006.safetensors" || echo "DOWNLOAD FAILED olmo"
echo; echo "######## check 1: is the fine-tune difference low-rank? ########"
python3 test_lowrank.py 2>&1 | grep -av "Warning\|warn("
echo; echo "######## check 3: exponent given its neighbours ########"
python3 test_expctx.py 2>&1 | grep -av "Warning\|warn("
rm -f s_*.st q_*.st olmo_part.st
echo; echo "######## check 2: real Adam state ########"
python3 test_optim.py 2>&1 | grep -av "Warning\|warn(\|^$"
echo "ALL DONE"
