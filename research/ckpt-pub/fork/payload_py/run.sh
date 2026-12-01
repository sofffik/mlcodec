#!/usr/bin/env bash
# fork run 12: optimizer-state prediction on REAL 6.9B training state that changes between steps (EleutherAI Deep Ignorance).
cd "$(dirname "$0")"
OS="$(uname -s)-$(uname -m)"; echo "system: $OS"
[ "$OS" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; RAM $(free -g | awk '/Mem:/{print $2}') GB; disk free $(df -BG --output=avail . | tail -1)"
W="$PWD/work"; mkdir -p "$W"
python3 -m pip install --quiet numpy psutil > /dev/null 2>&1
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1 || python3 -m pip install --quiet torch > /dev/null 2>&1
( cd pkg && python3 -m pip install . 2>&1 | tail -1 )
export BRANCH="global_step%d" FILE="bf16_zero_pp_rank_%d_mp_rank_00_optim_states.pt"
for r in 0 64; do REPO=EleutherAI/neox-ckpt-deep-ignorance-unfiltered RANK_ID=$r timeout 3000 python3 optim_real.py "$W" 11920:11921,10728:11920,1192:2384 2>&1 | grep -av "Warning\|warn("; rm -f "$W"/opt_*; done
for r in 0 32; do REPO=EleutherAI/neox-ckpt-deep_ignorance_pretraining_baseline_small RANK_ID=$r timeout 3000 python3 optim_real.py "$W" 119200:119209,116816:119200,2384:4768 2>&1 | grep -av "Warning\|warn("; rm -f "$W"/opt_*; done
echo "ALL DONE"
