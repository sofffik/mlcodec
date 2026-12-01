#!/usr/bin/env bash
# round 51: TensorDex (SOSP'26, github.com/ds2-lab/TensorDex) on the same fine-tunes and checkpoint pair as round 50,
# so the paper compares with it on one machine. Prints its own stats/info output as it is.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc > /dev/null 2>&1
PY=python3
rustc --version 2>/dev/null || { curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y > /dev/null 2>&1; source "$HOME/.cargo/env"; }
rustc --version
git clone --quiet --depth 1 https://github.com/ds2-lab/TensorDex.git td && echo "TensorDex commit: $(cd td && git rev-parse --short HEAD)"
( cd td && $PY -m pip install --quiet . > ../td_install.log 2>&1; echo "install exit $?"; tail -3 ../td_install.log | cut -c1-200 )
command -v tensordex || echo "no tensordex command"
mkdir -p tdhub && cd tdhub
T=$(date +%s)
for m in HuggingFaceTB/SmolLM2-360M trantam31/smollm2-360m-e2-pilot-lr1e-5 ShadyAdham0/smol-sft-test HuggingFaceTB/SmolLM2-360M-Instruct; do
  timeout 1800 tensordex --data ./data download $m > dl.log 2>&1 || timeout 1800 tensordex download $m > dl.log 2>&1; echo "download $m: exit $? $(tail -1 dl.log | cut -c1-150)"
done
echo "== stats before compress"; (tensordex --data ./data stats 2>&1 || tensordex stats 2>&1) | head -40
t0=$(date +%s); (timeout 3000 tensordex --data ./data compress --auto-all 2>&1 || timeout 3000 tensordex compress --auto-all 2>&1) | tail -25; echo "compress took $(( $(date +%s) - t0 )) s"
echo "== stats after compress"; (tensordex --data ./data stats 2>&1 || tensordex stats 2>&1) | head -60
for m in HuggingFaceTB/SmolLM2-360M trantam31/smollm2-360m-e2-pilot-lr1e-5 ShadyAdham0/smol-sft-test HuggingFaceTB/SmolLM2-360M-Instruct; do
  echo "== info $m"; (tensordex --data ./data info $m 2>&1 || tensordex info $m 2>&1) | head -30
done
for m in trantam31/smollm2-360m-e2-pilot-lr1e-5; do t0=$(date +%s); (tensordex --data ./data pull $m -o ./out --verify 2>&1 || tensordex pull $m -o ./out --verify 2>&1) | tail -3; echo "pull+verify $m: $(( $(date +%s) - t0 )) s"; done
cd ..
echo "== Pythia-70m checkpoints 100000 and 101000 (its own example script)"
( cd td && timeout 3000 $PY examples/compress_checkpoints.py EleutherAI/pythia-70m step100000 step101000 2>&1 | tail -30 )
echo "ALL DONE"
