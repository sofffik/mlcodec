#!/usr/bin/env bash
# fastdelta3 checkpoint coder, round 2: a second model family (AllenAI OLMo-2), true 32-bit weights, consecutive public checkpoints.
cd "$(dirname "$0")"
${CC:-cc} -O3 -pthread -o fastdelta3 fastdelta3.c -lm || { echo "COMPILE FAILED"; exit 1; }
NP=$(nproc); echo "machine: $NP threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(uname -m); $(free -g | awk 'NR==2{print $2" GB RAM"}'); disk free $(df -BG --output=avail . | tail -1)"
get() { curl -sL --fail ${4:+-r 0-$4} -o "$3" "https://huggingface.co/allenai/$1/resolve/$2" || echo "DOWNLOAD FAILED $1 $2"; }
pair() {  # title model oldrev newrev file maxGB
  echo; echo "== $1"
  R=""; [ -n "$6" ] && R=$(( $6 * 1000000000 + 200000000 ))
  get "$2" "$3/$5" old.st "$R"; get "$2" "$4/$5" new.st "$R"
  Z=1; [ "$(uname -m)" = aarch64 ] && Z=0   # ZipNN crashes on ARM
  python3 big.py old.st new.st "$NP" $Z $6 || echo "RUN FAILED"
  rm -f old.st new.st c_*.bin
}
pair "OLMo-2 7B, step 247000 -> 248000 (1000 steps apart), first 3 GB of part 3 of 6" OLMo-2-1124-7B stage1-step247000-tokens1036B stage1-step248000-tokens1041B model-00003-of-00006.safetensors 3
pair "OLMo-2 1B, late fine-tuning stage, step 22000 -> 23000 (1000 steps apart), first 3 GB of part 1 of 2" OLMo-2-0425-1B stage2-ingredient3-step22000-tokens47B stage2-ingredient3-step23000-tokens49B model-00001-of-00002.safetensors 3
pair "OLMo-2 1B, same pair, part 2 of 2 (whole)" OLMo-2-0425-1B stage2-ingredient3-step22000-tokens47B stage2-ingredient3-step23000-tokens49B model-00002-of-00002.safetensors
pair "OLMo-2 1B, main training, step 1890000 -> 1900000 (10000 steps apart), part 2 of 2 (whole)" OLMo-2-0425-1B stage1-step1890000-tokens3964B stage1-step1900000-tokens3985B model-00002-of-00002.safetensors
pair "OLMo-2 7B, step 238000 -> 248000 (10000 steps apart), first 1 GB of part 3 of 6" OLMo-2-1124-7B stage1-step238000-tokens999B stage1-step248000-tokens1041B model-00003-of-00006.safetensors 1
echo; echo "ALL DONE"
