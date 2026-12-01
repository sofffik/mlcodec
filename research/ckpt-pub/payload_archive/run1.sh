#!/usr/bin/env bash
# fastdelta3 checkpoint coder: Linux server test. Public Pythia checkpoints, consecutive saves 1000 training steps apart.
cd "$(dirname "$0")"
${CC:-cc} -O3 -pthread -o fastdelta3 fastdelta3.c -lm || { echo "COMPILE FAILED"; exit 1; }
NP=$(nproc); echo "machine: $NP threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(uname -m); $(free -g | awk 'NR==2{print $2" GB RAM"}')"
THS=""; for th in 1 2 4 8 16 32 64 128; do [ "$th" -le "$NP" ] && THS="$THS $th"; done
get() { [ -s "$1-$2.st" ] || curl -sL --fail -o "$1-$2.st" "https://huggingface.co/EleutherAI/$1/resolve/step$2/model.safetensors" || echo "DOWNLOAD FAILED $1 $2"; }
one() {  # model old new rep16
  echo; echo "== $1: step $2 -> step $3"
  get "$1" "$2"; get "$1" "$3"; python3 prep.py "$1-$2.st" "$1-$3.st" x "$4" || { echo "PREP FAILED"; return; }
  rm -f "$1-$2.st" "$1-$3.st"
  echo " as stored (32-bit), coded from the previous checkpoint:"
  for th in $THS; do ./fastdelta3 32 x_t32.bin x_r32.bin - - "$th" 1048576 3; done
  echo " as stored (32-bit), single file (no previous checkpoint), $NP threads:"; ./fastdelta3 32 x_t32.bin - - - "$NP" 1048576 3
  echo " free published tool on the same machine:"; python3 zref.py x_t32.bin x_r32.bin "$NP"
  if [ -s x_t16.bin ]; then echo " 16-bit form repeated x$4, coded from the previous checkpoint:"; for th in $THS; do ./fastdelta3 16 x_t16.bin x_r16.bin - - "$th" 1048576 3; done; fi
  rm -f x_*.bin
}
one pythia-70m 100000 101000 4
one pythia-410m 100000 101000 0
one pythia-410m 142000 143000 0
echo; echo "ALL DONE"
