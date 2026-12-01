#!/usr/bin/env bash
# round 23: vector loops, and four streams against eight streams in flight in the decoder. prev = the version before both.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)" = "Linux" ] || { echo "not needed on this system"; exit 0; }
NP=$(nproc); echo "machine: $NP threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version | head -1)"
python3 -m pip install --quiet numpy > /dev/null 2>&1
clang -O3 -pthread -DFDL4_MAIN -o fdl4_prev prev/fdl4.c || echo "COMPILE FAILED prev"
clang -O3 -pthread -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -DFDL4_MAIN -DPL8=0 -o fdl4_s4 new/fdl4.c 2> cc.log || echo "COMPILE FAILED s4"
echo "compiler warnings: $(grep -c warning cc.log)"; grep warning cc.log | head -3
clang -O3 -pthread -DFDL4_MAIN -DPL8=1 -o fdl4_s8 new/fdl4.c || echo "COMPILE FAILED s8"
for v in 0 1; do clang -O1 -g -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -DFDL4_MAIN -DPL8=$v -o fdl4_san$v new/fdl4.c || echo "COMPILE FAILED sanitizer $v"; done
for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
python3 prep.py p100000.st p101000.st x 1 > /dev/null; rm -f p*.st
python3 mk_bf.py; python3 mk_small.py > /dev/null
head -c 2400006 x_t16.bin > s16t.bin; head -c 2400006 x_r16.bin > s16r.bin; head -c 2400006 bf_t.bin > sbt.bin; head -c 2400006 bf_r.bin > sbr.bin
SANFAIL=0; SANRUNS=0; WRONG=0
for v in 0 1; do for a in "16 s16t.bin s16r.bin" "16 s16t.bin -" "16 sbt.bin sbr.bin" "16 sbt.bin -" "16 g16t.bin g16r.bin" "32 g32t.bin g32r.bin" "16 grnd.bin -"; do for th in 1 4; do
  ./fdl4_san$v $a $th 0 0 600 > san.out 2> san.err; rc=$?; SANRUNS=$((SANRUNS+1))
  grep -aq " 0 SILENTLY WRONG" san.out || WRONG=$((WRONG+1))
  if [ $rc -ne 0 ]; then SANFAIL=$((SANFAIL+1)); echo "  FAILED streams-variant $v $a threads $th [exit $rc]"; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -3; grep -a "FAILED\|MISMATCH" san.out | head -2; fi
done; done; done
echo "address/undefined sanitizer: $SANRUNS runs of 600 damaged inputs, $SANFAIL with a report, $WRONG without a clean 'silently wrong = 0' line"
echo "same coded bytes from all three builds: $(for e in fdl4_prev fdl4_s4 fdl4_s8; do ./$e 16 s16t.bin s16r.bin 1 0 0 | sed 's/.*code_hash=\([0-9a-f]*\).*/\1/'; done | sort -u | wc -l) distinct hash(es) (1 = the encoder change kept the format)"
printf '%s\n' "float16 (Pythia-70m), 141 MB|16|x_t16.bin|x_r16.bin|float16" "bfloat16 (same weights), 141 MB|16|bf_t.bin|bf_r.bin|float16" > sets.txt
python3 bench_srv4.py "$NP"
echo "ALL DONE"
