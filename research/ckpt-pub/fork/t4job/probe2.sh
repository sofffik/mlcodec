cd /content
for a in "--verbose" "-lv 4"; do echo "== $a"; llama.cpp/build/bin/llama-perplexity -m probe/p.gguf -f smoke/wiki.test.raw -c 640 -b 640 -ub 512 --chunks 1 -ngl 10 $a 2>&1 | grep -i "MiB\|offloaded" | head -14; done > probe/out2.txt 2>&1
echo PROBE_DONE >> probe/out2.txt
