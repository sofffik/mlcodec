cd /content; mkdir -p probe
MD=$(python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-0.5B', allow_patterns=['*.safetensors','*.json','merges.txt','vocab.json'], cache_dir='/content/hf'))")
python llama.cpp/convert_hf_to_gguf.py $MD --outtype f16 --outfile probe/p.gguf > probe/conv.log 2>&1
for a in "-c 640 -b 640 -ub 512" "-c 640 -b 512"; do echo "== $a"; llama.cpp/build/bin/llama-perplexity -m probe/p.gguf -f smoke/wiki.test.raw $a --chunks 1 -ngl 10 2>&1 | grep -i "buffer size\|error\|must\|assert\|estimate\|offloaded" | head -14; done > probe/out.txt 2>&1
echo PROBE_DONE >> probe/out.txt
