#!/usr/bin/env bash
# free public 4-core runner, mlcodec jobs. Nothing sensitive may go to the job log: the workflow sends stdout into the encrypted result.
MODE=$1; ID=$2; cd "$(dirname "$0")"; W=$PWD
sudo mkdir -p /mnt/work && sudo chown "$USER" /mnt/work; export WORK=/mnt/work
echo "mode $MODE job $ID | $(nproc) cpus | $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) | $(python -V) | free GB: / $(df -BG --output=avail / | tail -1) /mnt $(df -BG --output=avail /mnt | tail -1)"
python -m pip install -q numpy zstandard psutil gguf huggingface_hub lz4 pcodec > pip.log 2>&1 || tail -3 pip.log
mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && python -m pip install -q ./pkg > pip2.log 2>&1 || tail -5 pip2.log
python -c "import mlcodec, mlcodec.ints as i; print('mlcodec', mlcodec.__version__, 'integer coder', i.available())"
gear() {
  curl -sL --fail https://raw.githubusercontent.com/srijs/rust-gearhash/adad44e7141cfd29d898cf6e0858f50b995db286/src/table.rs | grep -o "0x[0-9a-fA-F]\{16\}" | sed s/0x// > gear_table.txt
  test "$(wc -l < gear_table.txt)" -eq 256 && cc -O2 -o gear gear.c && echo "gear chunker built"
}
if [ "$MODE" = "ints" ]; then
  python pkg/tests/test_ints.py 2>&1 | cut -c1-200 | tail -12
  python pkg/tests/test_torch_ckpt.py 2>&1 | tail -1; python pkg/tests/test_rules.py 2>&1 | tail -1
  python ints_bench.py 2>&1 | cut -c1-330 | tail -14
elif [ "$MODE" = "gprof" ]; then
  python gprof.py 2>&1 | grep -v Warn | cut -c1-230 | tail -90
elif [ "$MODE" = "xref" ]; then
  python xref_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-420 | tail -40
elif [ "$MODE" = "xext" ]; then
  python xext_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-420 | tail -40
elif [ "$MODE" = "xscore" ]; then
  python -m pip install -q requests > /dev/null 2>&1; python xscore_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-420 | tail -60
elif [ "$MODE" = "stref" ]; then
  python stref_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-420 | tail -40
elif [ "$MODE" = "gtests" ]; then
  for t in test_gguf_repo test_gguf_fuzz test_gguf_law test_ggufq_c test_ints test_robustness; do python pkg/tests/$t.py 2>&1 | grep "FAIL\|Traceback\|Error" | head -5 | cut -c1-240; python pkg/tests/$t.py 2>&1 | tail -1 | cut -c1-200; done
elif [ "$MODE" = "lawopt" ]; then
  python lawopt_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-420 | tail -20
elif [ "$MODE" = "xscore2" ]; then
  python -m pip install -q requests > /dev/null 2>&1; python xscore2_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-420 | tail -70
elif [ "$MODE" = "cover" ]; then
  python -m pip install -q requests > /dev/null 2>&1; python cover_job.py 2>&1 | grep -v Warn | cut -c1-420 | tail -70
elif [ "$MODE" = "typeshare" ]; then
  python -m pip install -q requests > /dev/null 2>&1; python typeshare_job.py "$ID" 2>&1 | grep -v Warn | grep "^TYPES\|^SUPPORTED\|^TYPESHARE\|Traceback\|Error" | cut -c1-3000
elif [ "$MODE" = "uab2" ]; then
  python unpack_ab2.py 2>&1 | grep -v Warn | cut -c1-300 | tail -20
elif [ "$MODE" = "tok" ]; then
  python -m pip install -q tokenizers > /dev/null 2>&1; python tok_job.py 2>&1 | grep -v Warn | cut -c1-420 | tail -30
elif [ "$MODE" = "layout" ]; then
  python layout_job.py 2>&1 | grep -v Warn | cut -c1-420 | tail -60
elif [ "$MODE" = "layout2" ]; then
  python layout2_job.py 2>&1 | grep -v Warn | cut -c1-330 | tail -40
elif [ "$MODE" = "wctx" ]; then
  python wctx.py 2>&1 | grep -v Warn | cut -c1-200 | tail -60
elif [ "$MODE" = "xet" ]; then
  gear; python xet_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-330 | tail -70
elif [ "$MODE" = "gguf7" ]; then
  gear; sudo mkdir -p /mnt/content && sudo chown "$USER" /mnt/content && sudo ln -sfn /mnt/content /content
  cp gguf_bench7.py unpack_ab.py gguf_repo_v4.py gguf_survey.json gear gear_table.txt gear.c /content/ && mkdir -p /content/out /content/work
  python pkg/tests/test_ggufq_c.py 2>&1 | tail -1
  if [ "$ID" = "0" ]; then python /content/unpack_ab.py 2>&1 | cut -c1-300 | tail -40
  elif [ "$ID" = "1" ]; then python /content/gguf_bench7.py /content/out 0 prism-ml/Ternary-Bonsai-2-9B-gguf 2>&1 | grep -v Warn | cut -c1-330 | tail -80
  else python /content/gguf_bench7.py /content/out 0 HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced 2>&1 | grep -v Warn | cut -c1-330 | tail -80; fi
  cp /content/out/*.txt . 2>/dev/null
fi
echo "FILES: $(ls *.txt *.jsonl 2>/dev/null | tr '\n' ' ')"
