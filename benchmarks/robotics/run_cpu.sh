#!/usr/bin/env bash
# run_cpu.sh sizes|speed|tools DATA_DIR WORK_DIR [NAMES]   sizes and tools: datasets in parallel; speed: strictly one at a time
here=$(cd "$(dirname "$0")" && pwd); what=$1; data=$2; work=$3; shift 3; mkdir -p $work/out
names=${*:-$(python -c "import json;print(*json.load(open('$here/datasets.json'))['sets'])")}
case $what in
 sizes) printf '%s\n' $names | xargs -P $(nproc) -I{} sh -c "python $here/bench_cpu.py size $data {} $work/out/size_{}.json 2>&1 || echo CRASH size {}";;
 speed) for n in $names; do python $here/bench_cpu.py speed $data $n $work/out/speed_$n.json 2>&1 || echo CRASH speed $n; done;;
 tools) printf '%s\n' $names | xargs -P $(nproc) -I{} sh -c "python $here/bench_tools.py $data {} $work $work/out/tools_{}.json 2>&1 || echo CRASH tools {}";;
esac
