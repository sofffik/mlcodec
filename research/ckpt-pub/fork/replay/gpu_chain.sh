#!/usr/bin/env bash
bash /c/tmp/ckpt-pub/fork/replay/gpu_job.sh cgpu_t4 T4
bash /c/tmp/ckpt-pub/fork/replay/gpu_job.sh cgpu_l4 L4
echo "$(date +%H:%M:%S) chain finished" >> /c/tmp/ckpt-pub/fork/replay/gpujob_chain.log
