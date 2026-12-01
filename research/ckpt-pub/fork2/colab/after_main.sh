#!/usr/bin/env bash
# waits until the main runner (jobs.txt) has finished and stopped its machine, then starts the 1B runner on a new machine
cd /c/tmp/ckpt-pub/fork2/colab
while powershell.exe -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*runner.py jobs.txt*' }) { exit 0 } else { exit 1 }"; do sleep 120; done
echo "$(date +%H:%M) main runner finished, starting the 1B runner" >> after_main.log
RUNNER_SESSION=big RUNNER_DIR=runner_big python runner3.py jobs_big.txt > runner_big_stdout.txt 2>&1
