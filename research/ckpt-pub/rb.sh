chmod +x fd3
echo "machine: $(nproc) threads visible; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(uname -m); cpu limit: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null); memory limit: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)"
python3 -c "import numpy" 2>/dev/null || python3 -m pip install --quiet numpy
for s in 100000 101000; do curl -sL --fail -o $s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
python3 prep.py 100000.st 101000.st x 1; rm -f *.st
echo "16-bit form, from previous checkpoint (expected pct=60.27 hash=05d01cf7aeb178a4):"
for th in 1 2 4; do ./fd3 16 x_t16.bin x_r16.bin - - $th 1048576 3; done
echo "32-bit as stored, from previous checkpoint (expected pct=30.14 hash=a0bacf8135394772):"
for th in 1 2 4; do ./fd3 32 x_t32.bin x_r32.bin - - $th 1048576 3; done
echo "32-bit as stored, single file (expected pct=41.81 hash=c17d7de71b96f1ec):"
./fd3 32 x_t32.bin - - - 1 1048576 3
rm -f x_*.bin
echo "ALL DONE"
