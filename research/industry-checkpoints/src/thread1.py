"""Thread 1 (coordinator, 2026-11-23 late): spacing curve in fp32, and the same pairs in fp16 / bf16 (how large models are stored).
Every size is from an encode + decode + compare (bench.run_pair). Output: out/thread1.json and printed lines."""
import sys, json, numpy as np
sys.path.insert(0, 'C:/tmp/industry/checkpoints/src')
from ckio import *
import bench
T = bench.tens_flat(py_tensors())
def to_f16(x): return x.astype(np.float16)
def to_bf16(x):
    u = x.view(np.uint32).astype(np.uint64); r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return r.astype(np.uint16).view(np.float16)          # bf16 bit patterns in a 16-bit container
W = {s: py_load(s) for s in (138000, 140000, 141000, 142000, 143000)}
out = {}
for fmt, conv in (('fp32', lambda x: x), ('fp16', to_f16), ('bf16', to_bf16)):
    tgt = conv(W[143000])
    for i, ref_step in enumerate((142000, 141000, 140000, 138000)):
        if fmt != 'fp32' and ref_step in (141000, 140000): continue
        name = f'{fmt} {ref_step}->143000'
        out[name] = bench.run_pair(tgt, conv(W[ref_step]), T, name, single=(i == 0), slow=False)
        json.dump(out, open('C:/tmp/industry/checkpoints/out/thread1.json', 'w'))
print('THREAD1 DONE')
