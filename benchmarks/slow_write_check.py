"""One fresh process per run, as in the memory test: three checkpoint saves through mlcodec, and after each one a PLAIN
write of the very same bytes to another file (no mlcodec in that write). If slow periods hit both, the cause is the
machine and not the package. For each write: seconds, processor seconds of the security agent meanwhile, free memory."""
import os, sys, time, psutil
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import torch
from mlcodec import torch_ckpt
W = sys.argv[1] if len(sys.argv) > 1 else __import__("tempfile").mkdtemp(); M = 20; torch.manual_seed(0); torch.set_num_threads(4)
params = [torch.nn.Parameter(torch.randn(M * 250000) * 0.02) for _ in range(4)]; opt = torch.optim.AdamW(params, lr=1e-4)
def train(steps):
    for _ in range(steps):
        for p in params: p.grad = torch.randn_like(p) * 0.01
        opt.step()
    for p in params: p.grad = None
def ckpt(step): return {"model": {"w%d" % i: p.data for i, p in enumerate(params)}, "optimizer": opt.state_dict(), "step": step}
def agent():
    t = 0.0
    for p in psutil.process_iter(["name"]):
        if p.info["name"] == "SentinelAgent.exe":
            try: c = p.cpu_times(); t += c.user + c.system
            except Exception: pass
    return t
train(2); w = torch_ckpt.TorchCheckpointWriter(level=1); tag = sys.argv[1]
for n in (1, 2, 3):
    f = os.path.join(W, "both_%s_%d.bin" % (tag, n)); a0 = agent(); t0 = time.perf_counter(); w.save(f, ckpt(n)); t1 = time.perf_counter() - t0; a1 = agent()
    data = open(f, "rb").read(); g = os.path.join(W, "plain_%s_%d.bin" % (tag, n)); t0 = time.perf_counter()
    with open(g, "wb") as h:
        for i in range(0, len(data), 10 << 20): h.write(data[i:i + (10 << 20)])
    t2 = time.perf_counter() - t0; a2 = agent()
    print("run %s save %d: mlcodec save %6.2f s (agent %.2f cpu-s) | plain write of the same %d MB %6.2f s (agent %.2f cpu-s) | free memory %d MB" % (
        tag, n, t1, a1 - a0, len(data) >> 20, t2, a2 - a1, psutil.virtual_memory().available >> 20), flush=True)
    del data; train(1)
for n in (1, 2, 3):
    for k in ("both", "plain"):
        try: os.remove(os.path.join(W, "%s_%s_%d.bin" % (k, tag, n)))
        except OSError: pass
