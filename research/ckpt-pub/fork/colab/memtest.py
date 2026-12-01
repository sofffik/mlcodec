"""Peak memory (RAM) of saving a training checkpoint, beyond the live training state. One scenario per process.
usage: memtest.py <plain | single | writer | lightning | fromfile> <million parameters> <work dir> [cpu | cuda]
The peak is sampled every 20 ms DURING each save only, so the training step's own temporaries do not count."""
import os, sys, threading, time
import psutil, torch
from mlcodec import torch_ckpt
SC, M, WORK = sys.argv[1], int(sys.argv[2]), sys.argv[3]; DEV = sys.argv[4] if len(sys.argv) > 4 else "cpu"; P = psutil.Process()
def rss(): return P.memory_info().rss
class Peak:
    def __enter__(self):
        self.max = rss(); self.go = True; self.t = threading.Thread(target=self.loop, daemon=True); self.t.start(); return self
    def loop(self):
        while self.go: self.max = max(self.max, rss()); time.sleep(0.02)
    def __exit__(self, *a): self.go = False; self.t.join(); self.max = max(self.max, rss())
torch.manual_seed(0); torch.set_num_threads(max(1, (os.cpu_count() or 2)))
params = [torch.nn.Parameter(torch.randn(M * 250000, device=DEV) * 0.02) for _ in range(4)]; opt = torch.optim.AdamW(params, lr=1e-4)
def train(steps):
    for _ in range(steps):
        for p in params: p.grad = torch.randn_like(p) * 0.01
        opt.step()
    for p in params: p.grad = None
def ckpt(step): return {"model": {"w%d" % i: p.data for i, p in enumerate(params)}, "optimizer": opt.state_dict(), "step": step}
train(2); size = sum(p.numel() * 4 for p in params) * 3; f = lambda n: os.path.join(WORK, "mem_%s_%d.bin" % (SC, n)); out = []
def save(label, n, fn):
    base = rss(); t0 = time.time()
    with Peak() as pk: fn()
    out.append("%s %d: %.1f s, file %.0f%% of checkpoint | above the memory before the FIRST save: peak +%.2fx, held afterwards +%.2fx | above the memory just before THIS save: peak +%.2fx" % (
        label, n, time.time() - t0, 100 * os.path.getsize(f(n)) / size, (pk.max - first) / size, (rss() - first) / size, (pk.max - base) / size)); train(1)
first = rss()
if SC == "plain":
    for n in (1, 2): save("torch.save", n, lambda: torch.save(ckpt(n), f(n)))
elif SC == "single":
    for n in (1, 2): save("mlcodec, no reference", n, lambda: torch_ckpt.torch_save(f(n), ckpt(n)))
elif SC == "writer":
    w = torch_ckpt.TorchCheckpointWriter()
    for n in (1, 2, 3): save("mlcodec writer (reference kept in memory)", n, lambda: w.save(f(n), ckpt(n)))
elif SC == "lightning":
    from mlcodec.hooks import LightningMLCodecCallback
    cb = LightningMLCodecCallback(path_fn=lambda tr, pm, c: f(c["step"]))
    for n in (1, 2, 3): save("Lightning callback", n, lambda: cb.on_save_checkpoint(None, None, ckpt(n)))
elif SC == "fromfile":                                  # nothing kept between saves; the previous FULL file is read back as the reference
    save("mlcodec, no reference", 1, lambda: torch_ckpt.torch_save(f(1), ckpt(1)))
    def second():
        ref = torch_ckpt.torch_load(f(1)); torch_ckpt.torch_save(f(2), ckpt(2), prev=ref); del ref
    save("previous file read back as reference", 2, second)
print("%s on %s | checkpoint %.2f GB (weights + two Adam moments, float32) | process memory before the first save %.2f GB, at the end %.2f GB (+%.2fx)" % (
    SC, DEV, size / 1e9, first / 1e9, rss() / 1e9, (rss() - first) / size))
for o in out: print("   " + o)
for n in (1, 2, 3):
    if os.path.exists(f(n)): os.remove(f(n))
