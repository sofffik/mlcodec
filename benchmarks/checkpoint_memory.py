"""Peak memory of saving a training checkpoint, beyond the live training state itself. One scenario per process.
'own' is memory that belongs to the process alone (it cannot be given back without the process freeing it); the working
set also counts pages of memory-mapped files, which the system takes back when memory is short.
usage: checkpoint_memory.py <plain | single | writer | lightning | fromfile | writerdisk | lightningdisk | lightningdisk2> <million parameters> <package dir> <work dir>"""
import os, sys, time
sys.path.insert(0, sys.argv[3])
import psutil, torch
import mlcodec
from mlcodec import torch_ckpt
SC, M, WORK = sys.argv[1], int(sys.argv[2]), sys.argv[4]; P = psutil.Process()
def rss(): return P.memory_info().rss
def peak(): m = P.memory_info(); return getattr(m, "peak_wset", m.rss)
def own(): m = P.memory_info(); return getattr(m, "private", None) or P.memory_full_info().uss
def own_peak(): m = P.memory_info(); return getattr(m, "peak_pagefile", None) or own()
torch.manual_seed(0); torch.set_num_threads(4)
params = [torch.nn.Parameter(torch.randn(M * 250000) * 0.02) for _ in range(4)]; opt = torch.optim.AdamW(params, lr=1e-4)
def train(steps):
    for _ in range(steps):
        for p in params: p.grad = torch.randn_like(p) * 0.01
        opt.step()
    for p in params: p.grad = None
def ckpt(step): return {"model": {"w%d" % i: p.data for i, p in enumerate(params)}, "optimizer": opt.state_dict(), "step": step}
train(2); size = sum(p.numel() * 4 for p in params) * 3; base = rss(); base_own = own(); f = lambda n: os.path.join(WORK, "mem_%s_%d.bin" % (SC, n)); out = []
def mark(label, t0, path):
    out.append("%s: %.1f s, file %.0f%% of checkpoint, working set: peak so far +%.2fx, held afterwards +%.2fx; own memory: peak so far +%.2fx, held afterwards +%.2fx" % (label, time.time() - t0, 100 * os.path.getsize(path) / size, (peak() - base) / size, (rss() - base) / size, (own_peak() - base_own) / size, (own() - base_own) / size))
if SC == "plain":
    for n in (1, 2): t0 = time.time(); torch.save(ckpt(n), f(n)); mark("torch.save %d" % n, t0, f(n)); train(1)
elif SC == "single":
    for n in (1, 2): t0 = time.time(); torch_ckpt.torch_save(f(n), ckpt(n), level=1); mark("mlcodec, no reference %d" % n, t0, f(n)); train(1)
elif SC == "writer":
    w = torch_ckpt.TorchCheckpointWriter(level=1)
    for n in (1, 2, 3): t0 = time.time(); w.save(f(n), ckpt(n)); mark("mlcodec writer, save %d" % n, t0, f(n)); train(1)
elif SC == "lightning":
    from mlcodec.hooks import LightningMLCodecCallback
    cb = LightningMLCodecCallback(path_fn=lambda tr, pm, c: f(c["step"]), level=1)
    for n in (1, 2, 3): t0 = time.time(); cb.on_save_checkpoint(None, None, ckpt(n)); mark("Lightning callback, save %d" % n, t0, f(n)); train(1)
elif SC == "writerdisk":
    w = torch_ckpt.TorchCheckpointWriter(level=1, ref_dir=WORK)
    for n in (1, 2, 3): t0 = time.time(); w.save(f(n), ckpt(n)); mark("mlcodec writer, reference on disk, save %d" % n, t0, f(n)); train(1)
    w.close()
elif SC in ("lightningdisk", "lightningdisk2"):
    from mlcodec.hooks import LightningMLCodecCallback
    cb = LightningMLCodecCallback(path_fn=lambda tr, pm, c: f(c["step"]), level=1, ref_dir=WORK, restore=SC.endswith("2"))
    for n in (1, 2, 3): t0 = time.time(); cb.on_save_checkpoint(None, None, ckpt(n)); mark("Lightning callback, reference on disk%s, save %d" % (" (restore=True: two files)" if cb.restore else "", n), t0, f(n)); train(1)
    cb.close()
elif SC == "fromfile":                                  # nothing kept between saves: the previous file is read back as the reference
    prev = None
    for n in (1, 2, 3):
        t0 = time.time(); ref = torch_ckpt.torch_load(prev[0], prev=None) if prev and n == 2 else None      # only a chain of length 1 is tried
        torch_ckpt.torch_save(f(n), ckpt(n), prev=ref, level=1); del ref; mark("previous file read back, save %d" % n, t0, f(n)); prev = (f(n),); train(1)
print("%s | checkpoint %.2f GB (weights + two Adam moments, float32) | live training state before saving: %.2f GB" % (SC, size / 1e9, base / 1e9))
for o in out: print("   " + o)
for n in (1, 2, 3):
    if os.path.exists(f(n)): os.remove(f(n))
