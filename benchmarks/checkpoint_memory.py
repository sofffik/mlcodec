"""Peak memory of saving a training checkpoint, beyond the live training state itself. One scenario per process.
'own' is memory that belongs to the process alone (it cannot be given back without the process freeing it); the working
set also counts pages of memory-mapped files, which the system takes back when memory is short.
env DEV=cuda puts the training state on the GPU.
usage: checkpoint_memory.py <plain | single | writer | lightning | fromfile | writerdisk | writercoded | writercodeddisk | lightningdisk | lightningdisk2> <million parameters> <package dir> <work dir>"""
import os, sys, time
sys.path.insert(0, sys.argv[3])
import psutil, torch
import mlcodec
from mlcodec import torch_ckpt
SC, M, WORK = sys.argv[1], int(sys.argv[2]), sys.argv[4]; P = psutil.Process()
# Windows gives true peaks (peak working set, peak private bytes). Linux does not through psutil: there "own" is the
# ANONYMOUS resident memory (RssAnon - file-mapped pages such as the on-disk reference are excluded, they are cache the
# system can take back), its peak is sampled every 10 ms by a thread, and the working-set peak is VmHWM. (A first Linux
# run on 2026-11-30 read the CURRENT memory as the "peak" and counted the mapped reference file as own memory.)
LINUX = sys.platform.startswith("linux"); PROC = "/proc/self/status"
def _status(key):
    for l in open(PROC):
        if l.startswith(key + ":"): return int(l.split()[1]) * 1024
    return 0
_anon_peak = [0]
if LINUX:
    import threading
    def _sample():
        while True:
            _anon_peak[0] = max(_anon_peak[0], _status("RssAnon")); time.sleep(0.01)
    threading.Thread(target=_sample, daemon=True).start()
def rss(): return P.memory_info().rss
def peak(): m = P.memory_info(); return getattr(m, "peak_wset", None) or (_status("VmHWM") if LINUX else m.rss)
def own(): m = P.memory_info(); return getattr(m, "private", None) or (_status("RssAnon") if LINUX else P.memory_full_info().uss)
def own_peak(): m = P.memory_info(); return getattr(m, "peak_pagefile", None) or (max(_anon_peak[0], own()) if LINUX else own())
torch.manual_seed(0); torch.set_num_threads(4)
DEV = os.environ.get("DEV", "cpu")                  # DEV=cuda: the training state lives on the GPU, as in real training
params = [torch.nn.Parameter(torch.randn(M * 250000, device=DEV) * 0.02) for _ in range(4)]; opt = torch.optim.AdamW(params, lr=1e-4)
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
elif SC in ("writercoded", "writercodeddisk"):          # the reference kept CODED: in memory, or in one coded scratch file
    w = torch_ckpt.TorchCheckpointWriter(level=1, ref_coded=True, ref_dir=WORK if SC.endswith("disk") else None)
    for n in (1, 2, 3):
        t0 = time.time(); w.save(f(n), ckpt(n))
        mark("mlcodec writer, reference coded %s, save %d" % ("in one file" if SC.endswith("disk") else "in memory", n), t0, f(n))
        out[-1] += "; reference coded to %.1f %% of the checkpoint, %d decodes" % (
            100.0 * w._disk.coded / max(w._disk.raw, 1), w._disk.decodes_last)
        train(1)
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
