p = "C:/tmp/mlcodec-pkg/mlcodec/hooks.py"; s = open(p, encoding="utf-8").read()
old = "        if self.update_base:\n            self.base = torch_ckpt._clone(state_dict)\n"
new = "        if self.update_base:\n            self.base = None                     # release the old base first: never two copies at once\n            self.base = torch_ckpt._clone(state_dict)\n"
assert s.count(old) == 1; s = s.replace(old, new); open(p, "w", encoding="utf-8", newline="\n").write(s)

# memory benchmark: two more scenarios, and the process's own (private) memory next to the working set
p = "C:/tmp/mlcodec-pkg/benchmarks/checkpoint_memory.py"; s = open(p, encoding="utf-8").read()
old = "usage: memtest.py <plain | single | writer | lightning | fromfile> <million parameters> <package dir> <work dir>\"\"\""
new = """'own' is memory that belongs to the process alone (it cannot be given back without the process freeing it); the working
set also counts pages of memory-mapped files, which the system takes back when memory is short.
usage: checkpoint_memory.py <plain | single | writer | lightning | fromfile | writerdisk | lightningdisk | lightningdisk2> <million parameters> <package dir> <work dir>\"\"\""""
assert s.count(old) == 1; s = s.replace(old, new)
old = "def peak(): m = P.memory_info(); return getattr(m, \"peak_wset\", m.rss)\n"
new = old + "def own(): m = P.memory_info(); return getattr(m, \"private\", None) or P.memory_full_info().uss\ndef own_peak(): m = P.memory_info(); return getattr(m, \"peak_pagefile\", None) or own()\n"
assert s.count(old) == 1; s = s.replace(old, new)
old = "train(2); size = sum(p.numel() * 4 for p in params) * 3; base = rss();"
new = "train(2); size = sum(p.numel() * 4 for p in params) * 3; base = rss(); base_own = own();"
assert s.count(old) == 1; s = s.replace(old, new)
old = "peak so far +%.2fx, held afterwards +%.2fx\" % (label, time.time() - t0, 100 * os.path.getsize(path) / size, (peak() - base) / size, (rss() - base) / size))"
new = "working set: peak so far +%.2fx, held afterwards +%.2fx; own memory: peak so far +%.2fx, held afterwards +%.2fx\" % (label, time.time() - t0, 100 * os.path.getsize(path) / size, (peak() - base) / size, (rss() - base) / size, (own_peak() - base_own) / size, (own() - base_own) / size))"
assert s.count(old) == 1; s = s.replace(old, new)
old = "elif SC == \"fromfile\":"
new = """elif SC == "writerdisk":
    w = torch_ckpt.TorchCheckpointWriter(level=1, ref_dir=WORK)
    for n in (1, 2, 3): t0 = time.time(); w.save(f(n), ckpt(n)); mark("mlcodec writer, reference on disk, save %d" % n, t0, f(n)); train(1)
    w.close()
elif SC in ("lightningdisk", "lightningdisk2"):
    from mlcodec.hooks import LightningMLCodecCallback
    cb = LightningMLCodecCallback(path_fn=lambda tr, pm, c: f(c["step"]), level=1, ref_dir=WORK, restore=SC.endswith("2"))
    for n in (1, 2, 3): t0 = time.time(); cb.on_save_checkpoint(None, None, ckpt(n)); mark("Lightning callback, reference on disk%s, save %d" % (" (restore=True: two files)" if cb.restore else "", n), t0, f(n)); train(1)
    cb.close()
""" + old
assert s.count(old) == 1; s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="\n").write(s)

# tests
p = "C:/tmp/mlcodec-pkg/tests/test_torch_ckpt.py"; s = open(p, encoding="utf-8").read()
add = '''

def test_reference_on_disk():
    """ref_dir=: the reference lives in a raw scratch file; the files written are the same bytes as with the reference in memory."""
    import glob, gc
    import numpy as np
    from mlcodec import torch_ckpt, as_bf16
    r = np.random.default_rng(5)
    def state(k):
        g = np.random.default_rng(100 + k)
        return {"model": {"w": (base_w + k * 1e-4 * g.standard_normal(base_w.shape)).astype(np.float32),
                          "h": as_bf16((base_h.astype(np.int32) + (g.random(base_h.shape) < 0.3 * k)).astype(np.int16)),
                          "i": np.arange(7, dtype=np.int64) + k, "e": np.zeros((0, 3), np.float32), "s": np.float32(k)},
                "opt": [{"v": np.abs(base_w[:1000]) * (0.999 ** k)}, ("tag", k)], "step": k}
    base_w = (r.standard_normal(70000) * 0.02).astype(np.float32); base_h = r.integers(-3000, 3000, 5000).astype(np.int16)
    with tempfile.TemporaryDirectory() as d:
        ref_dir = os.path.join(d, "scratch")
        wm = torch_ckpt.TorchCheckpointWriter(level=1); wd = torch_ckpt.TorchCheckpointWriter(level=1, ref_dir=ref_dir)
        prev = None
        for k in range(4):
            st = state(k) if k < 3 else {"model": {"w": state(3)["model"]["w"][:100]}, "step": 3}      # the last one changes the layout
            pm, pd = os.path.join(d, "m%d.fdls" % k), os.path.join(d, "d%d.fdls" % k)
            wm.save(pm, st); wd.save(pd, st)
            assert open(pm, "rb").read() == open(pd, "rb").read(), "save %d: bytes differ from the in-memory reference" % k
            assert len(glob.glob(os.path.join(ref_dir, "mlcodec-ref-*.raw"))) == 1      # one scratch file, rewritten in place or replaced
            got = torch_ckpt.torch_load(pd, prev=prev if k < 3 else None) if k != 3 else torch_ckpt.torch_load(pd, prev=prev)
            assert np.array_equal(np.asarray(got["model"]["w"]), st["model"]["w"]) and got["step"] == st["step"]
            prev = got
        assert torch_ckpt.info(os.path.join(d, "d1.fdls"))["delta_tensors"] >= 2
        wd.close(); gc.collect()
        assert glob.glob(os.path.join(ref_dir, "mlcodec-ref-*.raw")) == [], "scratch file left behind"
        # a writer that is simply dropped also removes its file
        w2 = torch_ckpt.TorchCheckpointWriter(ref_dir=ref_dir); w2.save(os.path.join(d, "x.fdls"), state(0)); del w2; gc.collect()
        assert glob.glob(os.path.join(ref_dir, "mlcodec-ref-*.raw")) == []


test_reference_on_disk()
'''
marker = 'print("torch checkpoint tests passed")'
assert s.count(marker) == 1 and "import tempfile" in s and "import os" in s
s = s.replace(marker, add.strip("\n") + "\n" + marker); open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "C:/tmp/mlcodec-pkg/tests/test_hooks.py"; s = open(p, encoding="utf-8").read()
old = '''        named = os.path.join(d, "named")
'''
new = '''        # references on disk: same files as with references in memory; with restore two scratch files, without one
        import glob
        for rs in (False, True):
            sd = os.path.join(d, "scratch%d" % rs); pa, pb = os.path.join(d, "a%d.fdls" % rs), os.path.join(d, "b%d.fdls" % rs)
            ca = hooks.LightningMLCodecCallback(pa, restore=rs); cd = hooks.LightningMLCodecCallback(pb, restore=rs, ref_dir=sd)
            for st in (old, new, old):
                ca.on_save_checkpoint(None, None, st); cd.on_save_checkpoint(None, None, st)
                assert open(pa, "rb").read() == open(pb, "rb").read()
            assert len(glob.glob(os.path.join(sd, "*.raw"))) == (2 if rs else 1)
            if rs:
                restored = {}
                cd.on_load_checkpoint(None, None, restored)
                _assert_state(restored, old)
            cd.close()
            assert glob.glob(os.path.join(sd, "*.raw")) == []

        named = os.path.join(d, "named")
'''
assert s.count(old) == 1; s = s.replace(old, new); open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
