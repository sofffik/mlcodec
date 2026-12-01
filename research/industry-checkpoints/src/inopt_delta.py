"""Sofi's idea: do the checkpoint comparison INSIDE the optimizer step, so saving a checkpoint never reads or decodes the old one.
At every step the trainer adds (ordered-integer bits of the new weight) - (ordered-integer bits of the old weight) to a running
whole-number tensor. At save time that tensor IS the difference to the last saved checkpoint. OWN TOY RUN (small transformer).
Checks: (1) the running difference reproduces the last saved checkpoint bit for bit; (2) the coder gives the identical file
whether it is fed the real previous checkpoint or only (current weights, running difference); (3) cost per training step."""
import sys, os, time, subprocess as sp, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import optim_toy_model as M
dev = M.dev; tmp = "C:/tmp/industry/checkpoints/out/tmp"; os.makedirs(tmp, exist_ok=True); EXE = "C:/tmp/industry/checkpoints/src/fastdelta3.exe"
def ordi(x):
    b = x.detach().view(torch.int32).to(torch.int64); return torch.where(b < 0, -(b & 0x7FFFFFFF) - 1, b)
def unordi(o):
    return torch.where(o < 0, (-(o + 1)) | 0x80000000, o).to(torch.int64).to(torch.int32, copy=True) if False else torch.where(o < 0, ((-(o + 1)) | 0x80000000) - (1 << 32), o).to(torch.int32).view(torch.float32)
torch.manual_seed(0); m = M.GPT().to(dev); params = list(m.parameters())
opt = torch.optim.AdamW(params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1); g = torch.Generator().manual_seed(1)
acc = [torch.zeros(p.shape, dtype=torch.int64, device=dev) for p in params]; saved = None; t_plain = t_acc = 0.0; n_plain = n_acc = 0
def step(track):
    ix = torch.randint(0, len(M.data) - M.CTX - 1, (M.BS,), generator=g)
    x = torch.stack([M.data[i:i + M.CTX] for i in ix]).to(dev); y = torch.stack([M.data[i + 1:i + M.CTX + 1] for i in ix]).to(dev)
    loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1)); opt.zero_grad(set_to_none=True); loss.backward()
    if track: old = [ordi(p) for p in params]
    opt.step()
    if track:
        for a, p, o in zip(acc, params, old): a += ordi(p) - o
def flat(L): return np.concatenate([t.detach().cpu().numpy().ravel() for t in L]).astype("<f4")
def code(t, r):
    t.tofile(f"{tmp}/io_t.bin"); r.tofile(f"{tmp}/io_r.bin")
    o = sp.run([EXE, "32", f"{tmp}/io_t.bin", f"{tmp}/io_r.bin", "-", "-", "4", "1048576", "1"], capture_output=True, text=True).stdout
    return dict(x.split("=") for x in o.split() if "=" in x)
for s in range(1, 401):
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter(); track = s > 200; step(track)
    if dev == "cuda": torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if 100 < s <= 200: t_plain += dt; n_plain += 1
    if 300 < s <= 400: t_acc += dt; n_acc += 1
    if s == 200: saved = [p.detach().clone() for p in params]                      # the "last saved checkpoint" (kept here only to CHECK)
    if s in (210, 300, 400):
        rec = [unordi(ordi(p) - a) for p, a in zip(params, acc)]                    # previous checkpoint rebuilt from current weights + running difference
        same = all(bool((r.view(torch.int32) == q.view(torch.int32)).all()) for r, q in zip(rec, saved))
        a = code(flat(params), flat(saved)); b = code(flat(params), flat(rec))
        mx = max(int(x.abs().max()) for x in acc)
        print(f"{s-200:4d} steps after the last save: running difference reproduces the old checkpoint bit for bit: {same}; "
              f"coded from the real old checkpoint {a['pct']}% (hash {a['hash']}), from current weights + running difference {b['pct']}% (hash {b['hash']}); identical file: {a['hash'] == b['hash']}; largest difference needs {mx.bit_length() + 1} bits", flush=True)
n = sum(p.numel() for p in params)
print(f"training step time: {1000*t_plain/n_plain:.2f} ms plain, {1000*t_acc/n_acc:.2f} ms with the running difference ({100*(t_acc/n_acc/(t_plain/n_plain)-1):+.1f}%); extra memory: one whole-number tensor per weight tensor ({n/1e6:.2f} M values)")
for f in ("io_t.bin", "io_r.bin"):
    try: os.remove(f"{tmp}/{f}")
    except OSError: pass
print("INOPT DONE")
