"""The cheaper alternative to the per-step running difference: keep ONE copy of the last saved weights in ordinary memory.
Training steps are untouched. At save time the coder is fed (current weights, memory copy), then the copy is refreshed.
Saving never reads or decodes the old checkpoint from disk.
Part A: OWN TOY RUN (small transformer), a chain of 3 saves. Checks per save: memory copy == the file on disk, bit for bit;
        coded file identical to the normal method (reference read back from disk); step time; cost of taking the copy.
Part B: real size (pythia-70m, 282 MB as stored): time to take the copy vs time the normal method needs to get the old weights back."""
import sys, os, time, json, struct, subprocess as sp, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import optim_toy_model as M
dev = M.dev; tmp = "C:/tmp/industry/checkpoints/out/tmp"; os.makedirs(tmp, exist_ok=True); EXE = "C:/tmp/industry/checkpoints/src/fastdelta3.exe"
def run(t, r, threads):
    o = sp.run([EXE, "32", t, r, "-", "-", str(threads), "1048576", "3"], capture_output=True, text=True).stdout
    d = dict(x.split("=") for x in o.split() if "=" in x); d["ok"] = "BIT-EXACT" in o; return d
def flat(L): return np.concatenate([t.detach().cpu().numpy().ravel() for t in L]).astype("<f4")
def sync():
    if dev == "cuda": torch.cuda.synchronize()
# ---------------- Part A ----------------
torch.manual_seed(0); m = M.GPT().to(dev); params = list(m.parameters()); n = sum(p.numel() for p in params)
opt = torch.optim.AdamW(params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1); g = torch.Generator().manual_seed(1)
def step():
    ix = torch.randint(0, len(M.data) - M.CTX - 1, (M.BS,), generator=g)
    x = torch.stack([M.data[i:i + M.CTX] for i in ix]).to(dev); y = torch.stack([M.data[i + 1:i + M.CTX + 1] for i in ix]).to(dev)
    loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
ram = None; tp = [0.0, 0]; tc = [0.0, 0]; copy_ms = []
print(f"Part A: toy transformer, {n/1e6:.2f} M weights, device {dev}", flush=True)
for s in range(1, 501):
    sync(); t0 = time.perf_counter(); step(); sync(); dt = time.perf_counter() - t0
    if 100 < s <= 200: tp[0] += dt; tp[1] += 1          # no copy held yet
    if 200 < s <= 500 and s % 100 != 0: tc[0] += dt; tc[1] += 1   # copy held in memory
    if s in (200, 300, 400, 500):
        cur = flat(params); cur.tofile(f"{tmp}/rc_{s}.bin")                     # what the normal method leaves on disk
        if ram is not None:
            disk = np.fromfile(f"{tmp}/rc_{s-100}.bin", "<f4")                  # normal method: read the old checkpoint back
            ramflat = flat(ram); same = bool((ramflat.view(np.uint32) == disk.view(np.uint32)).all())
            ramflat.tofile(f"{tmp}/rc_ram.bin")
            a = run(f"{tmp}/rc_{s}.bin", f"{tmp}/rc_{s-100}.bin", 4); b = run(f"{tmp}/rc_{s}.bin", f"{tmp}/rc_ram.bin", 4)
            print(f"  save at step {s}: memory copy equals the old file bit for bit: {same}; coded from disk {a['pct']}% (hash {a['hash']}), "
                  f"coded from the memory copy {b['pct']}% (hash {b['hash']}); identical file: {a['hash'] == b['hash']}; decodes exactly: {a['ok'] and b['ok']}", flush=True)
        sync(); t0 = time.perf_counter(); ram = [p.detach().to("cpu", copy=True) for p in params]; sync(); copy_ms.append(1000 * (time.perf_counter() - t0))
a_ms = 1000 * tp[0] / tp[1]; b_ms = 1000 * tc[0] / tc[1]
print(f"  training step: {a_ms:.2f} ms before any copy exists, {b_ms:.2f} ms while the copy is held ({100*(b_ms/a_ms-1):+.1f}%; the step code is the same, this is run-to-run noise)")
print(f"  taking the copy at save time: {np.mean(copy_ms):.2f} ms = {np.mean(copy_ms)/a_ms:.2f} training steps, once per save; extra memory {4*n/1e6:.1f} MB (4 bytes per weight, ordinary RAM)")
for f in os.listdir(tmp):
    if f.startswith("rc_"): os.remove(f"{tmp}/{f}")
# ---------------- Part B ----------------
P = "C:/tmp/industry/checkpoints/data/pub/"
def payload(name):
    b = open(P + name, "rb").read(); h = struct.unpack("<Q", b[:8])[0]; return np.frombuffer(b, np.uint8, offset=8 + h).copy()
old = payload("pythia-70m_step100000.safetensors"); new = payload("pythia-70m_step101000.safetensors"); mb = old.size / 1e6
ts = []
for _ in range(5):
    t0 = time.perf_counter(); c = old.copy(); ts.append(time.perf_counter() - t0)
cp = min(ts); del c
old.tofile(f"{tmp}/rb_old.bin"); new.tofile(f"{tmp}/rb_new.bin")
print(f"Part B: pythia-70m step 100000 -> 101000, {mb:.0f} MB as stored", flush=True)
print(f"  taking the memory copy: {1000*cp:.0f} ms ({mb/cp/1000:.1f} GB/s)")
for th in (1, 8):
    d = run(f"{tmp}/rb_new.bin", f"{tmp}/rb_old.bin", th); s = run(f"{tmp}/rb_old.bin", "-", th)
    enc = mb / float(d["enc_MBps"]); dec_prev = mb / float(d["dec_MBps"]); dec_single = mb / float(s["dec_MBps"])
    print(f"  {th} thread(s): new checkpoint is {d['pct']}% of stored size, coding it takes {enc:.2f} s. "
          f"Normal method must first get the old weights back: {dec_prev:.2f} s if it is stored as a change file (and the same again for every earlier link in the chain), "
          f"{dec_single:.2f} s if stored whole. With the memory copy that step is {1000*cp:.0f} ms. Decodes exactly: {d['ok']}", flush=True)
for f in ("rb_old.bin", "rb_new.bin"): os.remove(f"{tmp}/{f}")
print("RAMCOPY DONE")
