"""Why do fine-tuned weights, taken alone, compress worse than with ZipNN?
Claim under test: weights the training never touched started as 16-bit numbers and went through nothing but AdamW's
weight decay, w <- w * float32(1 - lr * wd), once per step. If so, replaying that multiplication on the original values
must reproduce them BIT FOR BIT, and their low 16 bits must be far from random.
Real data: the token embedding of Pythia-70m (float16 on disk), real torch.optim.AdamW, 1100 steps, lr 1e-5, wd 0.01,
a loss that only ever uses part of the vocabulary. usage: why_weights.py <pythia safetensors>"""
import json, struct, sys, time
import numpy as np, torch
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec
path = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1100
f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
name = max((k for k in h if k != "__metadata__" and len(h[k]["shape"]) == 2), key=lambda k: h[k]["shape"][0])
a, b = h[name]["data_offsets"]; f.seek(base + a); dt = {"F16": np.float16, "F32": np.float32}[h[name]["dtype"]]
w0 = np.frombuffer(f.read(b - a), dt).reshape(h[name]["shape"]).astype(np.float32)
print("tensor %s %s stored as %s; every value is a 16-bit number: %s" % (name, w0.shape, h[name]["dtype"], bool((w0.astype(np.float16).astype(np.float32) == w0).all())))
V, D = w0.shape; LR, WD = 1e-5, 0.01
torch.manual_seed(0); torch.set_num_threads(4)
emb = torch.nn.Embedding(V, D); emb.weight.data.copy_(torch.from_numpy(w0)); head = torch.nn.Linear(D, 64)
opt = torch.optim.AdamW(list(emb.parameters()) + list(head.parameters()), lr=LR, betas=(0.9, 0.999), weight_decay=WD)
g = torch.Generator().manual_seed(1); t0 = time.time()
for s in range(STEPS):
    ids = torch.randint(0, int(V * 0.57), (128,), generator=g)                  # 43% of the vocabulary never appears
    head(emb(ids)).pow(2).mean().backward(); opt.step(); opt.zero_grad()
print("%d real AdamW steps in %.0f s" % (STEPS, time.time() - t0))
w = emb.weight.detach().numpy().copy(); v = opt.state[emb.weight]["exp_avg_sq"].numpy()
untouched = (v == 0).all(axis=1); print("rows never touched: %.1f%%" % (100 * untouched.mean()))

import os
if os.environ.get('DUMP'): w.tofile(os.environ['DUMP'] + '/ft_w.bin'); w0.tofile(os.environ['DUMP'] + '/ft_w0.bin'); w[untouched].tofile(os.environ['DUMP'] + '/ft_untouched.bin'); print('dumped')
c32 = np.float32(1 - LR * WD)
print("\nthe decay factor: 1 - lr*wd = %.10f, but float32 can only hold %.10f = 1 - %.3g (nominal 1 - %.3g): the real decay per step is %.0f%% larger than the nominal one" % (
    1 - LR * WD, float(c32), 1 - float(c32), LR * WD, 100 * ((1 - float(c32)) / (LR * WD) - 1)))
rep = w0[untouched].copy()
for _ in range(STEPS): rep *= c32
got = w[untouched]
print("TEST 1  replaying %d float32 multiplications on the original 16-bit values reproduces the untouched weights bit for bit: %.4f%% of %d values" % (STEPS, 100 * np.mean(rep.view(np.uint32) == got.view(np.uint32)), got.size))
print("        share of untouched weights that are still exact 16-bit numbers: %.2f%% (my round-26 claim needed this to be ~100%%)" % (100 * np.mean(got.astype(np.float16).astype(np.float32) == got)))
nom = (w0[untouched].astype(np.float64) * (1 - LR * WD) ** STEPS)
print("        the check I ran in round 28 (nominal factor, tolerance 1e-6): passes for %.1f%%; with the real float32 factor: %.1f%%" % (
    100 * np.mean(np.abs(got / (1 - LR * WD) ** STEPS - w0[untouched]) <= 1e-6 * np.abs(w0[untouched]) + 1e-30),
    100 * np.mean(np.abs(got / float(c32) ** STEPS - w0[untouched]) <= 1e-6 * np.abs(w0[untouched]) + 1e-30)))

def H(x, nsym=256):
    c = np.bincount(x.ravel(), minlength=nsym); p = c[c > 0] / x.size; return float(-(p * np.log2(p)).sum())
print("\nTEST 2  what the low 16 bits look like (entropy, bits out of 8 per byte)")
for label, arr in (("untouched", got), ("touched", w[~untouched])):
    u = arr.view(np.uint32).ravel()
    print("        %-10s middle byte %.2f, low byte %.2f, distinct values of the low 16 bits: %d of 65536; top 4 hold %.1f%%" % (
        label, H((u >> 8) & 0xFF), H(u & 0xFF), np.unique(u & 0xFFFF).size, 100 * np.sort(np.bincount(u & 0xFFFF, minlength=65536))[-4:].sum() / u.size))
u = got.view(np.uint32).ravel(); lo13 = u & 0x1FFF; mant_top = (u >> 22) & 1
for bit in (0, 1):
    k = mant_top == bit; vals, cnt = np.unique(lo13[k], return_counts=True); o = np.argsort(-cnt)[:3]
    print("        untouched, top mantissa bit = %d: most common low-13-bit values %s cover %.1f%%" % (bit, [int(8192 - vals[i]) for i in o], 100 * cnt[o].sum() / k.sum()))
print("        (shown as 8192 minus the value = how many units the mantissa lost: one multiplication by 1 - 2^-23 takes away 1 or 2 units)")

print("\nTEST 3  sizes, % of raw (this tensor alone)")
def pct(x): return 100.0 * len(mlcodec.compress(np.ascontiguousarray(x), level=0)) / x.nbytes
def planes(arr):
    u = np.ascontiguousarray(arr).view(np.uint32).ravel(); hi = np.ascontiguousarray((u >> 16).astype(np.uint16))
    return (len(mlcodec.compress(hi.view(np.float16), level=0)) * 8 + u.size * (H((u >> 8) & 0xFF) + H(u & 0xFF))) / (u.size * 32) * 100
def ideal(arr0):
    hi = np.ascontiguousarray(arr0.astype(np.float16)); return 100.0 * len(mlcodec.compress(hi, level=0)) / (hi.size * 4)
print("        untouched rows: mlcodec now %.2f%%; low bytes coded by their own statistics %.2f%%; knowing the rule (store the 16-bit original, replay) %.2f%%" % (pct(got), planes(got), ideal(w0[untouched])))
print("        touched rows:   mlcodec now %.2f%%; low bytes coded by their own statistics %.2f%%" % (pct(w[~untouched]), planes(w[~untouched])))
print("        whole tensor:   mlcodec now %.2f%%" % pct(w))
try:
    from zipnn import ZipNN
    z = ZipNN(bytearray_dtype="float32"); print("        whole tensor, ZipNN: %.2f%%" % (100.0 * len(z.compress(bytearray(w.tobytes()))) / w.nbytes))
except Exception as e: print("        ZipNN not installed here (server number for the whole model: 72.84%% against our 82.15%%)")
