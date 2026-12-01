"""Weights kept compressed, decoded on the fly: what does it cost and what does it save on a real GPU?
A GPT-shaped model (sizes on the command line) filled with real 16-bit weight values (Pythia-70m, tiled), run in half
precision on the GPU in three ways:
  resident    every weight on the GPU all the time (the normal way)
  streamed    weights wait in CPU memory as plain 16-bit; each block is uploaded just before use and freed after
  compressed  the same, but the weights wait compressed (mlcodec fast profile) and are decoded before the upload
Reports seconds per forward pass (median of 5), peak GPU memory, CPU memory held by the waiting weights.
The outputs of the model mean nothing; times and memory do not depend on that.
usage: gpu_onfly.py <installed mlcodec dir> <file of real 16-bit weights> <width> <layers> <threads> <float16|bfloat16>"""
import os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, sys.argv[1]); import mlcodec
D, NL, TH, KIND = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; V, H = 50304, 16
BF = KIND == "bfloat16"; NPT = np.int16 if BF else np.float16
def tt(a):                                         # numpy array of 16-bit weights -> torch tensor of the model's type
    t = torch.from_numpy(a); return t.view(torch.bfloat16) if BF else t
def pack(a): return mlcodec.compress(mlcodec.as_bf16(a) if BF else a, threads=TH, level=0)
def unpack(c, shp, th):                            # -> torch tensor of the model's type, on the CPU
    x = mlcodec.decompress(c, KIND, shp, threads=th); return x if torch.is_tensor(x) else tt(np.asarray(x).view(NPT))
def bits(t): return (t.view(torch.int16) if BF else t).numpy().tobytes()
dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = True
src = np.fromfile(sys.argv[2], np.uint16); pos = 0
def real(shape):                                   # the next run of real weight values, wrapped around the file
    global pos
    n = int(np.prod(shape)); idx = (pos + np.arange(n, dtype=np.int64)) % src.size; pos = (pos + n) % src.size
    return src[idx].view(NPT).reshape(shape)
SHAPES = (("qkv", (3 * D, D)), ("proj", (D, D)), ("fc", (4 * D, D)), ("out", (D, 4 * D)))
plain = [{k: real(s) for k, s in SHAPES} for _ in range(NL)] + [{"unembed": real((V, D))}]
emb = tt(real((V, D)).copy()).to(dev)                                      # looked up by row; stays on the GPU in every variant
t = time.perf_counter(); packed = [{k: (pack(a), a.shape) for k, a in blk.items()} for blk in plain]; tenc = time.perf_counter() - t
raw = sum(a.nbytes for blk in plain for a in blk.values()); comp = sum(len(c) for blk in packed for c, _ in blk.values())
assert all(bits(unpack(c, shp, TH)) == plain[i][k].tobytes() for i, blk in enumerate(packed) for k, (c, shp) in blk.items()), "round trip failed"
print("model (" + KIND + "): width %d, %d blocks, %.0f M streamed parameters = %.2f GB as 16-bit; compressed %.2f GB (%.1f%%); mlcodec %s, %d threads; %s" % (
    D, NL, raw / 2e6, raw / 1e9, comp / 1e9, 100.0 * comp / raw, mlcodec.__version__, TH, torch.cuda.get_device_name(0)), flush=True)
def med(f, n=5):
    ts = []
    for _ in range(n): t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), min(ts), max(ts)
def dec_all(th):
    for blk in packed:
        for c, shp in blk.values(): unpack(c, shp, th)
for th in sorted({1, TH}):
    m, lo, hi = med(lambda: dec_all(th), 3); print("   decode of everything on the CPU, %2d thread(s): %.2f s = %.2f GB/s of decoded weights (range %.2f-%.2f s)" % (th, m, raw / 1e9 / m, lo, hi), flush=True)

def block(x, w):
    B, T, _ = x.shape
    h = F.layer_norm(x, (D,)); q, k, v = F.linear(h, w["qkv"]).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
    x = x + F.linear(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D), w["proj"])
    return x + F.linear(F.gelu(F.linear(F.layer_norm(x, (D,)), w["fc"])), w["out"])
def fetch_resident(i): return RES[i]
def fetch_pinned(i): return {k: a.to(dev, non_blocking=False) for k, a in PIN[i].items()}
def fetch_pageable(i): return {k: tt(a).to(dev) for k, a in plain[i].items()}
def fetch_packed(i): return {k: unpack(c, shp, TH).to(dev) for k, (c, shp) in packed[i].items()}
@torch.no_grad()
def forward(ids, fetch):
    x = emb[ids]
    for i in range(NL):
        w = fetch(i); x = block(x, w); del w
    w = fetch(NL); y = F.linear(F.layer_norm(x[:, -1], (D,)), w["unembed"]); del w
    torch.cuda.synchronize(); return y
BATCHES = ((1, 16), (1, 512), (8, 512), (32, 512))
def run(name, fetch):
    out = {}
    for B, T in BATCHES:
        ids = torch.randint(0, V, (B, T), device=dev, generator=torch.Generator(dev).manual_seed(B * T))
        try:
            forward(ids, fetch); torch.cuda.reset_peak_memory_stats()
            m, lo, hi = med(lambda: forward(ids, fetch)); out[(B, T)] = (m, lo, hi, torch.cuda.max_memory_allocated() / 1e9)
        except torch.OutOfMemoryError: out[(B, T)] = None; torch.cuda.empty_cache()
    print("   %-34s" % name + "  ".join("%7.3f s (%.3f-%.3f) %5.2f GB" % out[b] if out[b] else "   out of GPU memory        " for b in BATCHES), flush=True)
    return out
print("\nseconds per forward pass, median of 5 (range), and peak GPU memory;   batches (sequences x tokens): " + ", ".join("%dx%d" % b for b in BATCHES))
RES = [{k: tt(a.copy()).to(dev) for k, a in blk.items()} for blk in plain]
r0 = run("resident (normal)", fetch_resident); del RES; torch.cuda.empty_cache()
r2 = run("compressed, decoded on the fly", fetch_packed)
r1b = run("streamed plain, ordinary memory", fetch_pageable)
PIN = [{k: tt(a.copy()).pin_memory() for k, a in blk.items()} for blk in plain]
r1 = run("streamed plain, pinned memory", fetch_pinned)
print("\nCPU memory held by the waiting weights: plain %.2f GB, compressed %.2f GB (saves %.2f GB = %.0f%%)" % (raw / 1e9, comp / 1e9, (raw - comp) / 1e9, 100.0 * (1 - comp / raw)))
print("slowdown against the normal way, and what decoding adds over plain streaming:")
for b in BATCHES:
    if r0[b] and r1[b] and r2[b] and r1b[b]:
        print("   %2dx%-4d tokens: streamed plain x%.1f (pinned) / x%.1f (ordinary), compressed x%.1f; decoding adds %.3f s per pass over ordinary streaming; "
              "for at most 10%% over the normal way a decoder must deliver %.0f GB/s" % (b[0], b[1], r1[b][0] / r0[b][0], r1b[b][0] / r0[b][0], r2[b][0] / r0[b][0], r2[b][0] - r1b[b][0], raw / 1e9 / (0.1 * r0[b][0])), flush=True)
