"""Versions on one GPU, decoded by a GPU kernel (Triton) instead of plain tensor operations.
Same ladder format as gpu_card.py (fixed-width streams 1/2/4/8/16 bits, values that do not fit take the next entry of
the next wider stream in order), plus one int32 per block of 1024 values per stream: the number of escapes before
that block, so every block finds its entries in the next stream on its own (+0.4% of the stream size at most).
Switch = for each stream from the widest down: decode its codes, fill escapes from the stream below in order; the
narrowest stream is added to the base in place (ordered-integer form, in and out of the bit pattern in the kernel).
Checked bit for bit both ways; timed against uploading a full copy from pinned host memory and against the plain
tensor-operation version. usage: gpu_kernel.py [base repo] [version repo]"""
import itertools, json, os, struct, sys, time
import numpy as np, torch, triton, triton.language as tl
dev = torch.device("cuda"); BLK = 1024
OUT = os.environ.get("KOUT", "/content/kernel_results.txt")
def say(s=""):
    print(s, flush=True); open(OUT, "a").write(s + "\n")
def sync(): torch.cuda.synchronize()

@triton.jit
def level_kernel(codes, offs, nxt, out, n, W: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64); i = pid * BLOCK + tl.arange(0, BLOCK); m = i < n          # 64-bit: models above 2^31 values (Qwen2.5-3B has 3.09 G) overflowed
    PER: tl.constexpr = 8 // W
    byte = tl.load(codes + i // PER, mask=m, other=0).to(tl.int32)
    c = (byte >> ((i % PER) * W)) & ((1 << W) - 1)
    if W == 1:
        esc = c == 1; v = tl.zeros_like(c)
    elif W == 2:
        esc = c == 3; v = tl.where(c == 1, 1, tl.where(c == 2, -1, 0))
    elif W == 4:
        esc = c == 15; v = c - 7
    else:
        esc = c == 128; v = tl.where(c >= 128, c - 256, c)
    esc = esc & m
    rank = tl.cumsum(esc.to(tl.int32), axis=0) - 1
    base = tl.load(offs + pid)
    w = tl.load(nxt + base + rank, mask=esc, other=0).to(tl.int32)
    v = tl.where(esc, w, v)
    tl.store(out + i, v.to(tl.int16), mask=m)

@triton.jit
def apply_kernel(codes, offs, nxt, basebits, n, sign, W: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64); i = pid * BLOCK + tl.arange(0, BLOCK); m = i < n          # 64-bit: models above 2^31 values (Qwen2.5-3B has 3.09 G) overflowed
    PER: tl.constexpr = 8 // W
    byte = tl.load(codes + i // PER, mask=m, other=0).to(tl.int32)
    c = (byte >> ((i % PER) * W)) & ((1 << W) - 1)
    if W == 1:
        esc = c == 1; v = tl.zeros_like(c)
    elif W == 2:
        esc = c == 3; v = tl.where(c == 1, 1, tl.where(c == 2, -1, 0))
    elif W == 4:
        esc = c == 15; v = c - 7
    else:
        esc = c == 128; v = tl.where(c >= 128, c - 256, c)
    esc = esc & m
    rank = tl.cumsum(esc.to(tl.int32), axis=0) - 1
    base = tl.load(offs + pid)
    w = tl.load(nxt + base + rank, mask=esc, other=0).to(tl.int32)
    v = tl.where(esc, w, v)
    u = tl.load(basebits + i, mask=m, other=0).to(tl.int32) & 0xFFFF
    o = u ^ (((u >> 15) & 1) * 0x7FFF)                       # bit pattern -> ordered integer
    o = (o + sign * v) & 0xFFFF
    u2 = o ^ (((o >> 15) & 1) * 0x7FFF)                      # ordered integer -> bit pattern
    tl.store(basebits + i, u2.to(tl.int16), mask=m)

def ordn(u): return (u ^ np.where(u >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.uint16)
def far_of(d, w):
    if w == 1: return d != 0
    lim = {2: 1, 4: 7, 8: 127}[w]; return (d > lim) | (d < -lim)
def pack_codes(d, w):
    far = far_of(d, w)
    if w == 1: c = far.astype(np.uint8)
    elif w == 2: c = np.zeros(d.size, np.uint8); c[d == 1] = 1; c[d == -1] = 2; c[far] = 3
    elif w == 4: c = (np.clip(d, -7, 7) + 7).astype(np.uint8); c[far] = 15
    else: c = d.astype(np.int8).view(np.uint8).copy(); c[far] = 128
    per = 8 // w; pad = (-c.size) % per
    if pad: c = np.append(c, np.zeros(pad, np.uint8))
    c = c.reshape(-1, per).astype(np.uint16); packed = np.zeros(c.shape[0], np.uint16)
    for j in range(per): packed |= c[:, j] << (j * w)
    nb = (d.size + BLK - 1) // BLK; cnt = np.add.reduceat(far.astype(np.int64), np.arange(0, d.size, BLK)) if d.size else np.zeros(0, np.int64)
    offs = np.concatenate(([0], np.cumsum(cnt)[:-1])).astype(np.int32)
    return packed.astype(np.uint8), offs, d[far]
LADDERS = [tuple(c) for r in range(1, 5) for c in itertools.combinations((1, 2, 4, 8), r)]
def cost(d, ws):
    a = np.abs(d.astype(np.int32)); left = d.size; tot = 0.0
    for w in ws:
        tot += left * w / 8 + ((left + BLK - 1) // BLK) * 4
        left = int({1: (a > 0), 2: (a > 1), 4: (a > 7), 8: (a > 127)}[w].sum())
    return tot + left * 2
def build(d, ws):
    levels = []; cur = d
    for w in ws:
        codes, offs, rest = pack_codes(cur, w); levels.append((w, cur.size, torch.from_numpy(codes).to(dev), torch.from_numpy(offs).to(dev))); cur = rest
    return levels, torch.from_numpy(cur.astype(np.int16)).to(dev)
def switch(basebits, levels, top16, sign):
    nxt = top16
    for w, n, codes, offs in reversed(levels[1:]):
        out = torch.empty(n, dtype=torch.int16, device=dev)
        level_kernel[(triton.cdiv(n, BLK),)](codes, offs, nxt, out, n, W=w, BLOCK=BLK); nxt = out
    w, n, codes, offs = levels[0]
    apply_kernel[(triton.cdiv(n, BLK),)](codes, offs, nxt, basebits, n, sign, W=w, BLOCK=BLK)

def load_bits(repo):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, "model.safetensors")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    mm = np.memmap(path, np.uint8, "r"); parts = []
    for k in sorted((k for k in h if k != "__metadata__" and h[k]["dtype"] in ("F32", "F16", "BF16")), key=lambda k: h[k]["data_offsets"][0]):
        a, b = h[k]["data_offsets"]; x = np.frombuffer(mm[8 + n + a:8 + n + b], {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}[h[k]["dtype"]])
        if h[k]["dtype"] == "F16": x = x.astype(np.float32)
        if x.dtype == np.float32:
            u = x.view(np.uint32).astype(np.uint64); x = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        parts.append(x)
    return np.concatenate(parts)

def run(label, base, ver):
    n = base.size; d = (ordn(ver).astype(np.int32) - ordn(base).astype(np.int32)).astype(np.int16)
    cands = {ws: cost(d, ws) for ws in LADDERS}; ws = min(cands, key=cands.get)
    levels, top = build(d, ws); nbytes = sum(c.numel() + o.numel() * 4 for _, _, c, o in levels) + top.numel() * 2
    gb = torch.from_numpy(base.view(np.int16)).to(dev); truth = torch.from_numpy(ver.view(np.int16)).to(dev); orig = gb.clone(); sync()
    switch(gb, levels, top, 1); sync(); ok1 = bool(torch.equal(gb, truth)); switch(gb, levels, top, -1); sync(); ok2 = bool(torch.equal(gb, orig))
    del truth, orig; torch.cuda.empty_cache()
    t_in = []; t_out = []
    for _ in range(10):
        sync(); t = time.perf_counter(); switch(gb, levels, top, 1); sync(); t_in.append(time.perf_counter() - t)
        sync(); t = time.perf_counter(); switch(gb, levels, top, -1); sync(); t_out.append(time.perf_counter() - t)
    pin = torch.from_numpy(ver.view(np.int16).copy()).pin_memory(); spare = torch.empty_like(gb); tu = []
    for _ in range(5):
        sync(); t = time.perf_counter(); spare.copy_(pin, non_blocking=False); sync(); tu.append(time.perf_counter() - t)
    moved = 2 * n * 2 + nbytes
    say("  %s: %.0f M values; ladder %s = %.1f%% of a full copy (with block offsets); exact: %s, base restored: %s" % (label, n / 1e6, "-".join(map(str, ws + (16,))), 100.0 * nbytes / (n * 2), ok1, ok2))
    say("      switch with the kernel %.1f ms (back %.1f ms) = %.0f GB/s of memory traffic | full copy uploaded from pinned memory %.1f ms (%.1f GB/s) | kernel / upload %.2f" % (
        1000 * min(t_in), 1000 * min(t_out), moved / min(t_in) / 1e9, 1000 * min(tu), n * 2 / min(tu) / 1e9, min(t_in) / min(tu)))
    del gb, spare, pin, levels, top; torch.cuda.empty_cache()

say("card: %s; torch %s; triton %s" % (torch.cuda.get_device_name(0), torch.__version__, triton.__version__))
r = np.random.default_rng(1)
syn_b = r.integers(0, 65536, 50_000_000).astype(np.uint16)
o = ordn(syn_b).astype(np.int32); k = r.random(o.size) < 0.2; o[k] += r.choice(np.array([-300, -2, -1, 1, 2, 9]), int(k.sum()), p=[0.01, 0.1, 0.39, 0.39, 0.1, 0.01])
run("synthetic, 20% moved (mostly 1-2 steps, a few far)", syn_b, ordn((o & 0xFFFF).astype(np.uint16)))
base_repo = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-360M"
for ver_repo in (sys.argv[2:] or ["trantam31/smollm2-360m-e2-pilot-lr1e-5", "ShadyAdham0/smol-sft-test", "HuggingFaceTB/SmolLM2-360M-Instruct"]):
    try: run(ver_repo, load_bits(base_repo), load_bits(ver_repo))
    except Exception as e: say("  %s FAILED: %r" % (ver_repo, repr(e)[:300]))
say("ALL DONE")
