"""Weights kept COMPRESSED IN GPU MEMORY and decoded there, block by block, just before use - measured end to end.
Same GPT-shaped model and real bfloat16 weight values as gpu_onfly.py. Two ways:
  resident     every weight on the GPU as plain 16-bit (the normal way)
  compressed   every weight on the GPU as: one prefix-coded symbol for bits 7..14 (32 interleaved streams, a start
               offset every S symbols) + one raw byte; a block's weights are decoded by a GPU kernel right before the
               block runs and freed right after
Reports seconds per forward pass and peak GPU memory. Prototype layout, not the fdl4 format.
usage: gpu_e2e.py <file of real bfloat16 weights> <width> <layers> <S>"""
import ctypes, heapq, os, sys, time
import numpy as np, torch, torch.nn.functional as F
D, NL, S = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); V, H = 50304, 16; dev = "cuda"; ST = 32 * S
src = np.fromfile(sys.argv[1], np.uint16); pos = 0
def real(shape):
    global pos
    n = int(np.prod(shape)); idx = (pos + np.arange(n, dtype=np.int64)) % src.size; pos = (pos + n) % src.size
    return src[idx].reshape(shape)
SHAPES = (("qkv", (3 * D, D)), ("proj", (D, D)), ("fc", (4 * D, D)), ("out", (D, 4 * D)))
plain = [{k: real(s) for k, s in SHAPES} for _ in range(NL)] + [{"unembed": real((V, D))}]
emb = torch.from_numpy(real((V, D)).view(np.int16).copy()).view(torch.bfloat16).to(dev)
raw_bytes = sum(a.nbytes for b in plain for a in b.values())

# ---- one prefix code for the whole model (lengths <= 11, least significant bit first)
MAXL = 11
freq = np.zeros(256, np.int64)
for b in plain:
    for a in b.values(): freq += np.bincount(((a.reshape(-1)[::7] >> 7) & 0xFF).astype(np.uint8), minlength=256)
freq = np.maximum(freq, 1)                                                     # every symbol gets a code
def lengths(freq):
    f = freq.astype(np.float64).copy()
    while True:
        h = [(f[s], s, None, None) for s in range(256)]; heapq.heapify(h); cnt = 1000
        while len(h) > 1:
            a = heapq.heappop(h); b = heapq.heappop(h); cnt += 1; heapq.heappush(h, (a[0] + b[0], cnt, a, b))
        L = {}; st = [(h[0], 0)]
        while st:
            (w, s, a, b), d = st.pop()
            if a is None: L[s] = d
            else: st.append((a, d + 1)); st.append((b, d + 1))
        if max(L.values()) <= MAXL: return L
        f = np.maximum(f, f.sum() / 2048) + f.sum() / 4096
L = lengths(freq); code = np.zeros(256, np.uint32); ln = np.zeros(256, np.uint32); c = 0; prev = 0
for l, s in sorted((l, s) for s, l in L.items()):
    c <<= (l - prev); prev = l; code[s] = int(format(c, "0%db" % l)[::-1], 2); ln[s] = l; c += 1
lut = np.zeros(1 << MAXL, np.uint16)
for s in L:
    l = int(ln[s]); lut[code[s] | (np.arange(1 << (MAXL - l), dtype=np.uint32) << l)] = s | (l << 8)
def pack(seq):
    st = np.concatenate([[0], np.cumsum(ln[seq].astype(np.int64))]); o = st[:-1]
    cv = code[seq].astype(np.uint64) << (o & 31).astype(np.uint64); wi = o >> 5
    w = np.zeros((int(st[-1]) + 31) // 32 + 1, np.uint64)
    idx = np.flatnonzero(np.r_[True, wi[1:] != wi[:-1]]); w[wi[idx]] = np.bitwise_or.reduceat(cv & np.uint64(0xFFFFFFFF), idx)
    last = np.r_[idx[1:] - 1, len(wi) - 1]; w[wi[last] + 1] |= cv[last] >> np.uint64(32)
    return w[:(int(st[-1]) + 31) // 32].astype(np.uint32), st
def encode(a):                                    # -> GPU tensors (bits, offsets, raw), padded value count, true value count
    u = a.reshape(-1); n = u.size; M = (n + ST - 1) // ST * ST
    if M != n: u = np.concatenate([u, np.zeros(M - n, np.uint16)])
    sym = ((u >> 7) & 0xFF).astype(np.uint8); raw = ((u & 0x7F) | ((u >> 8) & 0x80)).astype(np.uint8)
    words, offs, base = [], [], 0; step = ST * max(1, 2_000_000 // ST)          # in slices, each starting on a word boundary
    for i in range(0, M, step):
        seq = sym[i:i + step].reshape(-1, S, 32).transpose(0, 2, 1).reshape(-1); w, st = pack(seq)
        offs.append(base + st[:seq.size:S]); words.append(w); base += 32 * w.size
    words.append(np.zeros(4, np.uint32)); wd = np.concatenate(words); of = np.concatenate(offs); assert base < 2 ** 32
    return (torch.from_numpy(wd.view(np.int32)).to(dev), torch.from_numpy(of.astype(np.uint32).view(np.int32)).to(dev), torch.from_numpy(raw).to(dev), M, n)

SRC = r'''
extern "C" __global__ void decode_il(const unsigned int* bits, const unsigned int* off, const unsigned short* lut, const unsigned char* raw,
                                     unsigned short* out, unsigned int S, unsigned long long n)
{
    unsigned long long c = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x, i = (c >> 5) * 32ull * S + (c & 31), e = i + 32ull * S;
    if (i >= n) return;
    unsigned long long bp = off[c];
    while (i < e) {
        unsigned long long wi = bp >> 5; unsigned int sh = (unsigned int)(bp & 31);
        unsigned long long w = (((unsigned long long)bits[wi + 1] << 32) | bits[wi]) >> sh;
        for (int k = 0; k < 3 && i < e; k++, i += 32) {
            unsigned int t = lut[w & 2047], l = t >> 8, r = raw[i];
            out[i] = (unsigned short)(((t & 255) << 7) | (r & 0x7F) | ((r & 0x80) << 8));
            w >>= l; bp += l;
        }
    }
}
'''
lib = os.path.join(os.path.dirname(torch.__file__), "lib"); os.add_dll_directory(lib)
nvrtc = ctypes.CDLL(os.path.join(lib, "nvrtc64_120_0.dll")); cu = ctypes.WinDLL("nvcuda.dll")
def ck(r, what):
    if r != 0: raise RuntimeError("%s failed with code %d" % (what, r))
prog = ctypes.c_void_p(); ck(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"dec.cu", 0, None, None), "create")
ck(nvrtc.nvrtcCompileProgram(prog, 1, (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_89")), "compile")
sz = ctypes.c_size_t(); ck(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)), "ptx size"); ptx = ctypes.create_string_buffer(sz.value); ck(nvrtc.nvrtcGetPTX(prog, ptx), "ptx")
ctx = ctypes.c_void_p(); ck(cu.cuCtxGetCurrent(ctypes.byref(ctx)), "context"); assert ctx.value
mod = ctypes.c_void_p(); ck(cu.cuModuleLoadData(ctypes.byref(mod), ptx), "module load")
KF = ctypes.c_void_p(); ck(cu.cuModuleGetFunction(ctypes.byref(KF), mod, b"decode_il"), "get function")
cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
g_lut = torch.from_numpy(lut.view(np.int16)).to(dev)
def decode(enc, shape):                           # queued on the GPU like any other operation; no waiting here
    bits, off, raw, M, n = enc; out = torch.empty(M, dtype=torch.int16, device=dev)
    args = [ctypes.c_void_p(bits.data_ptr()), ctypes.c_void_p(off.data_ptr()), ctypes.c_void_p(g_lut.data_ptr()), ctypes.c_void_p(raw.data_ptr()),
            ctypes.c_void_p(out.data_ptr()), ctypes.c_uint(S), ctypes.c_ulonglong(M)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
    ck(cu.cuLaunchKernel(KF, (M // S + 255) // 256, 1, 1, 256, 1, 1, 0, None, arr, None), "launch")
    return out[:n].view(torch.bfloat16).view(shape)

def block(x, w):
    B, T, _ = x.shape
    h = F.layer_norm(x, (D,)); q, k, v = F.linear(h, w["qkv"]).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
    x = x + F.linear(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D), w["proj"])
    return x + F.linear(F.gelu(F.linear(F.layer_norm(x, (D,)), w["fc"])), w["out"])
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
        for _ in range(25): forward(ids, fetch)                                 # warm-up: a laptop GPU sleeps between short jobs
        torch.cuda.reset_peak_memory_stats(); ts = []
        for _ in range(9): t = time.perf_counter(); forward(ids, fetch); ts.append(time.perf_counter() - t)
        out[(B, T)] = (float(np.median(ts)), min(ts), max(ts), torch.cuda.max_memory_allocated() / 1e9)
    print("   %-36s" % name + "  ".join("%7.4f s (%.4f-%.4f) %5.2f GB" % out[b] for b in BATCHES), flush=True)
    return out
def tt(a): return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
RES = [{k: tt(a).to(dev) for k, a in blk.items()} for blk in plain]
print("model (bfloat16): width %d, %d blocks, %.0f M parameters decoded on the fly = %.2f GB plain; %s; one thread per %d values" % (D, NL, raw_bytes / 2e6, raw_bytes / 1e9, torch.cuda.get_device_name(0), S))
print("\nseconds per forward pass, median of 9 after warm-up (range), and peak GPU memory;   batches (sequences x tokens): " + ", ".join("%dx%d" % b for b in BATCHES))
ids0 = torch.randint(0, V, (2, 64), device=dev); y_ref = forward(ids0, lambda i: RES[i]).clone()
r0 = run("resident (normal)", lambda i: RES[i]); del RES; torch.cuda.empty_cache()
t = time.perf_counter(); ENC = [{k: (encode(a), a.shape) for k, a in blk.items()} for blk in plain]; tprep = time.perf_counter() - t
gpu_comp = sum(e[0].numel() * 4 + e[1].numel() * 4 + e[2].numel() for blk in ENC for e, _ in blk.values())
fetch_gpu = lambda i: {k: decode(e, shp) for k, (e, shp) in ENC[i].items()}
same = bool(torch.equal(forward(ids0, fetch_gpu), y_ref))
exact = all(bool(torch.equal(decode(e, shp).view(torch.int16).cpu(), torch.from_numpy(plain[i][k].view(np.int16)))) for i, blk in enumerate(ENC) for k, (e, shp) in blk.items())
r1 = run("compressed on the GPU, decoded there", fetch_gpu)
print("\nweights restored bit for bit: %s; model output identical to the normal way: %s" % (exact, same))
print("GPU memory held by the weights: plain %.3f GB, compressed %.3f GB (%.1f%%, of which start offsets %.2f%%) -> saves %.0f%%" % (
    raw_bytes / 1e9, gpu_comp / 1e9, 100.0 * gpu_comp / raw_bytes, 100.0 * sum(e[1].numel() * 4 for blk in ENC for e, _ in blk.values()) / raw_bytes, 100.0 * (1 - gpu_comp / raw_bytes)))
print("slowdown against the normal way and the decode speed it implies:")
for b in BATCHES:
    d = r1[b][0] - r0[b][0]
    print("   %2dx%-4d tokens: x%.2f  (+%.1f ms per pass; all weights decoded in that time = %.0f GB/s); peak GPU memory %.2f -> %.2f GB" % (
        b[0], b[1], r1[b][0] / r0[b][0], 1000 * d, raw_bytes / 1e9 / d if d > 0 else float("inf"), r0[b][3], r1[b][3]), flush=True)
