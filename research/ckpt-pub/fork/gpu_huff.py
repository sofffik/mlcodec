"""First GPU-side decoder experiment: can prefix-coded 16-bit weights be decoded on the graphics card fast enough?
Real bfloat16 weights are split as in our planes layout: bits 7..14 (the exponent) become one prefix-coded symbol
(codes of at most 11 bits), the sign and the low 7 bits stay as a raw byte. The coded stream gets a start offset every
S symbols; one GPU thread decodes one run of S symbols and writes the finished 16-bit values.
No new software: the CUDA source is compiled with the NVRTC library that ships inside PyTorch and launched through
the driver, sharing PyTorch's GPU memory.
usage: gpu_huff.py <file of real bfloat16 weights> [values]"""
import ctypes, heapq, os, sys, time
import numpy as np, torch
N = int(sys.argv[2]) if len(sys.argv) > 2 else 60_000_000
u = np.fromfile(sys.argv[1], np.uint16, N); N = u.size
sym = ((u >> 7) & 0xFF).astype(np.uint8); raw = ((u & 0x7F) | ((u >> 8) & 0x80)).astype(np.uint8)

# ---- prefix code, lengths limited to 11 bits, stored LSB-first (bit-reversed canonical codes)
MAXL = 11
def lengths(freq):
    f = freq.astype(np.float64).copy()
    while True:
        h = [(f[s], s, None, None) for s in range(256) if freq[s]]; heapq.heapify(h); cnt = 1000
        if len(h) == 1: return {h[0][1]: 1}
        while len(h) > 1:
            a = heapq.heappop(h); b = heapq.heappop(h); cnt += 1; heapq.heappush(h, (a[0] + b[0], cnt, a, b))
        L = {}; st = [(h[0], 0)]
        while st:
            (w, s, a, b), d = st.pop()
            if a is None: L[s] = d
            else: st.append((a, d + 1)); st.append((b, d + 1))
        if max(L.values()) <= MAXL: return L
        f = np.where(freq > 0, np.maximum(f, f.sum() / 4096), 0); f = np.where(freq > 0, f + f.sum() / 2048, 0)   # flatten the tail and try again
freq = np.bincount(sym, minlength=256); L = lengths(freq)
code = np.zeros(256, np.uint32); ln = np.zeros(256, np.uint32); c = 0; prev = 0
for l, s in sorted((l, s) for s, l in L.items()):
    c <<= (l - prev); prev = l; code[s] = int(format(c, "0%db" % l)[::-1], 2); ln[s] = l; c += 1
lut = np.zeros(1 << MAXL, np.uint16)
for s in L:
    l = int(ln[s]); lut[code[s] | (np.arange(1 << (MAXL - l), dtype=np.uint32) << l)] = s | (l << 8)
def pack(seq):                                    # codes of a symbol sequence, least significant bit first -> (32-bit words, bit offset of every symbol)
    st = np.concatenate([[0], np.cumsum(ln[seq].astype(np.int64))]); o = st[:-1]
    cv = code[seq].astype(np.uint64) << (o & 31).astype(np.uint64); wi = o >> 5
    w = np.zeros(int(st[-1]) // 32 + 4, np.uint64)
    idx = np.flatnonzero(np.r_[True, wi[1:] != wi[:-1]]); w[wi[idx]] = np.bitwise_or.reduceat(cv & np.uint64(0xFFFFFFFF), idx)
    last = np.r_[idx[1:] - 1, len(wi) - 1]; w[wi[last] + 1] |= cv[last] >> np.uint64(32)                     # a code may spill into the next word
    return w.astype(np.uint32), st
words, start = pack(sym); total = int(start[-1])
p = freq[freq > 0] / N; print("%.0f M real bfloat16 values (%.0f MB). Exponent symbol: entropy %.3f bits, coded %.3f bits; coded part + raw byte = %.1f%% of the 16 bits" % (
    N / 1e6, N * 2 / 1e6, float(-(p * np.log2(p)).sum()), total / N, 100.0 * (total / N + 8) / 16), flush=True)

# ---- compile and load the kernel
SRC = r'''
extern "C" __global__ void decode(const unsigned int* bits, const unsigned int* off, const unsigned short* lut, const unsigned char* raw,
                                  unsigned short* out, unsigned int S, unsigned long long n)
{
    unsigned long long c = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x, i = c * S, e = i + S;
    if (i >= n) return;
    if (e > n) e = n;
    unsigned long long bp = off[c];
    while (i < e) {
        unsigned long long wi = bp >> 5; unsigned int sh = (unsigned int)(bp & 31);
        unsigned long long w = (((unsigned long long)bits[wi + 1] << 32) | bits[wi]) >> sh;      /* at least 33 valid bits: three codes */
        for (int k = 0; k < 3 && i < e; k++, i++) {
            unsigned int t = lut[w & 2047], l = t >> 8, r = raw[i];
            out[i] = (unsigned short)(((t & 255) << 7) | (r & 0x7F) | ((r & 0x80) << 8));
            w >>= l; bp += l;
        }
    }
}
/* 32 neighbouring threads share a stretch of 32*S values: thread t owns values t, t+32, t+64, ... of it, so at every
   step the 32 threads read and write 32 neighbouring bytes (one memory transaction instead of 32) */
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
extern "C" __global__ void decode_sm(const unsigned int* bits, const unsigned int* off, const unsigned short* lut, const unsigned char* raw,
                                     unsigned short* out, unsigned int S, unsigned long long n)
{
    __shared__ unsigned short tab[2048];                                      /* the table in on-chip memory, as DFloat11 does */
    for (int j = threadIdx.x; j < 2048; j += blockDim.x) tab[j] = lut[j];
    __syncthreads();
    unsigned long long c = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x, i = c * S, e = i + S;
    if (i >= n) return;
    if (e > n) e = n;
    unsigned long long bp = off[c];
    while (i < e) {
        unsigned long long wi = bp >> 5; unsigned int sh = (unsigned int)(bp & 31);
        unsigned long long w = (((unsigned long long)bits[wi + 1] << 32) | bits[wi]) >> sh;
        for (int k = 0; k < 3 && i < e; k++, i++) {
            unsigned int t = tab[w & 2047], l = t >> 8, r = raw[i];
            out[i] = (unsigned short)(((t & 255) << 7) | (r & 0x7F) | ((r & 0x80) << 8));
            w >>= l; bp += l;
        }
    }
}
'''
lib = os.path.join(os.path.dirname(torch.__file__), "lib"); os.add_dll_directory(lib)
nvrtc = ctypes.CDLL(os.path.join(lib, "nvrtc64_120_0.dll")); cu = ctypes.WinDLL("nvcuda.dll")
torch.zeros(1, device="cuda")                                                 # PyTorch creates the GPU context; we borrow it
def ck(r, what):
    if r != 0: raise RuntimeError("%s failed with code %d" % (what, r))
prog = ctypes.c_void_p(); ck(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"dec.cu", 0, None, None), "create")
opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_89")
r = nvrtc.nvrtcCompileProgram(prog, 1, opts)
if r != 0:
    sz = ctypes.c_size_t(); nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz)); buf = ctypes.create_string_buffer(sz.value); nvrtc.nvrtcGetProgramLog(prog, buf)
    raise RuntimeError("compile failed:\n" + buf.value.decode(errors="replace")[:1500])
sz = ctypes.c_size_t(); ck(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)), "ptx size"); ptx = ctypes.create_string_buffer(sz.value); ck(nvrtc.nvrtcGetPTX(prog, ptx), "ptx")
ctx = ctypes.c_void_p(); ck(cu.cuCtxGetCurrent(ctypes.byref(ctx)), "context"); assert ctx.value, "no current GPU context"
mod = ctypes.c_void_p(); ck(cu.cuModuleLoadData(ctypes.byref(mod), ptx), "module load")
cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
def kernel(name):
    f = ctypes.c_void_p(); ck(cu.cuModuleGetFunction(ctypes.byref(f), mod, name), "get function"); return f
K = {"table in ordinary GPU memory": kernel(b"decode"), "table in on-chip shared memory": kernel(b"decode_sm")}
KIL = kernel(b"decode_il")

g_bits = torch.from_numpy(words.view(np.int32)).cuda(); g_lut = torch.from_numpy(lut.view(np.int16)).cuda(); g_raw = torch.from_numpy(raw).cuda()
g_out = torch.zeros(N, dtype=torch.int16, device="cuda"); g_true = torch.from_numpy(u.view(np.int16)).cuda()
def launch(fn, g_off, S, bs=256):
    nchunk = (N + S - 1) // S; grid = (nchunk + bs - 1) // bs
    args = [ctypes.c_void_p(g_bits.data_ptr()), ctypes.c_void_p(g_off.data_ptr()), ctypes.c_void_p(g_lut.data_ptr()), ctypes.c_void_p(g_raw.data_ptr()),
            ctypes.c_void_p(g_out.data_ptr()), ctypes.c_uint(S), ctypes.c_ulonglong(N)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
    ck(cu.cuLaunchKernel(fn, grid, 1, 1, bs, 1, 1, 0, None, arr, None), "launch"); torch.cuda.synchronize()
def timed(f, n=15):
    ts = []
    for _ in range(n): t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), min(ts), max(ts)
m, lo, hi = timed(lambda: (g_out.copy_(g_true), torch.cuda.synchronize()))
print("for scale: a plain copy of the same weights inside the GPU runs at %.0f GB/s" % (N * 2 / 1e9 / m))
print("\nGPU decode, GB/s of finished 16-bit weights, median of 15 (range); 'index' = start offsets as a share of the raw weights (32-bit offsets / 16-bit)")
for S in (() if len(sys.argv) > 3 else (16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 131072)):
    g_off = torch.from_numpy(start[:N:S].astype(np.uint32).view(np.int32).copy()).cuda(); line = "   one thread per %6d values, %8d threads, index %5.2f%% / %5.2f%%:" % (S, (N + S - 1) // S, 100.0 * 32 / (S * 16), 100.0 * 16 / (S * 16))
    for label, fn in K.items():
        g_out.zero_(); launch(fn, g_off, S); ok = bool(torch.equal(g_out, g_true))
        m, lo, hi = timed(lambda: launch(fn, g_off, S)); line += "   %s %6.1f (%.1f-%.1f)%s" % (label.split(" in ")[1], N * 2 / 1e9 / m, N * 2 / 1e9 / hi, N * 2 / 1e9 / lo, "" if ok else " WRONG OUTPUT")
    print(line, flush=True)

print()
print("the same with 32 interleaved streams per stretch (neighbouring threads touch neighbouring memory):")
for S in ([int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else (64, 128, 256, 512, 1024, 4096)):
    M = N // (32 * S) * (32 * S); seq = sym[:M].reshape(-1, S, 32).transpose(0, 2, 1).reshape(-1); w2, st2 = pack(seq)
    g_bits = torch.from_numpy(w2.view(np.int32)).cuda(); g_off = torch.from_numpy(st2[:M:S].astype(np.uint32).view(np.int32).copy()).cuda()
    def go():
        args = [ctypes.c_void_p(g_bits.data_ptr()), ctypes.c_void_p(g_off.data_ptr()), ctypes.c_void_p(g_lut.data_ptr()), ctypes.c_void_p(g_raw.data_ptr()),
                ctypes.c_void_p(g_out.data_ptr()), ctypes.c_uint(S), ctypes.c_ulonglong(M)]
        arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        ck(cu.cuLaunchKernel(KIL, (M // S + 255) // 256, 1, 1, 256, 1, 1, 0, None, arr, None), "launch"); torch.cuda.synchronize()
    g_out.zero_(); go(); ok = bool(torch.equal(g_out[:M], g_true[:M]))
    for _ in range(int(os.environ.get('WARM', '0'))): go()                 # keep the card busy first, so a laptop GPU leaves its power-saving state
    m, lo, hi = timed(go, 41)
    print("   one thread per %6d values, %8d threads, index %5.2f%% / %5.2f%%:   %6.1f GB/s (%.1f-%.1f)%s" % (
        S, M // S, 100.0 * 32 / (S * 16), 100.0 * 16 / (S * 16), M * 2 / 1e9 / m, M * 2 / 1e9 / hi, M * 2 / 1e9 / lo, "" if ok else " WRONG OUTPUT"), flush=True)
