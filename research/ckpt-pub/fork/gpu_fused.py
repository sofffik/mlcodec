"""Multiplying straight from the compressed stream: y = W x computed by a GPU kernel that decodes W as it goes and
never writes the decoded weights anywhere. The case it is for: one request at a time (matrix times one vector), where
the whole cost is reading W from memory - and compressed W is 32% less to read.
Compared, per matrix, on real bfloat16 weight values:
  plain      W resident as bfloat16, torch F.linear                       (the normal way)
  two-step   W compressed on the GPU, decoded to memory, then F.linear   (the published approach, in our layout)
  fused      W compressed on the GPU, decoded inside the multiplication  (this experiment)
Layout as in gpu_e2e.py: prefix-coded exponent symbol in 32 interleaved streams with a start offset every S symbols,
one raw byte per value.
usage: gpu_fused.py <file of real bfloat16 weights> <width> <S>"""
import ctypes, heapq, os, sys, time
import numpy as np, torch, torch.nn.functional as F
D, S = int(sys.argv[2]), int(sys.argv[3]); V = 50304; dev = "cuda"; ST = 32 * S
src = np.fromfile(sys.argv[1], np.uint16); pos = 0
def real(shape):
    global pos
    n = int(np.prod(shape)); idx = (pos + np.arange(n, dtype=np.int64)) % src.size; pos = (pos + n) % src.size
    return src[idx].reshape(shape)
MATS = (("attention q,k,v", (3 * D, D)), ("attention out", (D, D)), ("mlp in", (4 * D, D)), ("mlp out", (D, 4 * D)), ("output layer", (V, D)))
MAXL = 11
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
def make_code(u):
    freq = np.maximum(np.bincount(((u.reshape(-1)[::5] >> 7) & 0xFF).astype(np.uint8), minlength=256), 1)
    L = lengths(freq); code = np.zeros(256, np.uint32); ln = np.zeros(256, np.uint32); c = 0; prev = 0
    for l, s in sorted((l, s) for s, l in L.items()):
        c <<= (l - prev); prev = l; code[s] = int(format(c, "0%db" % l)[::-1], 2); ln[s] = l; c += 1
    lut = np.zeros(1 << MAXL, np.uint16)
    for s in L:
        l = int(ln[s]); lut[code[s] | (np.arange(1 << (MAXL - l), dtype=np.uint32) << l)] = s | (l << 8)
    return code, ln, lut
def encode(a, code, ln):
    u = a.reshape(-1); n = u.size; M = (n + ST - 1) // ST * ST
    if M != n: u = np.concatenate([u, np.zeros(M - n, np.uint16)])
    sym = ((u >> 7) & 0xFF).astype(np.uint8); raw = ((u & 0x7F) | ((u >> 8) & 0x80)).astype(np.uint8)
    words, offs, base = [], [], 0; step = ST * max(1, 2_000_000 // ST)
    for i in range(0, M, step):
        seq = sym[i:i + step].reshape(-1, S, 32).transpose(0, 2, 1).reshape(-1)
        st = np.concatenate([[0], np.cumsum(ln[seq].astype(np.int64))]); o = st[:-1]
        cv = code[seq].astype(np.uint64) << (o & 31).astype(np.uint64); wi = o >> 5; nw = (int(st[-1]) + 31) // 32
        w = np.zeros(nw + 1, np.uint64); idx = np.flatnonzero(np.r_[True, wi[1:] != wi[:-1]]); w[wi[idx]] = np.bitwise_or.reduceat(cv & np.uint64(0xFFFFFFFF), idx)
        last = np.r_[idx[1:] - 1, len(wi) - 1]; w[wi[last] + 1] |= cv[last] >> np.uint64(32)
        offs.append(base + st[:seq.size:S]); words.append(w[:nw].astype(np.uint32)); base += 32 * nw
    words.append(np.zeros(4, np.uint32)); wd = np.concatenate(words); of = np.concatenate(offs)
    return (torch.from_numpy(wd.view(np.int32)).to(dev), torch.from_numpy(of.astype(np.uint32).view(np.int32)).to(dev), torch.from_numpy(raw).to(dev), M, n)

SRC = r'''
#define CODE(i) unsigned int t = lut[w & 2047], l = t >> 8, r = raw[i]; unsigned int v = ((t & 255) << 7) | (r & 0x7F) | ((r & 0x80) << 8); w >>= l; bp += l;
extern "C" __global__ void decode_il(const unsigned int* bits, const unsigned int* off, const unsigned short* lut, const unsigned char* raw,
                                     unsigned short* out, unsigned int S, unsigned long long n)
{
    unsigned long long c = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x, i = (c >> 5) * 32ull * S + (c & 31), e = i + 32ull * S;
    if (i >= n) return;
    unsigned long long bp = off[c];
    while (i < e) {
        unsigned long long wi = bp >> 5; unsigned int sh = (unsigned int)(bp & 31);
        unsigned long long w = (((unsigned long long)bits[wi + 1] << 32) | bits[wi]) >> sh;
        for (int k = 0; k < 3 && i < e; k++, i += 32) { CODE(i) out[i] = (unsigned short)v; }
    }
}
/* y += W x, W of R rows and C columns (C a multiple of 32) stored row after row. The 32 threads of a group walk a
   stretch in step, each on its own column residue; whenever a row ends they add up their partial sums. */
extern "C" __global__ void matvec(const unsigned int* bits, const unsigned int* off, const unsigned short* lut, const unsigned char* raw,
                                  const float* x, float* y, unsigned int S, unsigned long long n, unsigned int C)
{
    unsigned long long c = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x, i = (c >> 5) * 32ull * S + (c & 31), e = i + 32ull * S;
    if (i >= n) return;
    if (e > n + 31) e = n + (c & 31);                                          /* stop at the true end of the matrix (same step for all 32) */
    unsigned long long bp = off[c], row = i / C; unsigned int col = (unsigned int)(i % C), lane = (unsigned int)(c & 31);
    float acc = 0.f;
    while (i < e) {
        unsigned long long wi = bp >> 5; unsigned int sh = (unsigned int)(bp & 31);
        unsigned long long w = (((unsigned long long)bits[wi + 1] << 32) | bits[wi]) >> sh;
        for (int k = 0; k < 3 && i < e; k++, i += 32) {
            CODE(i)
            acc += __uint_as_float(v << 16) * x[col];                          /* bfloat16 is the top half of a float32 */
            col += 32;
            if (col >= C) {
                float s = acc;
                for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (lane == 0) atomicAdd(&y[row], s);
                acc = 0.f; col -= C; row++;
            }
        }
    }
    if (col > lane) {                                                           /* the stretch ended in the middle of a row */
        float s = acc;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) atomicAdd(&y[row], s);
    }
}
'''
lib = os.path.join(os.path.dirname(torch.__file__), "lib"); os.add_dll_directory(lib)
nvrtc = ctypes.CDLL(os.path.join(lib, "nvrtc64_120_0.dll")); cu = ctypes.WinDLL("nvcuda.dll"); torch.zeros(1, device=dev)
def ck(r, what):
    if r != 0: raise RuntimeError("%s failed with code %d" % (what, r))
prog = ctypes.c_void_p(); ck(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"k.cu", 0, None, None), "create")
if nvrtc.nvrtcCompileProgram(prog, 1, (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_89")) != 0:
    sz = ctypes.c_size_t(); nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz)); buf = ctypes.create_string_buffer(sz.value); nvrtc.nvrtcGetProgramLog(prog, buf); raise RuntimeError(buf.value.decode(errors="replace")[:1500])
sz = ctypes.c_size_t(); ck(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)), "ptx size"); ptx = ctypes.create_string_buffer(sz.value); ck(nvrtc.nvrtcGetPTX(prog, ptx), "ptx")
ctx = ctypes.c_void_p(); ck(cu.cuCtxGetCurrent(ctypes.byref(ctx)), "context"); assert ctx.value
mod = ctypes.c_void_p(); ck(cu.cuModuleLoadData(ctypes.byref(mod), ptx), "module load")
def kern(name):
    f = ctypes.c_void_p(); ck(cu.cuModuleGetFunction(ctypes.byref(f), mod, name), "get function"); return f
KD, KM = kern(b"decode_il"), kern(b"matvec")
cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
def launch(fn, M, args):
    arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
    ck(cu.cuLaunchKernel(fn, (M // S + 255) // 256, 1, 1, 256, 1, 1, 0, None, arr, None), "launch")
P = lambda t: ctypes.c_void_p(t.data_ptr())
def per_call(f, n=200, warm=300):
    for _ in range(warm): f()
    torch.cuda.synchronize(); best = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); best.append((time.perf_counter() - t) / n)
    return float(np.median(best)), min(best), max(best)

print("one request at a time: matrix times one vector, real bfloat16 weights, %s; one thread per %d values" % (torch.cuda.get_device_name(0), S))
print("%-18s %14s %8s | %-24s %-30s %-30s | %s" % ("matrix", "rows x cols", "MB", "plain, ms per multiply", "two-step (decode, multiply)", "fused (multiply from stream)", "largest error of fused vs exact, relative"))
tot = [0.0, 0.0, 0.0]; totb = 0
for name, (R, C) in MATS:
    a = real((R, C)); code, ln, lut = make_code(a); enc = encode(a, code, ln); bits, off, raw, M, n = enc; g_lut = torch.from_numpy(lut.view(np.int16)).to(dev)
    W = torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16).to(dev)
    x32 = torch.randn(C, device=dev, generator=torch.Generator(dev).manual_seed(R + C)); xb = x32.to(torch.bfloat16); x32 = xb.float().contiguous()   # the same numbers for all three ways
    y = torch.zeros(R, dtype=torch.float32, device=dev); buf = torch.empty(M, dtype=torch.int16, device=dev)
    def plain(): return F.linear(xb, W)
    def two_step():
        launch(KD, M, [P(bits), P(off), P(g_lut), P(raw), P(buf), ctypes.c_uint(S), ctypes.c_ulonglong(M)])
        return F.linear(xb, buf[:n].view(torch.bfloat16).view(R, C))
    def fused():
        y.zero_(); launch(KM, M, [P(bits), P(off), P(g_lut), P(raw), P(x32), P(y), ctypes.c_uint(S), ctypes.c_ulonglong(n), ctypes.c_uint(C)]); return y
    ref = (W.double() @ x32.double()); got = fused().double(); torch.cuda.synchronize()
    err = float(((got - ref).abs().max() / ref.abs().max()))
    okd = bool(torch.equal(two_step().float(), plain().float()))
    tp, tt_, tf = per_call(plain), per_call(two_step), per_call(fused)
    comp = (bits.numel() * 4 + off.numel() * 4 + raw.numel()) / (n * 2)
    print("%-18s %14s %8.1f | %7.3f (%.3f-%.3f)   %7.3f (%.3f-%.3f) x%-5.2f   %7.3f (%.3f-%.3f) x%-5.2f | %.1e%s; stored at %.1f%%" % (
        name, "%d x %d" % (R, C), n * 2 / 1e6, 1e3 * tp[0], 1e3 * tp[1], 1e3 * tp[2], 1e3 * tt_[0], 1e3 * tt_[1], 1e3 * tt_[2], tt_[0] / tp[0], 1e3 * tf[0], 1e3 * tf[1], 1e3 * tf[2], tf[0] / tp[0], err, "" if okd else " (two-step WRONG)", 100 * comp), flush=True)
    for k, v in enumerate((tp[0], tt_[0], tf[0])): tot[k] += v * 1000
    totb += n * 2
    del W, buf, bits, off, raw
print("all five together: plain %.3f ms, two-step %.3f ms (x%.2f), fused %.3f ms (x%.2f); weights read per second: plain %.0f GB/s, fused %.0f GB/s of plain-equivalent" % (
    tot[0], tot[1], tot[1] / tot[0], tot[2], tot[2] / tot[0], totb / 1e9 / (tot[0] / 1e3), totb / 1e9 / (tot[2] / 1e3)))
