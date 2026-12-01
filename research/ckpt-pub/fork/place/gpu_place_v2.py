"""Sofi's CPU+GPU placement idea, built and measured. A GPT-shaped bfloat16 model with real weight values; a GPU memory
budget for the weights of 25 / 40 / 50 / 60 % of the model; every tensor in one of five tiers:
  A  plain on the card                        P  plain in pinned RAM, uploaded every pass (ordinary offload)
  B  compressed on the card, decoded there     C  compressed in pinned RAM, uploaded compressed, decoded on the card
  D  the raw byte (sign + 7 low bits) stays on the card; only the coded exponent byte (+ start offsets) is uploaded
Strategies: ordinary (A + P), B + P, all C, D + C, the table's mix, and the PLANNER (per tensor, from measured costs,
with the next block uploaded on a separate CUDA stream while this one computes). Each strategy runs with and without that
overlap. All bit-exact: every decoded tensor is compared with the plain weights, every model output with the resident one.
usage: gpu_place.py <real bf16 weights file> <width> <blocks>"""
import ctypes, heapq, itertools, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
D, NL = int(sys.argv[2]), int(sys.argv[3]); V, H, S = 50304, 16, 256; ST = 32 * S; dev = "cuda"
src = np.fromfile(sys.argv[1], np.uint16); pos = 0
def real(shape):
    global pos
    n = int(np.prod(shape)); idx = (pos + np.arange(n, dtype=np.int64)) % src.size; pos = (pos + n) % src.size
    return src[idx].reshape(shape)
SHAPES = (("qkv", (3 * D, D)), ("proj", (D, D)), ("fc", (4 * D, D)), ("out", (D, 4 * D)))
ORDER = [(i, k, s) for i in range(NL) for k, s in SHAPES] + [(NL, "unembed", (V, D))]          # order of use in a pass
emb = torch.from_numpy(real((V, D)).view(np.int16).copy()).view(torch.bfloat16).to(dev)       # resident in every strategy
# ---- prefix code of the exponent byte (bits 7..14), one table for the model, lengths <= 11
MAXL = 11; save = pos; freq = np.zeros(256, np.int64)
for _, _, s in ORDER: freq += np.bincount(((real(s).reshape(-1)[::13] >> 7) & 0xFF).astype(np.uint8), minlength=256)
pos = save; freq = np.maximum(freq, 1)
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
def encode(a):                                       # -> (coded exponents: words, offsets) and raw bytes, as CPU tensors; padded count
    u = a.reshape(-1); n = u.size; M = (n + ST - 1) // ST * ST
    if M != n: u = np.concatenate([u, np.zeros(M - n, np.uint16)])
    sym = ((u >> 7) & 0xFF).astype(np.uint8); raw = ((u & 0x7F) | ((u >> 8) & 0x80)).astype(np.uint8)
    words, offs, base = [], [], 0; step = ST * max(1, 2_000_000 // ST)
    for i in range(0, M, step):
        seq = sym[i:i + step].reshape(-1, S, 32).transpose(0, 2, 1).reshape(-1); w, st = pack(seq)
        offs.append(base + st[:seq.size:S]); words.append(w); base += 32 * w.size
    words.append(np.zeros(4, np.uint32)); wd = np.concatenate(words); of = np.concatenate(offs).astype(np.uint32)
    return torch.from_numpy(wd.view(np.int32)), torch.from_numpy(of.view(np.int32)), torch.from_numpy(raw), M, n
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
libdir = os.path.join(os.path.dirname(torch.__file__), "lib"); os.add_dll_directory(libdir)
nvrtc = ctypes.CDLL(os.path.join(libdir, "nvrtc64_120_0.dll")); cu = ctypes.WinDLL("nvcuda.dll")
def ck(r, what):
    if r != 0: raise RuntimeError("%s failed with code %d" % (what, r))
prog = ctypes.c_void_p(); ck(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"dec.cu", 0, None, None), "create")
ck(nvrtc.nvrtcCompileProgram(prog, 1, (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_89")), "compile")
sz = ctypes.c_size_t(); ck(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)), "ptx size"); ptx = ctypes.create_string_buffer(sz.value); ck(nvrtc.nvrtcGetPTX(prog, ptx), "ptx")
torch.zeros(1, device=dev); ctx = ctypes.c_void_p(); ck(cu.cuCtxGetCurrent(ctypes.byref(ctx)), "context")
mod = ctypes.c_void_p(); ck(cu.cuModuleLoadData(ctypes.byref(mod), ptx), "module"); KF = ctypes.c_void_p(); ck(cu.cuModuleGetFunction(ctypes.byref(KF), mod, b"decode_il"), "function")
cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
g_lut = torch.from_numpy(lut.view(np.int16)).to(dev)
def decode(bits, off, raw, M, n, shape):            # on the current torch stream
    out = torch.empty(M, dtype=torch.int16, device=dev)
    args = [ctypes.c_void_p(bits.data_ptr()), ctypes.c_void_p(off.data_ptr()), ctypes.c_void_p(g_lut.data_ptr()), ctypes.c_void_p(raw.data_ptr()),
            ctypes.c_void_p(out.data_ptr()), ctypes.c_uint(S), ctypes.c_ulonglong(M)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
    ck(cu.cuLaunchKernel(KF, (M // S + 255) // 256, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), arr, None), "launch")
    return out[:n].view(torch.bfloat16).view(shape)
# ---- every tensor in every form, once, in pinned RAM (plain + compressed parts)
T = []
for i, k, s in ORDER:
    a = real(s); bits, off, raw, M, n = encode(a)
    T.append({"i": i, "k": k, "shape": s, "plain": torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).pin_memory(),
              "bits": bits.pin_memory(), "off": off.pin_memory(), "raw": raw.pin_memory(), "M": M, "n": n})
    del a
for t in T:
    t["s"] = t["plain"].numel() * 2; t["e"] = t["bits"].numel() * 4 + t["off"].numel() * 4; t["r"] = t["raw"].numel()
MODEL = sum(t["s"] for t in T); COMP = sum(t["e"] + t["r"] for t in T)
print("model: width %d, %d blocks + unembedding = %d tensors, %.3f GB bf16 offloadable (embedding %.2f GB resident); compressed %.1f%% (exponent code + offsets %.1f%%, raw byte %.1f%%); %s" % (
    D, NL, len(T), MODEL / 1e9, emb.numel() * 2 / 1e9, 100 * COMP / MODEL, 100 * sum(t["e"] for t in T) / MODEL, 100 * sum(t["r"] for t in T) / MODEL, torch.cuda.get_device_name(0)), flush=True)
# ---- exactness of the decoder on every tensor
ok = True
for t in T:
    g = decode(t["bits"].to(dev), t["off"].to(dev), t["raw"].to(dev), t["M"], t["n"], t["shape"])
    ok &= bool(torch.equal(g.view(torch.int16).cpu(), t["plain"].view(torch.int16)))
print("decoder bit-exact on every tensor:", ok, flush=True)
# ---- tiers
MEM = {"A": lambda t: t["s"], "B": lambda t: t["e"] + t["r"], "D": lambda t: t["r"], "C": lambda t: 0, "P": lambda t: 0}
UPB = {"A": lambda t: 0, "B": lambda t: 0, "D": lambda t: t["e"], "C": lambda t: t["e"] + t["r"], "P": lambda t: t["s"]}
def place(plan):                                    # tensor index -> tier; builds the card-resident parts
    for j, t in enumerate(T):
        t["tier"] = plan[j]; t["g"] = {}
        if plan[j] == "A": t["g"]["w"] = t["plain"].to(dev)
        elif plan[j] == "B": t["g"] = {"bits": t["bits"].to(dev), "off": t["off"].to(dev), "raw": t["raw"].to(dev)}
        elif plan[j] == "D": t["g"] = {"raw": t["raw"].to(dev)}
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    return sum(MEM[plan[j]](t) for j, t in enumerate(T))
def upload(t):                                      # on the current stream; returns the card-side tensors this tensor needs
    tier = t["tier"]
    if tier == "P": return {"w": t["plain"].to(dev, non_blocking=True)}
    if tier == "C": return {"bits": t["bits"].to(dev, non_blocking=True), "off": t["off"].to(dev, non_blocking=True), "raw": t["raw"].to(dev, non_blocking=True)}
    if tier == "D": return {"bits": t["bits"].to(dev, non_blocking=True), "off": t["off"].to(dev, non_blocking=True)}
    return {}
def weight(t, up):                                  # on the compute stream
    tier = t["tier"]
    if tier == "A": return t["g"]["w"]
    if tier == "P": return up["w"]
    p = dict(t["g"]); p.update(up)
    return decode(p["bits"], p["off"], p["raw"], t["M"], t["n"], t["shape"])
GROUPS = [[j for j, t in enumerate(T) if t["i"] == i] for i in range(NL + 1)]
copy_stream = torch.cuda.Stream()
def block(x, w):
    B, Tt, _ = x.shape
    h = F.layer_norm(x, (D,)); q, k, v = F.linear(h, w["qkv"]).view(B, Tt, 3, H, D // H).permute(2, 0, 3, 1, 4)
    x = x + F.linear(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, Tt, D), w["proj"])
    return x + F.linear(F.gelu(F.linear(F.layer_norm(x, (D,)), w["fc"])), w["out"])
@torch.no_grad()
def forward(ids, overlap):
    comp = torch.cuda.current_stream(); x = emb[ids]; staged = [None] * len(GROUPS); ev = [None] * len(GROUPS)
    def pre(gi):
        with torch.cuda.stream(copy_stream):
            staged[gi] = {j: upload(T[j]) for j in GROUPS[gi]}; ev[gi] = copy_stream.record_event()
    if overlap: pre(0)
    for gi, grp in enumerate(GROUPS):
        if overlap:
            comp.wait_event(ev[gi])
            for d in staged[gi].values():
                for a in d.values(): a.record_stream(comp)
            if gi + 1 < len(GROUPS): pre(gi + 1)
            up = staged[gi]
        else:
            up = {j: upload(T[j]) for j in grp}
        w = {T[j]["k"]: weight(T[j], up[j]) for j in grp}
        if gi < NL: x = block(x, w)
        else: y = F.linear(F.layer_norm(x[:, -1], (D,)), w["unembed"])
        staged[gi] = None; del w, up
    torch.cuda.synchronize(); return y
BATCHES = ((1, 1), (1, 512))
IDS = {b: torch.randint(0, V, b, device=dev, generator=torch.Generator(dev).manual_seed(b[0] * b[1])) for b in BATCHES}
def timeit(b, overlap, n=9, warm=25):
    for _ in range(warm): forward(IDS[b], overlap)
    ts = []
    for _ in range(n): t0 = time.perf_counter(); forward(IDS[b], overlap); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))
# ---- measured constants: pinned upload speed, decode speed, compute per block (all resident)
big = T[-1]["plain"]; g = torch.empty_like(big, device=dev)
for _ in range(10): g.copy_(big, non_blocking=True)
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(20): g.copy_(big, non_blocking=True)
torch.cuda.synchronize(); UP = 20 * big.numel() * 2 / (time.perf_counter() - t0) / 1e3          # bytes per ms
del g
place(["A"] * len(T)); REF = {b: forward(IDS[b], False).clone() for b in BATCHES}
BASE = {b: timeit(b, False) for b in BATCHES}
def per_block_ms(b):                                 # compute time of each group, all resident, by CUDA events
    st = torch.cuda.current_stream(); x = emb[IDS[b]]; out = []
    with torch.no_grad():
        for _ in range(3):
            x = emb[IDS[b]]; out = []
            for gi, grp in enumerate(GROUPS):
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
                w = {T[j]["k"]: T[j]["g"]["w"] for j in grp}
                if gi < NL: x = block(x, w)
                else: y = F.linear(F.layer_norm(x[:, -1], (D,)), w["unembed"])
                e1.record(); torch.cuda.synchronize(); out.append(e0.elapsed_time(e1))
    return out
COMPUTE = {b: per_block_ms(b) for b in BATCHES}
place(["B"] * len(T)); torch.cuda.synchronize()
for _ in range(20): [weight(t, {}) for t in T]
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(10): [weight(t, {}) for t in T]
torch.cuda.synchronize(); DEC = 10 * MODEL / (time.perf_counter() - t0) / 1e3                  # plain bytes per ms
print("measured: upload (pinned) %.1f GB/s; GPU decode %.1f GB/s; all-resident pass %s; compute per block %s" % (
    UP / 1e6, DEC / 1e6, ", ".join("%dx%d %.1f ms" % (b[0], b[1], 1e3 * BASE[b]) for b in BATCHES),
    "; ".join("%dx%d: %s" % (b[0], b[1], " ".join("%.1f" % x for x in COMPUTE[b])) for b in BATCHES)), flush=True)
# ---- planner: per tensor, the tier that minimises the predicted pass time under the memory budget
def predict(plan, b, overlap):
    ups = [sum(UPB[plan[j]](T[j]) for j in grp) / UP for grp in GROUPS]
    work = [COMPUTE[b][gi] + sum(T[j]["s"] / DEC for j in grp if plan[j] in "BCD") for gi, grp in enumerate(GROUPS)]
    if not overlap: return sum(u + w for u, w in zip(ups, work))
    t = ups[0]
    for gi in range(len(GROUPS)): t += max(work[gi], ups[gi + 1] if gi + 1 < len(GROUPS) else 0.0)
    return t
def planner(budget, b, overlap):
    plan = []
    for t in T:                                      # start from the cheapest zero-memory form
        plan.append(min("CP", key=lambda x: (UPB[x](t) / UP + (t["s"] / DEC if x == "C" else 0))))
    while True:
        cur = predict(plan, b, overlap); used = sum(MEM[plan[j]](T[j]) for j in range(len(T))); best = None
        for j, t in enumerate(T):
            for x in "ABD":
                dm = MEM[x](t) - MEM[plan[j]](t)
                if dm <= 0 or used + dm > budget: continue
                trial = plan[:j] + [x] + plan[j + 1:]; gain = (cur - predict(trial, b, overlap)) / dm
                if gain > 1e-12 and (best is None or gain > best[0]): best = (gain, j, x)
        if best is None: return plan
        plan[best[1]] = best[2]
def planner2(budget, b, overlap):                    # greedy plan OR a whole-model pattern, whichever the cost model says is faster
    cands = [planner(budget, b, overlap)] + [fill(budget, f, r) for f in "ABD" for r in "CP"] + [["C"] * len(T), ["P"] * len(T)]
    cands = [c for c in cands if sum(MEM[c[j]](T[j]) for j in range(len(T))) <= budget]
    return min(cands, key=lambda c: predict(c, b, overlap))
def fill(budget, first, rest):                       # strategy "first where it fits, rest elsewhere", in order of use
    plan = [rest] * len(T); used = 0
    for j, t in sorted(enumerate(T), key=lambda jt: -jt[1]["s"]):
        if used + MEM[first](t) <= budget: plan[j] = first; used += MEM[first](t)
    return plan
def table_mix(budget):                               # the placement table's best mix (A, B, D, C) applied by size order
    best = None
    for fa, fb, fd in itertools.product(np.linspace(0, 1, 21), repeat=3):
        if fa + fb + fd > 1 + 1e-9: continue
        mem = fa * 1.0 + fb * 0.68 + fd * 0.5
        if mem > budget / MODEL + 1e-9: continue
        tt = fb * 11.5 + fd * (1000 * 0.18 / 7 + 11.5) + (1 - fa - fb - fd) * (1000 * 0.68 / 7 + 11.5)
        if best is None or tt < best[0]: best = (tt, fa, fb, fd)
    _, fa, fb, fd = best; plan = ["C"] * len(T); used = 0; tot = 0
    want = {"A": fa * MODEL, "B": fb * MODEL, "D": fd * MODEL}
    for x in "ABD":
        got = 0
        for j, t in sorted(enumerate(T), key=lambda jt: -jt[1]["s"]):
            if plan[j] == "C" and got + t["s"] <= want[x] + 1 and used + MEM[x](t) <= budget: plan[j] = x; got += t["s"]; used += MEM[x](t)
    return plan
OUT = {"model_gb": MODEL / 1e9, "up_gbs": UP / 1e6, "dec_gbs": DEC / 1e6, "base": {"%dx%d" % b: BASE[b] for b in BATCHES}, "rows": []}
print("\nextra ms per GB of model per pass (median of 9, warm GPU), measured / predicted by the planner's cost model; and the tiers used", flush=True)
for frac in (0.25, 0.40, 0.50, 0.60):
    budget = frac * MODEL
    for b in BATCHES:
        strat = {"ordinary A+P": fill(budget, "A", "P"), "B+P": fill(budget, "B", "P"), "D+C": fill(budget, "D", "C"),
                 "planner (overlap)": planner(budget, b, True), "planner v2 (overlap)": planner2(budget, b, True)}
        for name, plan in strat.items():
            for overlap in ((True,) if "planner" in name else (False, True)):
                used = place(plan); y = forward(IDS[b], overlap); exact = bool(torch.equal(y, REF[b]))
                t = timeit(b, overlap); extra = 1e3 * (t - BASE[b]) / (MODEL / 1e9); pred = (predict(plan, b, overlap) - sum(COMPUTE[b])) / (MODEL / 1e9)
                mix = " ".join("%s%d" % (x, plan.count(x)) for x in "ABDCP" if plan.count(x))
                print("   card %2d%%  %dx%-3d  %-22s %-9s  %7.1f ms/GB (model %6.1f)  card weights %.2f GB  [%s]  exact %s" % (
                    100 * frac, b[0], b[1], name, "overlap" if overlap else "sync", extra, pred, used / 1e9, mix, exact), flush=True)
                OUT["rows"].append({"card": frac, "batch": "%dx%d" % b, "strategy": name, "overlap": overlap, "extra_ms_per_gb": extra, "model_ms_per_gb": pred, "card_gb": used / 1e9, "mix": mix, "exact": exact})
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "place_result_v2.json"), "w"), indent=1)
print("DONE")
