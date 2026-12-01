"""Sofi's CPU+GPU placement planner on a REAL model bigger than the card: Qwen2.5-7B (bf16 weights, 15.2 GB) on a Tesla T4
(15 GB). Our own forward of the Qwen2 architecture (checked against transformers on the CPU); matmuls in float16 (T4 has
no bf16 tensor cores), residual stream and norms in float32. Every big matrix (7 per layer + lm_head) lives in one tier:
  A  plain fp16 on the card                      P  plain fp16 in pinned RAM, uploaded every pass (ordinary offload)
  B  coded bf16 on the card, decoded there        C  coded in pinned RAM, uploaded coded, decoded on the card
  D  raw byte (sign + 7 mantissa bits) on the card; only the coded exponent (+ start offsets) uploaded
Decoding writes fp16 directly (same rounding as torch's bf16 -> fp16). Norms, biases stay on the card; the embedding stays
in RAM (rows gathered on the CPU). The CARD BUDGET includes staging buffers: the allocator is capped at budget + 0.25 GB
(activations) with set_per_process_memory_fraction, and the peak is measured. All bit-exact against ordinary offload.
usage: place_t4.py <out dir>     (SMOKE=1: Qwen2.5-0.5B)"""
import ctypes, glob, heapq, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
W = sys.argv[1]; os.makedirs(W, exist_ok=True); SMOKE = os.environ.get("SMOKE") == "1"; dev = "cuda"
OUT = os.path.join(W, "place_results.txt")
def say(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
from huggingface_hub import snapshot_download
REPO = "Qwen/Qwen2.5-0.5B" if SMOKE else "Qwen/Qwen2.5-7B"
mdir = snapshot_download(REPO, allow_patterns=["*.safetensors", "*.json", "merges.txt", "vocab.json"], cache_dir="/content/hf")
cfg = json.load(open(os.path.join(mdir, "config.json")))
D, NL, NH, NKV, FF, V = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["intermediate_size"], cfg["vocab_size"]
HD = D // NH; EPS = cfg["rms_norm_eps"]; THETA = cfg.get("rope_theta", 1e6); TIED = cfg.get("tie_word_embeddings", False)
from safetensors import safe_open
FILES = {}
for f in glob.glob(os.path.join(mdir, "*.safetensors")):
    with safe_open(f, "pt") as h:
        for k in h.keys(): FILES[k] = f
def get(name):
    with safe_open(FILES[name], "pt") as h: return h.get_tensor(name)
say("=== %s, torch %s, %s, %.1f GB card; %s: %d layers, width %d, %d/%d heads, ffn %d, vocab %d, tied %s" % (time.strftime("%Y-%m-%d %H:%M"),
    torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9, REPO, NL, D, NH, NKV, FF, V, TIED))
# ---- reference logits from transformers on the CPU (bf16), to show the forward below is the real model
PROMPT = "The capital of France is Paris. The capital of Germany is"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(mdir); pids = tok(PROMPT, return_tensors="pt")["input_ids"]
try:
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.bfloat16); hf.eval()
    with torch.no_grad(): HFL = hf(pids).logits[0, -1].float()
    del hf
except Exception as e:
    HFL = None; say("transformers reference failed: %r" % (e,))
# ---- prefix code of the exponent byte, one table for the model (as the laptop prototype)
S, MAXL = 256, 11; ST = 32 * S
BIG = []
for i in range(NL):
    for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        BIG.append((i, k, "model.layers.%d.%s.weight" % (i, k)))
BIG.append((NL, "lm_head", "model.embed_tokens.weight" if TIED else "lm_head.weight"))
freq = np.zeros(256, np.int64)
for _, _, n in BIG: freq += np.bincount(((get(n).view(torch.int16).numpy().view(np.uint16).reshape(-1)[::97] >> 7) & 0xFF).astype(np.uint8), minlength=256)
freq = np.maximum(freq, 1)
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
def encode(u):
    n = u.size; M = (n + ST - 1) // ST * ST
    if M != n: u = np.concatenate([u, np.zeros(M - n, np.uint16)])
    sym = ((u >> 7) & 0xFF).astype(np.uint8); raw = ((u & 0x7F) | ((u >> 8) & 0x80)).astype(np.uint8)
    step = ST * max(1, 2_000_000 // ST); chunks = list(range(0, M, step))
    def one(i): seq = sym[i:i + step].reshape(-1, S, 32).transpose(0, 2, 1).reshape(-1); return pack(seq), seq.size
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(one, chunks))
    words, offs, base = [], [], 0
    for (w, st), sz in res: offs.append(base + st[:sz:S]); words.append(w); base += 32 * w.size
    words.append(np.zeros(4, np.uint32)); wd = np.concatenate(words); of = np.concatenate(offs).astype(np.uint32)
    return torch.from_numpy(wd.view(np.int32)), torch.from_numpy(of.view(np.int32)), torch.from_numpy(raw), M, n
SRC = r'''
extern "C" __global__ void decode_h(const unsigned int* bits, const unsigned int* off, const unsigned short* lut, const unsigned char* raw,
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
            unsigned int b = (((t & 255) << 7) | (r & 0x7F) | ((r & 0x80) << 8)) << 16; float f; unsigned short h;
            asm("mov.b32 %0, %1;" : "=f"(f) : "r"(b)); asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
            out[i] = h; w >>= l; bp += l;
        }
    }
}
'''
def find(pat):
    for d in [os.path.dirname(torch.__file__)] + sys.path:
        if not d or not os.path.isdir(d): continue
        hits = sorted(glob.glob(os.path.join(d, "**", pat), recursive=True))
        if hits: return hits[-1]
    return pat
nvrtc = ctypes.CDLL(find("libnvrtc.so*")); cu = ctypes.CDLL("libcuda.so.1")
def ck(r, what):
    if r != 0: raise RuntimeError("%s failed with code %d" % (what, r))
cap = torch.cuda.get_device_capability(0); arch = ("--gpu-architecture=compute_%d%d" % cap).encode()
prog = ctypes.c_void_p(); ck(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"dec.cu", 0, None, None), "create")
r = nvrtc.nvrtcCompileProgram(prog, 1, (ctypes.c_char_p * 1)(arch))
if r != 0:
    lsz = ctypes.c_size_t(); nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz)); lg = ctypes.create_string_buffer(lsz.value); nvrtc.nvrtcGetProgramLog(prog, lg); raise RuntimeError(lg.value.decode())
sz = ctypes.c_size_t(); ck(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)), "ptx size"); ptx = ctypes.create_string_buffer(sz.value); ck(nvrtc.nvrtcGetPTX(prog, ptx), "ptx")
torch.zeros(1, device=dev); mod = ctypes.c_void_p(); ck(cu.cuModuleLoadData(ctypes.byref(mod), ptx), "module")
KF = ctypes.c_void_p(); ck(cu.cuModuleGetFunction(ctypes.byref(KF), mod, b"decode_h"), "function")
cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
g_lut = torch.from_numpy(lut.view(np.int16)).to(dev)
def decode(bits, off, raw, M, n, shape):
    out = torch.empty(M, dtype=torch.int16, device=dev)
    args = [ctypes.c_void_p(bits.data_ptr()), ctypes.c_void_p(off.data_ptr()), ctypes.c_void_p(g_lut.data_ptr()), ctypes.c_void_p(raw.data_ptr()),
            ctypes.c_void_p(out.data_ptr()), ctypes.c_uint(S), ctypes.c_ulonglong(M)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
    ck(cu.cuLaunchKernel(KF, (M // S + 255) // 256, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), arr, None), "launch")
    return out[:n].view(torch.float16).view(shape)
# ---- every big matrix: plain fp16 + coded parts, pinned; small tensors resident on the card
t0 = time.time(); T = []
for i, k, name in BIG:
    a = get(name); u = a.view(torch.int16).numpy().view(np.uint16).reshape(-1); bits, off, raw, M, n = encode(u)
    T.append({"i": i, "k": k, "shape": tuple(a.shape), "plain": a.half().pin_memory(), "bits": bits.pin_memory(), "off": off.pin_memory(), "raw": raw.pin_memory(), "M": M, "n": n})
    del a, u
for t in T: t["s"] = t["plain"].numel() * 2; t["e"] = t["bits"].numel() * 4 + t["off"].numel() * 4; t["r"] = t["raw"].numel()
SMALL = {}
for i in range(NL):
    for k in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"):
        a = get("model.layers.%d.%s" % (i, k)); SMALL[(i, k)] = (a.float() if "norm" in k else a.half()).to(dev)
SMALL["norm"] = get("model.norm.weight").float().to(dev); EMB = get("model.embed_tokens.weight")      # stays in RAM, bf16
SMALLB = sum(x.numel() * x.element_size() for x in SMALL.values())
MODEL = sum(t["s"] for t in T); COMP = sum(t["e"] + t["r"] for t in T)
say("model: %d big matrices, %.2f GB fp16 offloadable + embedding %.2f GB in RAM + %.0f MB norms/biases on the card; coded %.1f%% (exponent code + offsets %.1f%%, raw byte %.1f%%); prepared in %.0f s" % (
    len(T), MODEL / 1e9, EMB.numel() * 2 / 1e9, SMALLB / 1e6, 100 * COMP / MODEL, 100 * sum(t["e"] for t in T) / MODEL, 100 * sum(t["r"] for t in T) / MODEL, time.time() - t0))
ok = True
for t in T:
    g = decode(t["bits"].to(dev), t["off"].to(dev), t["raw"].to(dev), t["M"], t["n"], t["shape"])
    ok &= bool(torch.equal(g.view(torch.int16).cpu(), t["plain"].view(torch.int16))); del g
say("decoder bit-exact on every matrix (against torch's bf16 -> fp16): %s" % ok)
# ---- tiers and the forward
MEM = {"A": lambda t: t["s"], "B": lambda t: t["e"] + t["r"], "D": lambda t: t["r"], "C": lambda t: 0, "P": lambda t: 0}
UPB = {"A": lambda t: 0, "B": lambda t: 0, "D": lambda t: t["e"], "C": lambda t: t["e"] + t["r"], "P": lambda t: t["s"]}
def place(plan):
    for t in T: t["g"] = {}
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    for j, t in enumerate(T):
        t["tier"] = plan[j]
        if plan[j] == "A": t["g"]["w"] = t["plain"].to(dev)
        elif plan[j] == "B": t["g"] = {"bits": t["bits"].to(dev), "off": t["off"].to(dev), "raw": t["raw"].to(dev)}
        elif plan[j] == "D": t["g"] = {"raw": t["raw"].to(dev)}
    torch.cuda.synchronize()
def upload(t):
    tier = t["tier"]
    if tier == "P": return {"w": t["plain"].to(dev, non_blocking=True)}
    if tier == "C": return {"bits": t["bits"].to(dev, non_blocking=True), "off": t["off"].to(dev, non_blocking=True), "raw": t["raw"].to(dev, non_blocking=True)}
    if tier == "D": return {"bits": t["bits"].to(dev, non_blocking=True), "off": t["off"].to(dev, non_blocking=True)}
    return {}
def weight(t, up):
    tier = t["tier"]
    if tier == "A": return t["g"]["w"]
    if tier == "P": return up["w"]
    p = dict(t["g"]); p.update(up); return decode(p["bits"], p["off"], p["raw"], t["M"], t["n"], t["shape"])
GROUPS = [[j for j, t in enumerate(T) if t["i"] == i] for i in range(NL + 1)]
copy_stream = torch.cuda.Stream()
inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
def rope(Tn):
    f = torch.outer(torch.arange(Tn, dtype=torch.float32), inv); e = torch.cat([f, f], -1); return e.cos().to(dev), e.sin().to(dev)
ROPE = {}
def rms(x, w): return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)) * w
def rot(x): a, b = x.chunk(2, -1); return torch.cat([-b, a], -1)
def layer(i, x, W):
    B, Tn, _ = x.shape; cos, sin = ROPE[Tn]
    h = rms(x, SMALL[(i, "input_layernorm.weight")]).half()
    q = F.linear(h, W("self_attn.q_proj"), SMALL[(i, "self_attn.q_proj.bias")]).view(B, Tn, NH, HD).transpose(1, 2).float()
    k = F.linear(h, W("self_attn.k_proj"), SMALL[(i, "self_attn.k_proj.bias")]).view(B, Tn, NKV, HD).transpose(1, 2).float()
    v = F.linear(h, W("self_attn.v_proj"), SMALL[(i, "self_attn.v_proj.bias")]).view(B, Tn, NKV, HD).transpose(1, 2)
    q = (q * cos + rot(q) * sin).half(); k = (k * cos + rot(k) * sin).half()
    k = k.repeat_interleave(NH // NKV, 1); v = v.repeat_interleave(NH // NKV, 1)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, Tn, D)
    x = x + F.linear(a, W("self_attn.o_proj")).float()
    h = rms(x, SMALL[(i, "post_attention_layernorm.weight")]).half()
    m = F.silu(F.linear(h, W("mlp.gate_proj"))) * F.linear(h, W("mlp.up_proj"))
    return x + F.linear(m, W("mlp.down_proj")).float()
@torch.no_grad()
def forward(ids, overlap):
    comp = torch.cuda.current_stream(); x = EMB[ids].float().to(dev); staged = [None] * len(GROUPS); ev = [None] * len(GROUPS)
    if x.shape[1] not in ROPE: ROPE[x.shape[1]] = rope(x.shape[1])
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
        else: up = {j: upload(T[j]) for j in grp}
        byk = {T[j]["k"]: j for j in grp}
        def Wf(k, up=up, byk=byk): j = byk[k]; return weight(T[j], up.pop(j))
        if gi < NL: x = layer(gi, x, Wf)
        else: y = F.linear(rms(x[:, -1], SMALL["norm"]).half(), Wf("lm_head")).float()
        staged[gi] = None; del up
    torch.cuda.synchronize(); return y
BATCHES = ((1, 1), (1, 512))
g_ = torch.Generator().manual_seed(5); IDS = {b: torch.randint(0, V, b, generator=g_) for b in BATCHES}
NRUN, WARM = (2, 1) if SMOKE else (5, 2)
def timeit(b, overlap, n=NRUN, warm=WARM):
    for _ in range(warm): forward(IDS[b], overlap)
    ts = []
    for _ in range(n): t0 = time.perf_counter(); forward(IDS[b], overlap); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))
# ---- check against transformers: the same model?
if HFL is not None:
    place(["A" if t["i"] < 2 else "P" for t in T]); ours = forward(pids, False)[0].cpu()
    top_h, top_o = HFL.topk(5).indices.tolist(), ours.topk(5).indices.tolist()
    say("forward vs transformers (CPU, bf16) on %r: top-1 %s / %s (%r), top-5 overlap %d/5, logits correlation %.5f, max |diff| %.3f" % (
        PROMPT, top_h[0], top_o[0], tok.decode([top_o[0]]), len(set(top_h) & set(top_o)), float(np.corrcoef(HFL.numpy(), ours.numpy())[0, 1]), float((HFL - ours).abs().max())))
# ---- measured constants: upload, decode, compute per group (weights resident; one layer and lm_head)
big = T[-1]["plain"]; g = torch.empty_like(big, device=dev)
for _ in range(3): g.copy_(big, non_blocking=True)
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(10): g.copy_(big, non_blocking=True)
torch.cuda.synchronize(); UP = 10 * big.numel() * 2 / (time.perf_counter() - t0) / 1e3; del g      # bytes per ms
plan0 = ["P"] * len(T)
for j in GROUPS[0] + GROUPS[NL]: plan0[j] = "B"
place(plan0); torch.cuda.synchronize()
for _ in range(3): [weight(T[j], {}) for j in GROUPS[0] + GROUPS[NL]]
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(10): [weight(T[j], {}) for j in GROUPS[0] + GROUPS[NL]]
torch.cuda.synchronize(); DEC = 10 * sum(T[j]["s"] for j in GROUPS[0] + GROUPS[NL]) / (time.perf_counter() - t0) / 1e3   # fp16 bytes per ms
for j in GROUPS[0] + GROUPS[NL]: plan0[j] = "A"
place(plan0)
def compute_ms(b):
    x = EMB[IDS[b]].float().to(dev)
    if x.shape[1] not in ROPE: ROPE[x.shape[1]] = rope(x.shape[1])
    by0 = {T[j]["k"]: j for j in GROUPS[0]}; W0 = lambda k: T[by0[k]]["g"]["w"]
    with torch.no_grad():
        for _ in range(3): layer(0, x, W0)
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
        for _ in range(5): layer(0, x, W0)
        e1.record(); torch.cuda.synchronize(); lay = e0.elapsed_time(e1) / 5
        hw = T[GROUPS[NL][0]]["g"]["w"]; e0.record()
        for _ in range(5): F.linear(rms(x[:, -1], SMALL["norm"]).half(), hw)
        e1.record(); torch.cuda.synchronize(); head = e0.elapsed_time(e1) / 5
    return [lay] * NL + [head]
COMPUTE = {b: compute_ms(b) for b in BATCHES}
say("measured: upload (pinned) %.1f GB/s; GPU decode %.1f GB/s of fp16 output; compute (all weights resident, estimated from layer 0 + head) %s" % (
    UP / 1e6, DEC / 1e6, "; ".join("%dx%d: layer %.2f ms, head %.2f ms, pass %.0f ms" % (b[0], b[1], COMPUTE[b][0], COMPUTE[b][-1], sum(COMPUTE[b])) for b in BATCHES)))
# ---- cost model, staging, planner
ACT = 0.25e9
def staging(plan, overlap):
    ups = [sum(UPB[plan[j]](T[j]) for j in grp) for grp in GROUPS]
    tr = [max([T[j]["s"] for j in grp if plan[j] in "BCD"] or [0]) for grp in GROUPS]
    return max(ups[g] + (ups[g + 1] if overlap and g + 1 < len(GROUPS) else 0) + tr[g] for g in range(len(GROUPS)))
def resident(plan): return sum(MEM[plan[j]](T[j]) for j in range(len(T)))
def card(plan, overlap): return resident(plan) + staging(plan, overlap)
def predict(plan, b, overlap):
    ups = [sum(UPB[plan[j]](T[j]) for j in grp) / UP for grp in GROUPS]
    work = [COMPUTE[b][gi] + sum(T[j]["s"] / DEC for j in grp if plan[j] in "BCD") for gi, grp in enumerate(GROUPS)]
    if not overlap: return sum(u + w for u, w in zip(ups, work))
    t = ups[0]
    for gi in range(len(GROUPS)): t += max(work[gi], ups[gi + 1] if gi + 1 < len(GROUPS) else 0.0)
    return t
def fill(budget, first, rest, overlap=True):
    for shrink in np.arange(0, 1.0001, 0.01):
        plan = [rest] * len(T); used = 0; lim = (1 - shrink) * budget
        for j, t in sorted(enumerate(T), key=lambda jt: -jt[1]["s"]):
            if used + MEM[first](t) <= lim: plan[j] = first; used += MEM[first](t)
        if card(plan, overlap) <= budget: return plan
    return None
def greedy(budget, b, overlap):
    plan = [min("CP", key=lambda x: (UPB[x](t) / UP + (t["s"] / DEC if x == "C" else 0))) for t in T]
    if card(plan, overlap) > budget:
        plan = ["C"] * len(T)
        if card(plan, overlap) > budget: return None
    while True:
        cur = predict(plan, b, overlap); cm = card(plan, overlap); best = None
        for j, t in enumerate(T):
            for x in "ABDCP":
                if x == plan[j]: continue
                trial = plan[:j] + [x] + plan[j + 1:]; ct = card(trial, overlap)
                if ct > budget: continue
                gain = cur - predict(trial, b, overlap)
                if gain <= 1e-9: continue
                dm = ct - cm; score = gain / dm if dm > 0 else float("inf")
                if best is None or score > best[0]: best = (score, j, x)
        if best is None: return plan
        plan[best[1]] = best[2]
def planner(budget, b, overlap=True):
    cands = [greedy(budget, b, overlap)] + [fill(budget, f, r, overlap) for f in "ABD" for r in "CP"] + [["C"] * len(T), ["P"] * len(T)]
    cands = [c for c in cands if c is not None and card(c, overlap) <= budget]
    return min(cands, key=lambda c: predict(c, b, overlap)) if cands else None
TOTAL = torch.cuda.get_device_properties(0).total_memory
REF = {}; OUTJ = {"model": REPO, "model_gb": MODEL / 1e9, "up_gbs": UP / 1e6, "dec_gbs": DEC / 1e6, "compute_ms": {"%dx%d" % b: sum(COMPUTE[b]) for b in BATCHES}, "rows": []}
say("\npass time in ms (median of %d after %d warm-up passes), predicted by the cost model; budget = card memory for weights INCLUDING staging; peak = measured by the allocator, capped at budget + %.0f MB norms + %.2f GB activations" % (NRUN, WARM, SMALLB / 1e6, ACT / 1e9))
FRACS = (0.25, 0.40, 0.60, 0.80)
for frac in FRACS:
    budget = frac * MODEL
    for b in BATCHES:
        allc = ["C"] * len(T)
        strat = [("ordinary A+P", fill(budget, "A", "P", False), False), ("ordinary A+P", fill(budget, "A", "P"), True), ("B+P", fill(budget, "B", "P"), True),
                 ("D+C", fill(budget, "D", "C"), True), ("all C", allc if card(allc, True) <= budget else None, True), ("planner", planner(budget, b), True)]
        for name, plan, overlap in strat:
            lab = "   card %2d%%  %dx%-3d  %-13s %-7s" % (100 * frac, b[0], b[1], name, "overlap" if overlap else "sync")
            if plan is None: say(lab + "  does not fit"); continue
            torch.cuda.set_per_process_memory_fraction(1.0); place(plan)
            torch.cuda.set_per_process_memory_fraction(min(1.0, (budget + SMALLB + ACT) / TOTAL)); torch.cuda.reset_peak_memory_stats()
            try:
                y = forward(IDS[b], overlap); t = timeit(b, overlap); peak = torch.cuda.max_memory_allocated()
            except torch.OutOfMemoryError:
                y = None
            torch.cuda.set_per_process_memory_fraction(1.0)
            if y is None: say(lab + "  OUT OF MEMORY under the cap"); continue
            yb = y.view(torch.int32).cpu()
            if b not in REF: REF[b] = yb
            exact = bool(torch.equal(yb, REF[b])); pred = predict(plan, b, overlap); mix = " ".join("%s%d" % (x, plan.count(x)) for x in "ABDCP" if plan.count(x))
            say(lab + "  %8.1f ms (model %7.1f)  peak %.2f GB / budget %.2f GB (+%.2f norms)  [%s]  exact %s" % (1e3 * t, pred, peak / 1e9, budget / 1e9, SMALLB / 1e9, mix, exact))
            OUTJ["rows"].append({"card": frac, "batch": "%dx%d" % b, "strategy": name, "overlap": overlap, "ms": 1e3 * t, "model_ms": pred, "peak_gb": peak / 1e9,
                                 "budget_gb": budget / 1e9, "mix": mix, "exact": exact})
            json.dump(OUTJ, open(os.path.join(W, "place_result.json"), "w"), indent=1)
say("PLACE DONE")
