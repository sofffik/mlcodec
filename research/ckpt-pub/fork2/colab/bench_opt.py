"""Memory and speed of the compact optimizer on one card. Model: Pythia-410m (pretrained), 8 x 256 tokens per step.
Variants
  adamw32   float32 weights, torch AdamW (fused=True), float32 compute
  amp       float32 master weights + fused AdamW, bfloat16 autocast compute (the usual mixed precision)
  bwd16     bfloat16 weights, gradients freed in backward, NO update (to separate the optimizer's own time)
  cpt_py    bfloat16 weights, update inside backward in PyTorch: bf16 first moments, row x column second moments
  cpt_k2    the same with the fused Triton kernel
  cpt_k1    kernel with int8 first moments (one scale per 256 values)
  cpt_k0    kernel without first moments
--mode mem VARIANT: one variant per process: peak card memory over 5 steps after 3 warm-up steps, persistent bytes
                    (weights + optimizer state) per parameter.
--mode time:        all variants in one process, steps interleaved (A B C ... A B C ...) so any other load on the
                    card hits all of them alike; median whole-step time and median optimizer time (for AdamW the
                    step() call; for in-backward variants backward minus the bwd16 backward).
Each result line goes to OUT/bench.jsonl at once."""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, "/content")
from fused_opt import CompactAdam
from transformers import AutoModelForCausalLM
OUT = sys.argv[1]; MODE = sys.argv[2]; os.makedirs(OUT, exist_ok=True); NAME = os.environ.get("MODEL", "EleutherAI/pythia-410m"); NB, L = 8, 256
dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = True
z = np.load("/content/out/wt103_pythia_ids.npz"); TRAIN = torch.from_numpy(z["train"][:5_000_000].astype(np.int64))
def batch(g):
    off = torch.randint(0, len(TRAIN) - L - 1, (NB,), generator=g); return torch.stack([TRAIN[o:o + L] for o in off]).to(dev)
def save(rec):
    with open(os.path.join(OUT, "bench.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
class Free:                                            # frees each gradient in backward without updating
    def __init__(self, model):
        for p in model.parameters(): p.register_post_accumulate_grad_hook(self._h)
    def _h(self, p): p.grad = None
    def state_bytes(self): return 0
def build(v):
    if v in ("adamw32", "amp"):
        m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).to(dev); m.train()
        try: opt = torch.optim.AdamW(m.parameters(), lr=1e-5, fused=True)
        except Exception: opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
        return m, opt
    m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16).to(dev); m.train()
    if v == "bwd16": return m, Free(m)
    mode = {"cpt_py": 2, "cpt_k2": 2, "cpt_k1": 1, "cpt_k0": 0}[v]
    return m, CompactAdam(m, lr=1e-5, b1=0.9, b2=0.999, m_mode=mode, sr=True, use_kernel=(v != "cpt_py"))
def step(v, m, opt, x):
    """returns (whole step seconds, optimizer-only seconds or None, backward seconds)"""
    torch.cuda.synchronize(); t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(v == "amp")):
        loss = m(x, labels=x).loss
    torch.cuda.synchronize(); t1 = time.time(); loss.backward(); torch.cuda.synchronize(); t2 = time.time()
    if isinstance(opt, torch.optim.Optimizer):
        opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); t3 = time.time(); return t3 - t0, t3 - t2, t2 - t1
    return t2 - t0, None, t2 - t1
def persistent(m, opt):
    w = sum(p.numel() * p.element_size() for p in m.parameters())
    s = sum(sum(t.numel() * t.element_size() for t in st.values() if torch.is_tensor(t)) for st in opt.state.values()) if isinstance(opt, torch.optim.Optimizer) else opt.state_bytes()
    return w, s, sum(p.numel() for p in m.parameters())
if MODE == "mem":
    v = sys.argv[3]; g = torch.Generator().manual_seed(1); m, opt = build(v)
    for _ in range(3): step(v, m, opt, batch(g))
    torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    for _ in range(5): step(v, m, opt, batch(g))
    w, s, n = persistent(m, opt)
    save(dict(mode="mem", variant=v, model=NAME, gpu=torch.cuda.get_device_name(0), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
              resident_gb=round(base / 2 ** 30, 3), weight_bytes_per_param=round(w / n, 3), state_bytes_per_param=round(s / n, 3)))
else:
    vs = os.environ.get("VARIANTS", "adamw32,amp,bwd16,cpt_py,cpt_k2,cpt_k1,cpt_k0").split(","); built = {v: build(v) for v in vs}; g = torch.Generator().manual_seed(1)
    T = {v: [] for v in vs}; O = {v: [] for v in vs}; B = {v: [] for v in vs}
    for r in range(8):
        for v in vs:
            m, opt = built[v]; t, o, b = step(v, m, opt, batch(g))
            if r >= 2: T[v].append(t); B[v].append(b); O[v].append(o)
    bwd0 = float(np.median(B["bwd16"])) if "bwd16" in B else None
    for v in vs:
        opt_t = float(np.median(O[v])) if O[v][0] is not None else (float(np.median(B[v])) - bwd0 if bwd0 is not None and v != "bwd16" else None)
        save(dict(mode="time", variant=v, model=NAME, gpu=torch.cuda.get_device_name(0), step_s=round(float(np.median(T[v])), 4), optimizer_s=None if opt_t is None else round(opt_t, 4),
                  backward_s=round(float(np.median(B[v])), 4), tokens_per_s=round(NB * L / float(np.median(T[v])), 1), note="other jobs may share the card; steps interleaved"))
