"""Compact optimizer with one fused GPU kernel per weight matrix (Triton).
Weights are bfloat16 and are the only copy (no float32 master); every update is written back with random rounding.
Second moments: one value per row and one per column (Adafactor's form), float32.
First moments, M_MODE: 0 none | 2 bfloat16 with random rounding (16 bits; matches the simulated 'm8' variants, which kept
sign + exponent + 8 mantissa bits) | 1 int8 with one scale per 256 values of a row (8 bits; NOT yet verified in training).
The update runs inside the backward pass as soon as a weight's gradient is ready, then the gradient is freed, so
gradients for the whole model never exist at once. Vectors (biases, norms) use a plain PyTorch update with full v.
No global gradient clipping is possible with an in-backward update; per-tensor update clipping (Adafactor's, RMS <= 1)
is optional (CLIP)."""
import torch, triton, triton.language as tl

BLOCK = 256

@triton.jit
def _upd(W, G, MQ, MS, R, Cc, RM, n_cols, nblk, lr, wd, b1, inv_bc1, inv_bc2, eps, clip_scale, seed,
         BLOCK: tl.constexpr, M_MODE: tl.constexpr, SR: tl.constexpr):
    row = tl.program_id(0); blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK); mask = cols < n_cols; off = row * n_cols + cols
    w = tl.load(W + off, mask=mask, other=0.).to(tl.float32)
    g = tl.load(G + off, mask=mask, other=0.).to(tl.float32)
    vh = tl.load(R + row) * tl.load(Cc + cols, mask=mask, other=1.) / tl.load(RM) * inv_bc2
    if M_MODE == 1:
        s = tl.load(MS + row * nblk + blk)
        m = tl.load(MQ + off, mask=mask, other=0).to(tl.float32) * s
        m = b1 * m + (1. - b1) * g
        amax = tl.max(tl.where(mask, tl.abs(m), 0.), axis=0)
        s_new = amax / 127. + 1e-30
        q = m / s_new
        if SR: q = tl.floor(q + tl.rand(seed + 7, off))
        else: q = tl.floor(q + 0.5)
        q = tl.minimum(tl.maximum(q, -127.), 127.)
        tl.store(MQ + off, q.to(tl.int8), mask=mask); tl.store(MS + row * nblk + blk, s_new)
        upd = m * inv_bc1
    elif M_MODE == 2:
        m = tl.load(MQ + off, mask=mask, other=0.).to(tl.float32)
        m = b1 * m + (1. - b1) * g
        if SR:
            mb = m.to(tl.int32, bitcast=True) + (tl.randint(seed + 7, off) & 0xFFFF).to(tl.int32)
            m = (mb & -65536).to(tl.float32, bitcast=True)
        tl.store(MQ + off, m.to(tl.bfloat16), mask=mask)
        upd = m * inv_bc1
    else:
        upd = g
    wn = w * (1. - lr * wd) - lr * clip_scale * upd / (tl.sqrt(vh) + eps)
    if SR:
        wb = wn.to(tl.int32, bitcast=True) + (tl.randint(seed, off) & 0xFFFF).to(tl.int32)
        wn = (wb & -65536).to(tl.float32, bitcast=True)
    tl.store(W + off, wn.to(tl.bfloat16), mask=mask)

def _sr_bf16(x, gen):
    b = x.view(torch.int32); b.add_(torch.randint(0, 1 << 16, b.shape, device=x.device, dtype=torch.int32, generator=gen)); b.bitwise_and_(-65536)
    return x.to(torch.bfloat16)

class CompactAdam:
    """Call .attach(model) once; steps run inside loss.backward(). set_lr() changes the learning rate (e.g. warm-up)."""
    def __init__(self, model, lr, b1=0.9, b2=0.95, eps=1e-8, wd=0.0, m_mode=2, sr=True, clip=False, seed=0, use_kernel=True):
        self.lr, self.b1, self.b2, self.eps, self.wd, self.m_mode, self.sr, self.clip, self.kernel = lr, b1, b2, eps, wd, m_mode, sr, clip, use_kernel
        self.st = {}; self.seed = seed; self.calls = 0; self.gen = None
        for p in model.parameters():
            if p.requires_grad: p.register_post_accumulate_grad_hook(self._hook)
    def set_lr(self, lr): self.lr = lr
    def state_bytes(self):
        return sum(sum(t.numel() * t.element_size() for t in s.values() if torch.is_tensor(t)) for s in self.st.values())
    def _state(self, p):
        s = self.st.get(id(p))
        if s is None:
            s = {"t": 0}
            if p.dim() == 2:
                s["r"] = torch.zeros(p.shape[0], device=p.device); s["c"] = torch.zeros(p.shape[1], device=p.device)
                if self.m_mode == 2: s["m"] = torch.zeros_like(p, dtype=torch.bfloat16)
                elif self.m_mode == 1:
                    nb = triton.cdiv(p.shape[1], BLOCK); s["m"] = torch.zeros(p.shape, dtype=torch.int8, device=p.device); s["ms"] = torch.zeros(p.shape[0], nb, device=p.device)
            else:
                s["v"] = torch.zeros(p.shape, device=p.device); s["m"] = torch.zeros(p.shape, device=p.device)
            self.st[id(p)] = s
        return s
    @torch.no_grad()
    def _hook(self, p):
        g = p.grad; s = self._state(p); s["t"] += 1; t = s["t"]; self.calls += 1
        b1 = self.b1 if self.m_mode else 0.0; bc1 = 1 - b1 ** t if b1 else 1.0; bc2 = 1 - self.b2 ** t
        if self.gen is None: self.gen = torch.Generator(device=p.device).manual_seed(self.seed)
        if p.dim() == 2:
            R, C = p.shape; step = max(1, (1 << 24) // C); colsum = torch.zeros(C, device=p.device)
            for i in range(0, R, step):
                g2 = g[i:i + step].float().pow_(2); s["r"][i:i + step].mul_(self.b2).add_(g2.mean(dim=1), alpha=1 - self.b2); colsum += g2.sum(dim=0); del g2
            s["c"].mul_(self.b2).add_(colsum / R, alpha=1 - self.b2); rmean_t = s["r"].mean().clamp_min(1e-30).reshape(1)   # stays on the card: no wait for the host
            clip_scale = 1.0
            if self.clip:                                   # RMS of the update, from the same quantities (one extra read of g)
                ms = 0.0
                for i in range(0, R, step):
                    gg = g[i:i + step].float() if not self.m_mode else (self.b1 * self._m_float(s, i, i + step) + (1 - self.b1) * g[i:i + step].float()) / bc1
                    ms += float((gg.pow(2) / (s["r"][i:i + step, None] * s["c"][None, :] / rmean_t / bc2)).sum())
                clip_scale = 1.0 / max(1.0, (ms / p.numel()) ** 0.5)
            seed = (self.seed * 1000003 + self.calls * 7919) % (2 ** 30)        # chosen on the host: no wait for the card
            if self.kernel:
                nb = triton.cdiv(C, BLOCK); mq = s.get("m", p); ms_ = s.get("ms", s["r"])
                _upd[(R, nb)](p, g, mq, ms_, s["r"], s["c"], rmean_t, C, nb, self.lr, self.wd, b1, 1.0 / bc1, 1.0 / bc2, self.eps, clip_scale, seed,
                              BLOCK=BLOCK, M_MODE=self.m_mode, SR=self.sr)
            else:
                self._ref(p, g, s, b1, bc1, bc2, rmean_t, clip_scale)
        else:
            gf = g.float(); s["v"].mul_(self.b2).add_(gf * gf, alpha=1 - self.b2); s["m"].mul_(b1).add_(gf, alpha=1 - b1)
            wn = p.float() * (1 - self.lr * self.wd) - self.lr * (s["m"] / bc1) / ((s["v"] / bc2).sqrt() + self.eps)
            p.copy_(_sr_bf16(wn, self.gen) if (self.sr and p.dtype == torch.bfloat16) else wn.to(p.dtype))
        p.grad = None
    def _m_float(self, s, i, j):
        if self.m_mode == 2: return s["m"][i:j].float()
        nb = s["ms"].shape[1]; m = s["m"][i:j].float(); sc = s["ms"][i:j].repeat_interleave(BLOCK, dim=1)[:, :m.shape[1]]; return m * sc
    def _ref(self, p, g, s, b1, bc1, bc2, rmean, clip_scale):        # the same step in PyTorch, for checking the kernel
        gf = g.float(); vh = s["r"][:, None] * s["c"][None, :] / rmean / bc2
        if self.m_mode:
            m = b1 * self._m_float(s, 0, p.shape[0]) + (1 - b1) * gf
            if self.m_mode == 2: s["m"].copy_(_sr_bf16(m.clone(), self.gen) if self.sr else m.to(torch.bfloat16)); m = s["m"].float() if self.sr else m
            else:                                       # int8 with one scale per BLOCK values of a row, as the kernel stores it
                R_, C_ = m.shape; nb = s["ms"].shape[1]; pad = nb * BLOCK - C_
                mp = torch.nn.functional.pad(m, (0, pad)).view(R_, nb, BLOCK); sc = mp.abs().amax(dim=2) / 127. + 1e-30
                q = (mp / sc[:, :, None]); q = torch.floor(q + (torch.rand(q.shape, device=q.device, generator=self.gen) if self.sr else 0.5)).clamp_(-127, 127)
                s["m"].copy_(q.view(R_, nb * BLOCK)[:, :C_].to(torch.int8)); s["ms"].copy_(sc)
            upd = m / bc1
        else: upd = gf
        wn = p.float() * (1 - self.lr * self.wd) - self.lr * clip_scale * upd / (vh.sqrt() + self.eps)
        p.copy_(_sr_bf16(wn, self.gen) if self.sr else wn.to(torch.bfloat16))
