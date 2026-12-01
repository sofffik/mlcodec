"""Sofi: "there are better optimizers than Adam" -> does the optimizer decide how compressible the motion between checkpoints is?
OWN TOY RUN (clearly not a production model): a small character-level transformer trained on Python standard-library source text,
same seed and data order, four optimizers. Checkpoints at steps 1900, 2000, 2001, 2010, 2100, 3100.
For each optimizer and spacing: real coded size (ckc ULPack-style and own mode 11, bit-exact), ZipNN single-file size,
share of the change in the top-8 shared directions, correlation of consecutive changes, exact-repeat share, and a grid test."""
import sys, os, glob, json, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import bench
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)
# ---- data: bytes of the Python standard library sources (offline) ----
buf = bytearray()
for p in sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py"))):
    buf += open(p, "rb").read()
    if len(buf) > 6_000_000: break
data = torch.tensor(np.frombuffer(bytes(buf), np.uint8).astype(np.int64))
CTX, BS, D, L, H = 128, 48, 128, 4, 4
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.n1 = nn.LayerNorm(D); s.qkv = nn.Linear(D, 3 * D, bias=False); s.proj = nn.Linear(D, D, bias=False)
        s.n2 = nn.LayerNorm(D); s.fc = nn.Linear(D, 4 * D, bias=False); s.out = nn.Linear(4 * D, D, bias=False)
    def forward(s, x):
        B, T, _ = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        x = x + s.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + s.out(F.gelu(s.fc(s.n2(x))))
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(256, D); s.pos = nn.Embedding(CTX, D); s.blocks = nn.ModuleList(Block() for _ in range(L))
        s.nf = nn.LayerNorm(D); s.head = nn.Linear(D, 256, bias=False)
    def forward(s, i):
        x = s.emb(i) + s.pos(torch.arange(i.shape[1], device=i.device))
        for b in s.blocks: x = b(x)
        return s.head(s.nf(x))
def ns_orth(G, steps=5):                       # Newton-Schulz orthogonalisation (Muon); my simple implementation
    a, b, c = 3.4445, -4.7750, 2.0315; X = G / (G.norm() + 1e-7); tr = X.shape[0] > X.shape[1]
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T; B = b * A + c * A @ A; X = a * X + B @ X
    return X.T if tr else X
