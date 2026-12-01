p = "C:/tmp/ckpt-pub/fork2/colab/big_scratch.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep('''  T12m8rc    the same, second moments''', '''  T12q8      12-bit weights + first moments in REAL 8 bits: int8 with one scale per 256 values of a row, random
             rounding (the kernel's int8 mode) + second moments from row x column values  (about 20 bits in all)
  T12m8rc    the same as T12m8, second moments''')
rep('''def cut_bits(t, k, gen):''', '''def quant8_(m, gen, B=256):                         # int8 per 256 values of a row, scale = max |m| / 127, random rounding
    x = m.reshape(-1, m.shape[-1]) if m.dim() >= 2 else m.reshape(1, -1); R, C = x.shape; pad = (-C) % B
    xp = torch.nn.functional.pad(x, (0, pad)).view(R, -1, B); sc = xp.abs().amax(dim=2, keepdim=True) / 127. + 1e-30
    q = torch.floor(xp / sc + torch.rand(xp.shape, generator=gen, device=m.device)).clamp_(-127, 127)
    x.copy_((q * sc).view(R, -1)[:, :C])
def cut_bits(t, k, gen):''')
rep('''                cut_bits(st["exp_avg"], 8, gr)''', '''                (quant8_(st["exp_avg"], gr) if ARM == "T12q8" else cut_bits(st["exp_avg"], 8, gr))''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
open("C:/tmp/ckpt-pub/fork2/colab/jobs_big.txt", "w", encoding="utf-8", newline="\n").write(
"# Pythia-1b architecture from scratch, 4000 steps x 8 x 512 tokens. bits per weight (weights + state): exact 96, T12m8 ~28, T12m8rc ~31, T12q8 ~20\n" +
"".join("big_%s_%d|ARM=%s SEED=%d STEPS=4000 python /content/big_scratch.py /content/big_out\n" % (a, s_, a, s_) for a, s_ in
        (("exact", 11), ("T12m8", 11), ("exact", 12), ("T12m8", 12), ("T12m8rc", 11), ("T12q8", 11), ("T12m8rc", 12), ("T12q8", 12))))
print("patched; jobs_big.txt has 8 jobs")
