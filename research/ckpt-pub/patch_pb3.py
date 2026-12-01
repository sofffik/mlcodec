p = "C:/tmp/ckpt-pub/payload/paper_bench.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b)
rep('''    print("      speed MB/s encode/decode: D compact %s, D fast %s, FM-Delta %s, ZipNN %s" % (sp("D1"), sp("D0"), sp("fmdelta"), sp("zipnn")))''',
    '''    print("      speed MB/s encode/decode, compact: A %s B %s C %s D %s | fast: A %s B %s C %s D %s | FM-Delta %s, ZipNN %s" % (
        sp("A1"), sp("B1"), sp("C1"), sp("D1"), sp("A0"), sp("B0"), sp("C0"), sp("D0"), sp("fmdelta"), sp("zipnn")))''')
# a training checkpoint with untouched embedding rows: weights alone after weight decay, and against the earlier checkpoint
rep('''alone("SmolLM2-360M-WikiSQL (float32 fine-tune)",''', '''def toy_training():
    if left() < 900: print("  time budget reached before the training case"); return
    torch.manual_seed(0)
    emb = torch.nn.Embedding(50000, 256); body = torch.nn.Sequential(torch.nn.Linear(256, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 256)); head = torch.nn.Linear(256, 2000)
    with torch.no_grad(): emb.weight.copy_(emb.weight.to(torch.bfloat16).float())      # starts as 16-bit numbers, as when a bf16 model is trained in fp32
    ps = list(emb.parameters()) + list(body.parameters()) + list(head.parameters()); opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.1)
    snaps = {}
    for step in range(1, 301):
        tok = torch.randint(0, 2000, (32, 16))                                           # only 2000 of the 50000 rows ever get a gradient
        loss = torch.nn.functional.cross_entropy(head(body(emb(tok))).reshape(-1, 2000), torch.randint(0, 2000, (32 * 16,)))
        loss.backward(); opt.step(); opt.zero_grad()
        if step in (200, 300):
            snaps[step] = {"w%d" % i: p.detach().clone() for i, p in enumerate(ps)}
            snaps[step].update({"m%d" % i: opt.state[p]["exp_avg"].clone() for i, p in enumerate(ps)}); snaps[step].update({"v%d" % i: opt.state[p]["exp_avg_sq"].clone() for i, p in enumerate(ps)})
    measure("toy AdamW training checkpoint, step 300 against step 200 (weights + m + v, float32; 96% of embedding rows untouched)", snaps[300], snaps[200], heavy=False)
    a = Acc()
    for k, v in snaps[300].items():
        if not k.startswith("w"): continue
        x = np.ascontiguousarray(v.numpy().reshape(-1)).view(np.uint32); a.raw += x.nbytes
        for tag, L in LIBS.items():
            for lv in (0, 1):
                b, te, td = ours(L, x, None, 32, lv); a.add("%s%d" % (tag, lv), b)
        if ZipNN is not None: a.add("zipnn", len(ZipNN(bytearray_dtype="float32", threads=1).compress(bytearray(x.tobytes()))))
    f = lambda k: ("%.4f" % (a.b[k] / a.raw)) if k in a.b else "-"
    print("  same, weights alone at step 300 (no reference): ours compact A %s B %s C %s D %s | fast A %s B %s C %s D %s | ZipNN %s" % (f("A1"), f("B1"), f("C1"), f("D1"), f("A0"), f("B0"), f("C0"), f("D0"), f("zipnn")), flush=True)
toy_training()
alone("SmolLM2-360M-WikiSQL (float32 fine-tune)",''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
import ast; ast.parse(s); print("ok")
