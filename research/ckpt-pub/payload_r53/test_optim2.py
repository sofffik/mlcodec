"""Real training checkpoints. Fine-tune Pythia-70m with AdamW for about a thousand steps on this machine and keep whole
checkpoints ({"model": ..., "optimizer": ...}) at four steps. Then:
  A. every array alone (weights, first moments, second moments): mlcodec against ZipNN;
  B. whole checkpoints saved with mlcodec's checkpoint writer against an earlier one, with and without the built-in
     prediction of second moments; loaded back and compared bit for bit."""
import copy, json, os, struct, sys, time, urllib.request
import numpy as np
import torch
import mlcodec
from mlcodec import torch_ckpt as tc
SMOKE = bool(os.environ.get("SMOKE"))
torch.manual_seed(0); torch.set_num_threads(4)
LR, B1, B2, EPS, WD = 1e-5, 0.9, 0.999, 1e-8, 0.01
if SMOKE:
    class _M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.e = torch.nn.Embedding(5000, 64); s.l = torch.nn.Linear(64, 5000)
        def forward(s, x, labels=None):
            o = s.l(s.e(x)); r = type("R", (), {})(); r.loss = torch.nn.functional.cross_entropy(o.view(-1, 5000), labels.view(-1)); return r
    model = _M(); ids = torch.randint(0, 600, (20000,))
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m").float(); model.train()
    text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
    ids = tok(text, return_tensors="pt").input_ids[0]
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD)
g = torch.Generator().manual_seed(1)
def step():
    off = torch.randint(0, len(ids) - 65, (2,), generator=g); x = torch.stack([ids[o:o + 64] for o in off])
    loss = model(x, labels=x).loss; loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); return float(loss)
t0 = time.time()
for _ in range(20): step()
per = (time.time() - t0) / 20; base = 30 if SMOKE else 1000 if per * 1100 < 1500 else 500 if per * 600 < 1500 else 200
print("%.2f s per step; checkpoints at steps %d, %d, %d, %d" % (per, base, base + 1, base + 10, base + 100), flush=True)
def snap(): return copy.deepcopy({"model": model.state_dict(), "optimizer": opt.state_dict()})
S = {}; n = 20
for target in (base, base + 1, base + 10, base + 100):
    while n < target: step(); n += 1
    S[target] = snap()
print("trained %d steps in %.0f s" % (n, time.time() - t0), flush=True)
T = base + 100
def arrays(ck):
    st = ck["optimizer"]["state"]
    w = np.concatenate([p.detach().numpy().ravel() for p in params]) if ck is S[T] else None
    return w, np.concatenate([st[i]["exp_avg"].numpy().ravel() for i in sorted(st)]), np.concatenate([st[i]["exp_avg_sq"].numpy().ravel() for i in sorted(st)])
w, m, v = arrays(S[T])
print("\nA. each array alone, % of raw (smaller is better)")
print("   share of exact zeros: weights %.1f%%, m %.1f%%, v %.1f%%; share of weights that are exactly 16-bit numbers: %.1f%%" % (
    100 * np.mean(w.view(np.uint32) == 0), 100 * np.mean(m.view(np.uint32) == 0), 100 * np.mean(v.view(np.uint32) == 0),
    100 * np.mean(w.astype(np.float16).astype(np.float32).view(np.uint32) == w.view(np.uint32))))
zs = None
try:
    from zipnn import ZipNN
    z = ZipNN(bytearray_dtype="float32", threads=4); zs = [100.0 * len(z.compress(bytearray(a.tobytes()))) / a.nbytes for a in (w, m, v)]
except Exception as e: print("   ZipNN not run: %r" % (repr(e)[:80],))
for name, a, i in (("weights", w, 0), ("first moments m", m, 1), ("second moments v", v, 2)):
    f = 100.0 * len(mlcodec.compress(a, level=0)) / a.nbytes; c = 100.0 * len(mlcodec.compress(a, level=1)) / a.nbytes
    assert mlcodec.decompress(mlcodec.compress(a, level=0), a.dtype, a.shape).tobytes() == a.tobytes()
    print("   %-18s mlcodec fast %6.2f%%  compact %6.2f%%" % (name, f, c) + ("   ZipNN %6.2f%%" % zs[i] if zs else ""), flush=True)
print("   (round 26, before the change: mlcodec 82.1 / 83.8 / 84.5%, ZipNN 72.8 / 64.1 / 62.6%)")

print("\nB. whole checkpoint through mlcodec's checkpoint writer, % of raw tensor bytes; times in seconds")
def same(a, b):
    if isinstance(a, dict): return isinstance(b, dict) and len(a) == len(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a): return np.asarray(b).tobytes() == a.numpy().tobytes()
    return a == b or (isinstance(a, float) and abs(a - b) < 1e-12)
def run(new, old, level, mode):                 # mode: "plain" no prediction, "named" only rules of recognised optimizer state, "full" + rules read off the data
    keep = tc._find_rule
    if mode == "named": tc._find_rule = lambda a, r, g: []
    try:
        t = time.perf_counter(); size, raw = tc.torch_save("c.ckp", new, prev=old, level=level, predict=mode != "plain"); te = time.perf_counter() - t
    finally: tc._find_rule = keep
    t = time.perf_counter(); got = tc.torch_load("c.ckp", prev=old); td = time.perf_counter() - t
    data = open("c.ckp", "rb").read(); fl = struct.unpack("<Q", data[-8:])[0]; foot = json.loads(data[-8 - fl:-8]); del data
    global LAST; LAST = {}
    for e in foot["tensors"]:
        part = "v" if '"exp_avg_sq"' in e["id"] else "m" if '"exp_avg"' in e["id"] else "weights"
        d = LAST.setdefault(part, [0, 0, {}]); d[0] += e["len"]; d[1] += e["raw"]
        if "pred" in e: d[2][e["pred"]["kind"]] = d[2].get(e["pred"]["kind"], 0) + e["raw"]
    ok = same(new, got); os.remove("c.ckp"); return 100.0 * size / raw, te, td, ok
def parts(): return "   ".join("%s %.2f%%%s" % (k, 100.0 * d[0] / d[1], (" [" + ", ".join("%s on %.0f%% of bytes" % (kk, 100.0 * vv / d[1]) for kk, vv in sorted(d[2].items())) + "]") if d[2] else "") for k, d in sorted(LAST.items()))
for level, lname in ((0, "fast"), (1, "compact")):
    a = run(S[T], None, level, "full"); print("   %-8s alone:                         %6.2f%%  save %5.2f  load %5.2f  exact: %s" % ((lname,) + a), flush=True)
    for K in (1, 10, 100):
        p = run(S[base + K], S[base], level, "plain"); pp = parts(); q = run(S[base + K], S[base], level, "named"); qp = parts(); f = run(S[base + K], S[base], level, "full"); fp = parts()
        print("   %-8s against %3d step(s) earlier:    plain %6.2f%% (save %5.2f load %5.2f, exact %s)   optimizer rules by name %6.2f%% (save %5.2f load %5.2f, exact %s)   + rules read off the data %6.2f%% (save %5.2f load %5.2f, exact %s)" % ((lname, K) + p + q + f), flush=True)
        print("            plain:                 " + pp, flush=True)
        print("            rules by name:         " + qp, flush=True)
        print("            + rules from the data: " + fp, flush=True)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'optim_planes.py')).read())
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'optim_lazy.py')).read())
