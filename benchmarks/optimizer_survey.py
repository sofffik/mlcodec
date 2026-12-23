"""Which optimizers keep state that follows a known rule where the gradient is zero, and what does the checkpoint
writer catch today? Same toy model for every optimizer: an embedding of 20000 x 64 (half of the rows never used, a
step touches about 1% of the rest) and a dense layer. 300 steps, checkpoint, K more steps, checkpoint."""
import copy, json, os, struct, sys, tempfile, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import mlcodec
from mlcodec import torch_ckpt as tc
K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
V, D = 20000, 64
O = torch.optim
CASES = [
    ("SGD momentum 0.9", lambda p: O.SGD(p, lr=1e-3, momentum=0.9)),
    ("SGD momentum + weight decay", lambda p: O.SGD(p, lr=1e-3, momentum=0.9, weight_decay=0.01)),
    ("SGD nesterov", lambda p: O.SGD(p, lr=1e-3, momentum=0.9, nesterov=True)),
    ("Adam", lambda p: O.Adam(p, lr=1e-3)),
    ("Adam + weight decay (coupled)", lambda p: O.Adam(p, lr=1e-3, weight_decay=0.01)),
    ("AdamW", lambda p: O.AdamW(p, lr=1e-3)),
    ("AdamW amsgrad", lambda p: O.AdamW(p, lr=1e-3, amsgrad=True)),
    ("NAdam", lambda p: O.NAdam(p, lr=1e-3)),
    ("RAdam", lambda p: O.RAdam(p, lr=1e-3)),
    ("Adamax", lambda p: O.Adamax(p, lr=1e-3)),
    ("RMSprop", lambda p: O.RMSprop(p, lr=1e-3)),
    ("RMSprop momentum, centered", lambda p: O.RMSprop(p, lr=1e-3, momentum=0.9, centered=True)),
    ("Adagrad", lambda p: O.Adagrad(p, lr=1e-3)),
    ("Adadelta", lambda p: O.Adadelta(p, lr=1.0)),
    ("ASGD", lambda p: O.ASGD(p, lr=1e-3)),
    ("Rprop", lambda p: O.Rprop(p, lr=1e-3)),
]
if hasattr(O, "Adafactor"): CASES.append(("Adafactor", lambda p: O.Adafactor(p, lr=1e-3)))

def footer(path):
    data = open(path, "rb").read(); n = struct.unpack("<Q", data[-8:])[0]; return json.loads(data[-8 - n:-8])

def run(name, make):
    torch.manual_seed(0); emb = torch.nn.Embedding(V, D); lin = torch.nn.Linear(D, 256)
    opt = make(list(emb.parameters()) + list(lin.parameters())); g = torch.Generator().manual_seed(1)
    def steps(k):
        for _ in range(k):
            ids = torch.randint(0, V // 2, (256,), generator=g); lin(emb(ids)).pow(2).mean().backward(); opt.step(); opt.zero_grad()
    def snap(): return copy.deepcopy({"model": {"emb": emb.weight.detach().clone(), "lin": lin.weight.detach().clone()}, "optimizer": opt.state_dict()})
    steps(300); old = snap(); steps(K); new = snap()
    out = []
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.ckp")
        tc.torch_save(p, new, prev=old, predict=False)
        plain = {e["id"]: e for e in footer(p)["tensors"]}
        tc.torch_save(p, new, prev=old); pred = {e["id"]: e for e in footer(p)["tensors"]}
        got = tc.torch_load(p, prev=old)
    st_new, st_old = new["optimizer"]["state"], old["optimizer"]["state"]
    keys = [k for k in st_new.get(0, {}) if torch.is_tensor(st_new[0][k]) and st_new[0][k].ndim >= 1 and st_new[0][k].numel() > 1000]
    rows = [("weights", new["model"]["emb"].numpy(), old["model"]["emb"].numpy(), '[["s","model"],["s","emb"]]')]
    for k in keys: rows.append((k, st_new[0][k].numpy(), st_old[0][k].numpy(), '[["s","optimizer"],["s","state"],["i",0],["s","%s"]]' % k))
    for label, a, b, tid in rows:
        if a.dtype != np.float32 or a.shape != b.shape: out.append((label, "-", "-", "-", "-", "not float32 or shape changed")); continue
        au, bu = a.view(np.uint32).ravel(), b.view(np.uint32).ravel(); nz = bu != 0
        same = 100.0 * np.mean(au == bu)
        # is there one ratio new/old that most of the changed values share? (a rule of the form x -> x * c)
        ch = (au != bu) & nz & (au != 0); note = ""
        if ch.sum() > 1000:
            r = (a.ravel()[ch].astype(np.float64) / b.ravel()[ch].astype(np.float64)); med = float(np.median(r)); note = "%.1f%% of changed values share ratio %.6f" % (100 * np.mean(np.abs(r / med - 1) < 2e-6), med)
        e0, e1 = plain.get(tid), pred.get(tid)
        s0 = "%.2f%%" % (100.0 * e0["len"] / e0["raw"]) if e0 else "?"; s1 = "%.2f%%" % (100.0 * e1["len"] / e1["raw"]) if e1 else "?"
        out.append((label, "%.1f%%" % same, s0, s1, (e1 or {}).get("pred", {}).get("kind", "-"), note))
    ok = all(np.asarray(got["optimizer"]["state"][0][k]).tobytes() == st_new[0][k].numpy().tobytes() for k in keys)
    return out, ok

print("torch %s, K = %d steps between checkpoints; embedding tensor only (20000 x 64, half of the rows never used)" % (torch.__version__, K))
print("%-30s %-18s %10s %11s %11s %-6s %s" % ("optimizer", "tensor", "unchanged", "plain delta", "with pred.", "kind", "what the changed values did"))
for name, make in CASES:
    try: rows, ok = run(name, make)
    except Exception as e: print("%-30s FAILED: %r" % (name, repr(e)[:90])); continue
    for i, r in enumerate(rows): print("%-30s %-18s %10s %11s %11s %-6s %s" % ((name if i == 0 else "",) + r))
    if not ok: print("   RESTORE MISMATCH")
