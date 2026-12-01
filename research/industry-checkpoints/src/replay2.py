"""Replay instead of storing: from one saved state (weights + optimizer state + position in the data), is the state 1000 steps later
reproduced bit for bit by simply training again on the GPU? Tested twice inside one process and across separate processes (hash printed).
Modes: default, deterministic flags, deterministic + 16-bit autocast. OWN TOY RUN (small transformer, laptop GPU)."""
import sys, os, time, hashlib, copy, numpy as np, torch, torch.nn.functional as F
mode = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
if mode != "default":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"; torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import optim_toy_model as M
dev = M.dev; amp = mode == "det+autocast"
torch.manual_seed(0); m = M.GPT().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1); g = torch.Generator().manual_seed(1)
def step():
    ix = torch.randint(0, len(M.data) - M.CTX - 1, (M.BS,), generator=g)
    x = torch.stack([M.data[i:i + M.CTX] for i in ix]).to(dev); y = torch.stack([M.data[i + 1:i + M.CTX + 1] for i in ix]).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        loss = F.cross_entropy(m(x).view(-1, 256).float(), y.view(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
for _ in range(200): step()
S0 = (copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict()), g.get_state())           # the saved checkpoint + data position
def run():
    m.load_state_dict(S0[0]); opt.load_state_dict(copy.deepcopy(S0[1])); g.set_state(S0[2])
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(STEPS): step()
    if dev == "cuda": torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / STEPS
    w = np.concatenate([p.detach().cpu().numpy().ravel() for p in m.parameters()]); st = opt.state_dict()["state"]
    mo = np.concatenate([st[i]["exp_avg"].cpu().numpy().ravel() for i in sorted(st)]); vo = np.concatenate([st[i]["exp_avg_sq"].cpu().numpy().ravel() for i in sorted(st)])
    return w, mo, vo, dt
a = run(); b = run()
same = [float(np.mean(x.view(np.int32) == y.view(np.int32))) for x, y in zip(a[:3], b[:3])]
h = hashlib.sha256(a[0].tobytes() + a[1].tobytes() + a[2].tobytes()).hexdigest()[:16]
print("%-14s %d steps: second run identical bit for bit: weights %.4f%%, first moment %.4f%%, second moment %.4f%% | %.2f ms per step | hash %s" % (mode, STEPS, 100 * same[0], 100 * same[1], 100 * same[2], 1000 * min(a[3], b[3]), h), flush=True)
