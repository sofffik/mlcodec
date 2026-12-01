"""Sofi: 'a checkpoint is the result of how the loss function behaves; store that instead'.
Test: store only the loss value of every step (4 bytes per step) next to one full checkpoint. Re-train from the checkpoint and compare each new
loss with the stored one. Does the comparison (a) pass on all steps when the weights come out identical, (b) catch the step where a run goes off?
OWN TOY RUN (small transformer, laptop GPU)."""
import sys, os, copy, hashlib, numpy as np, torch, torch.nn.functional as F
mode = sys.argv[1]; STEPS = 1000
if mode != "default":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"; torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import optim_toy_model as M
dev = M.dev
torch.manual_seed(0); m = M.GPT().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1); g = torch.Generator().manual_seed(1)
def step():
    ix = torch.randint(0, len(M.data) - M.CTX - 1, (M.BS,), generator=g)
    x = torch.stack([M.data[i:i + M.CTX] for i in ix]).to(dev); y = torch.stack([M.data[i + 1:i + M.CTX + 1] for i in ix]).to(dev)
    loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); return loss.detach()
def whash(): return hashlib.md5(torch.cat([p.detach().flatten() for p in m.parameters()]).cpu().numpy().tobytes()).hexdigest()
for _ in range(200): step()
S0 = (copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict()), g.get_state())
def run():
    m.load_state_dict(S0[0]); opt.load_state_dict(copy.deepcopy(S0[1])); g.set_state(S0[2]); L = []; H = []
    for _ in range(STEPS): L.append(step().cpu().numpy().view(np.int32).item()); H.append(whash())
    return np.array(L), H
La, Ha = run(); Lb, Hb = run()
wd = [i for i in range(STEPS) if Ha[i] != Hb[i]]; ld = [i for i in range(STEPS) if La[i] != Lb[i]]
size = "stored: %d loss values = %d bytes, against %.1f MB for the weights and optimizer state" % (STEPS, 4 * STEPS, 12 * sum(p.numel() for p in m.parameters()) / 1e6)
if not wd: print("%-14s weights identical on all %d steps; loss values identical on all steps: %s | %s" % (mode, STEPS, not ld, size))
else: print("%-14s weights first differ after step %d; the stored loss first disagrees at step %s (%s) | weights differ on %d steps, loss on %d | %s"
            % (mode, wd[0] + 1, ld[0] + 1 if ld else "never", ("%d steps later" % (ld[0] - wd[0])) if ld else "-", len(wd), len(ld), size))
