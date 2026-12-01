import subprocess
code = r'''
import torch, bitsandbytes.functional as BF
torch.manual_seed(0); N, T, b2 = 1 << 20, 600, 0.95
scale = torch.exp(torch.randn(N, device="cuda") * 2.0)           # v spans decades inside a block, like real weights
code2 = BF.create_dynamic_map(signed=False)
for name in ("bnb dynamic unsigned (state2 code)", "bnb dynamic signed (default)"):
    vt = scale.clone(); vh = scale.clone()
    for t in range(T):
        g2 = torch.randn(N, device="cuda") ** 2 * scale
        vt = b2 * vt + (1 - b2) * g2; x = b2 * vh + (1 - b2) * g2
        q, s = (BF.quantize_blockwise(x, code=code2.to(x.device), blocksize=256) if "unsigned" in name else BF.quantize_blockwise(x, blocksize=256)); vh = BF.dequantize_blockwise(q, s)
    r = (vh / vt); u = (vt / vh.clamp_min(1e-30)).sqrt(); big = scale > scale.median()
    print("%-36s stored/true v 5-95%%: [%.2f, %.2f] median %.3f | update factor mean %.3f std %.3f | upper-half-scale weights: 5-95%% [%.2f, %.2f]" % (
        name, *torch.quantile(r[:200000], torch.tensor([0.05, 0.95], device="cuda")).tolist(), r.median().item(), u[torch.isfinite(u)].clamp_max(10).mean().item(), u[torch.isfinite(u)].clamp_max(10).std().item(), *torch.quantile(r[big][:200000], torch.tensor([0.05, 0.95], device="cuda")).tolist()))
'''
open("/content/sim_bnb_v_inner.py", "w").write(code)
print(subprocess.run("python /content/sim_bnb_v_inner.py 2>&1 | grep -v Warn | tail -4", shell=True, capture_output=True, text=True, executable="/bin/bash").stdout)
