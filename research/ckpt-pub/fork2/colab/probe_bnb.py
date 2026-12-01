import subprocess
print(subprocess.run("""python -c "
import torch, bitsandbytes as bnb
p = torch.nn.Parameter(torch.randn(4096, 1024, device='cuda')); o = bnb.optim.AdamW8bit([p], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
p.grad = torch.randn_like(p); o.step(); s = o.state[p]
print('bnb', bnb.__version__, 'torch', torch.__version__, 'state keys', sorted(s.keys()), {k: (tuple(v.shape), str(v.dtype)) for k, v in s.items() if torch.is_tensor(v)})
" 2>&1 | grep -v Warn | tail -3""", shell=True, capture_output=True, text=True, executable="/bin/bash").stdout)
