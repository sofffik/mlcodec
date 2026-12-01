import subprocess
print(subprocess.run("""python -c "
import torch, bitsandbytes.functional as BF
m = torch.randn(4096, 2048, device='cuda') * 1e-3; m[:, :8] *= 50
q, s = BF.quantize_blockwise(m, blocksize=256); r = BF.dequantize_blockwise(q, s)
rel = ((r - m).abs() / m.abs().clamp_min(1e-12)).flatten()
print('q', q.dtype, tuple(q.shape), 'absmax', tuple(s.absmax.shape), 'blocksize', s.blocksize, '| rel err median %.4f 90pct %.4f' % (rel.median(), rel.quantile(0.9) if rel.numel() < 16_000_000 else rel.sort().values[int(rel.numel()*0.9)]))
" 2>&1 | grep -v Warn | tail -3""", shell=True, capture_output=True, text=True, executable="/bin/bash").stdout)
