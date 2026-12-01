import subprocess
code = r'''
cd /content
echo "pip skipped (installed)"
PYTHONPATH=/content/torchao_pkg python - <<'PY'
import torch, torchao
try: from torchao.optim import AdamW4bit
except ImportError: from torchao.prototype.low_bit_optim import AdamW4bit
print("torch", torch.__version__, "torchao", torchao.__version__)
p = torch.nn.Parameter(torch.randn(4096, 2048, device="cuda")); small = torch.nn.Parameter(torch.randn(64, device="cuda"))
o = AdamW4bit([p, small], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
p.grad = torch.randn_like(p); small.grad = torch.randn_like(small); w0 = p.detach().clone(); o.step()
def nbytes(t):
    try: return sum(x.numel() * x.element_size() for x in t.__tensor_flatten__()[0] and [getattr(t, a) for a in t.__tensor_flatten__()[0]])
    except Exception: return t.numel() * t.element_size()
for name, q in (("big", p), ("small", small)):
    st = o.state[q]; tot = sum(nbytes(v) for k, v in st.items() if torch.is_tensor(v) and k != "step")
    print(name, "n", q.numel(), "state types", {k: type(v).__name__ for k, v in st.items()}, "state bytes/param %.3f" % (tot / q.numel()))
print("param moved", bool((p.detach() != w0).any()), "finite", bool(torch.isfinite(p).all()))
PY
PYTHONPATH=/content/torchao_pkg SMOKE=1 SCHED=cos ARM=D4b16s SEED=11 STEPS=120 timeout 400 python /content/big_scratch.py /content/smoke_d4 2>&1 | grep -vi warn | tail -3
echo SMOKE_END
'''
open("/content/smoke_d4.sh", "w").write(code)
subprocess.Popen("nohup bash /content/smoke_d4.sh > /content/smoke_d4.log 2>&1 &", shell=True); print("started")
