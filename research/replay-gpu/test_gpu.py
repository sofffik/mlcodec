"""Round trip of special values and of a short training run: GPU file -> GPU reader and C reader, bit for bit."""
import sys, tempfile, types
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1] / "benchmarks" / "gpu")]
import recorder as G
from replay_gpu import Job

def snap(job): return {n: [t.detach().clone() for t in (p, job.opt.state[p]["exp_avg"], job.opt.state[p]["exp_avg_sq"])] for n, p in job.names}
def same(a, b): return all(torch.equal(x.view(torch.int32), y.view(torch.int32)) for n in a for x, y in zip(a[n], b[n]))

job = Job(types.SimpleNamespace(tiny=True, batch=4, seq=128))
for i in range(1, 4): job.backward(i); job.opt.step()
with tempfile.TemporaryDirectory() as d:
    r = G.GpuRecorder(job.opt, job.names, d, step=3); want = {3: snap(job)}; plan = ["bf16", "bf16", "clip", "accum4", "fp32", "special", "zero", "tamper", "bf16"]
    for i, v in enumerate(plan, 4):
        job.backward(i, v if v in ("accum4", "fp32") else "bf16"); P = [p for _, p in job.names]
        if v == "special":            # raw patterns: signed zeros, subnormals, huge values, every exponent
            for p in P: p.grad.view(-1)[:] = torch.randint(-2**31, 2**31, (p.numel(),), device="cuda", dtype=torch.int64).to(torch.int32).view(torch.float32).nan_to_num(-0.0, 0.0, 1e-42).clamp(-1e15, 1e15)
        if v == "zero":
            for p in P: p.grad.zero_()
        r.step(max_norm=0.1 if v == "clip" else None)
        if v == "tamper":              # an unrecorded change must lead to a full snapshot, not to a wrong history
            with torch.no_grad(): P[0].view(-1)[5] += 1
        want[i] = snap(job)
    r.close(); assert r.bases == 2, r.bases
    st = {n: [t.clone() for t in x] for n, x in want[3].items()}; cpu = {n: dict(zip("wmv", [t.cpu().numpy().ravel() for t in x])) for n, x in want[3].items()}
    rd = G.GpuReader()
    for i, v in enumerate(plan, 4):
        f = Path(d) / ("step-%08d.rg" % i); rd.advance(st, f); cpu = G.cpu_advance(cpu, f)
        if v == "tamper":
            assert not same(st, want[i]); b = torch.load(Path(d) / ("base-%08d.pt" % i), weights_only=True)
            st = {n: [t.cuda() for t in x] for n, x in b.items()}; cpu = {n: dict(zip("wmv", [t.numpy().ravel() for t in x])) for n, x in b.items()}
        assert same(st, want[i]), v
        assert all(np.array_equal(cpu[n][k].view(np.uint32), t.cpu().numpy().ravel().view(np.uint32)) for n in cpu for k, t in zip("wmv", want[i][n])), v
        print("step %d %-8s %.4f bytes/parameter, GPU and C readers exact" % (i, v, r.bytes[i] / job.n))
    bad = bytearray(f.read_bytes()); bad[-5000] ^= 4; f.write_bytes(bad)
    try: rd.advance(st, f); raise SystemExit("damage not detected")
    except ValueError as e: print("damaged file rejected:", e)
print("OK", r.kind)
