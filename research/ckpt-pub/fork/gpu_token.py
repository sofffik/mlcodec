"""One generated token through a whole model, one request at a time: every weight matrix of the model is used once,
as matrix times vector, one after another - so nothing stays in the GPU's cache between uses, unlike a loop over one
matrix. Three ways: plain (weights resident), two-step (decode to memory, then multiply), fused (multiply from the
compressed stream). Layout and kernels come from gpu_fused2.py (shared word stream per group of 32 threads).
usage: gpu_token.py <file of real bfloat16 weights> <width> <S> <blocks>"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); NB = int(sys.argv[4])
head = open(os.path.join(here, "gpu_fused2.py"), encoding="utf-8").read().split('print("shared word stream')[0]
exec(compile(head, "gpu_fused2_head", "exec"))                                # model sizes, encoder, kernels, launch helpers
shapes = [s for _ in range(NB) for _, s in MATS[:4]] + [MATS[4][1]]
mats = []; raw_total = 0; comp_total = 0
for (R, C) in shapes:
    a = real((R, C)); code, ln, lut = make_code(a); bits, off, raw, M, n = encode(a, code, ln)
    mats.append(dict(R=R, C=C, M=M, n=n, bits=bits, off=off, raw=raw, lut=torch.from_numpy(lut.view(np.int16)).to(dev),
                     W=torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16).to(dev), y=torch.zeros(R, dtype=torch.float32, device=dev)))
    raw_total += n * 2; comp_total += bits.numel() * 4 + off.numel() * 4 + raw.numel()
buf = torch.empty(max(m["M"] for m in mats), dtype=torch.int16, device=dev)
x0 = torch.randn(shapes[0][1], device=dev, generator=torch.Generator(dev).manual_seed(5)).to(torch.bfloat16)
def nxt(y, C):                                    # the next matrix's input: same cheap step in every variant
    y = torch.tanh(y.float()); return (y[:C] if y.numel() >= C else y.repeat((C + y.numel() - 1) // y.numel())[:C]).contiguous()
def token_plain():
    x = x0.float()
    for i, m in enumerate(mats):
        y = F.linear(x.to(torch.bfloat16), m["W"]); x = nxt(y, mats[i + 1]["C"]) if i + 1 < len(mats) else y
    torch.cuda.synchronize(); return x
def token_two():
    x = x0.float()
    for i, m in enumerate(mats):
        launch(KD, m["M"], [P(m["bits"]), P(m["off"]), P(m["lut"]), P(m["raw"]), P(buf), ctypes.c_uint(S), ctypes.c_ulonglong(m["M"])])
        y = F.linear(x.to(torch.bfloat16), buf[:m["n"]].view(torch.bfloat16).view(m["R"], m["C"])); x = nxt(y, mats[i + 1]["C"]) if i + 1 < len(mats) else y
    torch.cuda.synchronize(); return x
def token_fused():
    x = x0.float()
    for i, m in enumerate(mats):
        xin = x.to(torch.bfloat16).float().contiguous(); y = m["y"]; y.zero_()                       # the same rounded input as the other ways
        launch(KM, m["M"], [P(m["bits"]), P(m["off"]), P(m["lut"]), P(m["raw"]), P(xin), P(y), ctypes.c_uint(S), ctypes.c_ulonglong(m["n"]), ctypes.c_uint(m["C"]), ctypes.c_uint(m["R"])])
        x = nxt(y, mats[i + 1]["C"]) if i + 1 < len(mats) else y
    torch.cuda.synchronize(); return x
def med(f, n=15, warm=40):
    for _ in range(warm): f()
    ts = []
    for _ in range(n): t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), min(ts), max(ts)
same2 = bool(torch.equal(token_two().float(), token_plain().float()))
tp, t2, tf = med(token_plain), med(token_two), med(token_fused)
print("width %d, %d blocks + output layer: %d matrices, %.2f GB of bfloat16 weights, stored at %.1f%% (%.2f GB); %s; %d values per thread" % (
    D, NB, len(mats), raw_total / 1e9, 100.0 * comp_total / raw_total, comp_total / 1e9, torch.cuda.get_device_name(0), S))
print("   one token, every matrix once, ms (median of 15, range):")
print("      plain, weights resident          %7.2f (%.2f-%.2f)   = %.0f GB/s of weights" % (1e3 * tp[0], 1e3 * tp[1], 1e3 * tp[2], raw_total / 1e9 / tp[0]))
print("      two-step: decode, then multiply  %7.2f (%.2f-%.2f)   x%.2f   (output identical to plain: %s)" % (1e3 * t2[0], 1e3 * t2[1], 1e3 * t2[2], t2[0] / tp[0], same2))
print("      fused: multiply from the stream  %7.2f (%.2f-%.2f)   x%.2f" % (1e3 * tf[0], 1e3 * tf[1], 1e3 * tf[2], tf[0] / tp[0]))
