"""DFloat11's own GPU kernel and encoder against our prototype, on the same card and the same real bfloat16 weights.
One token for one request: every matrix of a model (width given, 4 matrices per block) used once as matrix x vector,
one after another, so the GPU cache does not help. Ways compared:
  plain             weights resident, torch F.linear
  DFloat11          their encoder (dfloat11_utils.encode_weights) and their kernel (decode.ptx), then F.linear
  ours, two-step    our decode kernel (shared word stream), then F.linear
  ours, fused       multiply straight from the compressed stream
usage: gpu_vs_df11.py <file of real bfloat16 weights> <width> <S> <blocks>"""
import os, sys, warnings
warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__)); NB = int(sys.argv[4])
head = open(os.path.join(here, "gpu_fused2.py"), encoding="utf-8").read().split('print("shared word stream')[0]
exec(compile(head, "gpu_fused2_head", "exec"))
import contextlib, io, math
import cupy as cp
from dfloat11 import dfloat11 as df
from dfloat11.dfloat11_utils import get_codec, get_32bit_codec, get_luts, encode_weights
shapes = [s for _ in range(NB) for _, s in MATS[:4]]
mats = []; raw_total = 0; ours_total = 0; df_total = 0; t_df = 0.0; t_ours = 0.0
for k, (R, C) in enumerate(shapes):
    a = real((R, C)); wt = torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
    t = time.perf_counter(); code, ln, lut = make_code(a); bits, off, raw, M, n = encode(a, code, ln); t_ours += time.perf_counter() - t
    t = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):                              # their encoder prints the code table
        _c, counter = get_codec(wt.flatten()); codec, _, table = get_32bit_codec(counter); luts = get_luts(table)
        enc, other, outpos, gaps, _ = encode_weights([wt.flatten()], codec, df.bytes_per_thread, df.threads_per_block[0])
    t_df += time.perf_counter() - t
    op = outpos.view(torch.uint32).numpy() if outpos.dtype != torch.uint32 else outpos.numpy()
    shm = df.threads_per_block[0] * 4 + 4 + int((op[1:].astype(np.int64) - op[:-1].astype(np.int64)).max()) * 2
    mats.append(dict(R=R, C=C, M=M, n=n, bits=bits, off=off, raw=raw, lut=torch.from_numpy(lut.view(np.int16)).to(dev), W=wt.to(dev), y=torch.zeros(R, dtype=torch.float32, device=dev),
                     d_luts=luts.to(dev), d_enc=enc.to(dev), d_other=other.to(dev), d_pos=outpos.to(dev), d_gaps=gaps.to(dev), d_shm=shm, d_nluts=luts.shape[0], d_nbytes=enc.numel(),
                     d_grid=(int(math.ceil(enc.numel() / (df.threads_per_block[0] * df.bytes_per_thread))),)))
    raw_total += n * 2; ours_total += bits.numel() * 4 + off.numel() * 4 + raw.numel(); df_total += enc.numel() + other.numel() + outpos.numel() * outpos.element_size() + gaps.numel()
    print("   encoded matrix %d of %d (%d x %d)" % (k + 1, len(shapes), R, C), file=sys.stderr, flush=True)
buf = torch.empty(max(m["M"] for m in mats), dtype=torch.int16, device=dev); dbuf = torch.empty(max(m["n"] for m in mats), dtype=torch.bfloat16, device=dev)
x0 = torch.randn(shapes[0][1], device=dev, generator=torch.Generator(dev).manual_seed(5)).to(torch.bfloat16)
def nxt(y, C):
    y = torch.tanh(y.float()); return (y[:C] if y.numel() >= C else y.repeat((C + y.numel() - 1) // y.numel())[:C]).contiguous()
def dec_df(m):
    df._decode(grid=m["d_grid"], block=df.threads_per_block, shared_mem=m["d_shm"], args=[m["d_luts"].data_ptr(), m["d_enc"].data_ptr(), m["d_other"].data_ptr(),
               m["d_pos"].data_ptr(), m["d_gaps"].data_ptr(), dbuf.data_ptr(), m["d_nluts"], m["d_nbytes"], m["n"]])
def dec_ours(m): launch(KD, m["M"], [P(m["bits"]), P(m["off"]), P(m["lut"]), P(m["raw"]), P(buf), ctypes.c_uint(S), ctypes.c_ulonglong(m["M"])])
def chain(mult):
    x = x0.float()
    for i, m in enumerate(mats):
        y = mult(m, x); x = nxt(y, mats[i + 1]["C"]) if i + 1 < len(mats) else y
    torch.cuda.synchronize(); return x
def m_plain(m, x): return F.linear(x.to(torch.bfloat16), m["W"])
def m_df(m, x): dec_df(m); return F.linear(x.to(torch.bfloat16), dbuf[:m["n"]].view(m["R"], m["C"]))
def m_two(m, x): dec_ours(m); return F.linear(x.to(torch.bfloat16), buf[:m["n"]].view(torch.bfloat16).view(m["R"], m["C"]))
def m_fused(m, x):
    xin = x.to(torch.bfloat16).float().contiguous(); y = m["y"]; y.zero_()
    launch(KM, m["M"], [P(m["bits"]), P(m["off"]), P(m["lut"]), P(m["raw"]), P(xin), P(y), ctypes.c_uint(S), ctypes.c_ulonglong(m["n"]), ctypes.c_uint(m["C"]), ctypes.c_uint(m["R"])]); return y
def only(dec):
    for m in mats: dec(m)
    torch.cuda.synchronize()
def med(f, n=15, warm=40):
    for _ in range(warm): f()
    ts = []
    for _ in range(n): t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), min(ts), max(ts)
ok_df = True; ok_ours = True
for m in mats:
    dec_df(m); dec_ours(m); torch.cuda.synchronize(); ref = m["W"].view(torch.int16).reshape(-1)
    ok_df &= bool(torch.equal(dbuf[:m["n"]].view(torch.int16), ref)); ok_ours &= bool(torch.equal(buf[:m["n"]], ref))
ref = chain(m_plain).float(); same_df = bool(torch.equal(chain(m_df).float(), ref)); same_two = bool(torch.equal(chain(m_two).float(), ref))
err_f = float((chain(m_fused).double() - ref.double()).abs().max() / ref.double().abs().max())
tp = med(lambda: chain(m_plain)); td = med(lambda: chain(m_df)); t2 = med(lambda: chain(m_two)); tf = med(lambda: chain(m_fused)); od = med(lambda: only(dec_df)); oo = med(lambda: only(dec_ours))
print("width %d, %d blocks: %d matrices, %.2f GB of real bfloat16 weights; %s; dfloat11 %s (%d bytes of stream per thread, %d threads per block); ours: %d values per thread" % (
    D, NB, len(mats), raw_total / 1e9, torch.cuda.get_device_name(0), df.version, df.bytes_per_thread, df.threads_per_block[0], S))
print("   stored size: DFloat11 %.2f%% of plain, ours %.2f%%;   encoding time on this laptop: DFloat11 %.0f s, ours %.0f s" % (100.0 * df_total / raw_total, 100.0 * ours_total / raw_total, t_df, t_ours))
print("   weights restored bit for bit: DFloat11 %s, ours %s;   result of the chain identical to plain: DFloat11 %s, ours two-step %s; ours fused differs by %.1e (it adds in float32, plain rounds each product sum to bfloat16)" % (ok_df, ok_ours, same_df, same_two, err_f))
print("   decode only, all matrices once:   DFloat11 %6.2f ms = %5.1f GB/s    ours %6.2f ms = %5.1f GB/s" % (1e3 * od[0], raw_total / 1e9 / od[0], 1e3 * oo[0], raw_total / 1e9 / oo[0]))
print("   one token, every matrix once, ms (median of 15, range):")
for name, t in (("plain, weights resident", tp), ("DFloat11: decode, then multiply", td), ("ours two-step: decode, then multiply", t2), ("ours fused: multiply from the stream", tf)):
    print("      %-38s %7.2f (%.2f-%.2f)   x%.2f   extra %.1f ms per GB of weights" % (name, 1e3 * t[0], 1e3 * t[1], 1e3 * t[2], t[0] / tp[0], 1e3 * (t[0] - tp[0]) / (raw_total / 1e9)))
