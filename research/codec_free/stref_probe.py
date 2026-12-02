"""Probe: is a float GGUF file a pure function of the upstream safetensors? PREDICTION_stref.md.
Range requests only (headers + slices). usage: stref_probe.py <upstream repo> <gguf repo> [gguf file]"""
import json, os, re, struct, sys, time
import numpy as np, requests, zstandard as zs
os.environ.setdefault("WORK", os.path.join(os.environ.get("TEMP", "/tmp"), "stref_work"))
import xscore_job as X
import mlcodec
from mlcodec import gguf_repo as G
from huggingface_hub import hf_hub_url

S = requests.Session(); NP = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "F64": np.float64}


def rng(repo, fn, a, b):
    r = S.get(hf_hub_url(repo, fn), headers={"Range": "bytes=%d-%d" % (a, b - 1)}, timeout=300); assert r.status_code in (200, 206), (repo, fn, r.status_code); return r.content[:b - a]


def st_header(repo, fn):
    n = struct.unpack("<Q", rng(repo, fn, 0, 8))[0]; h = json.loads(rng(repo, fn, 8, 8 + n)); h.pop("__metadata__", None)
    return {k: (v["dtype"], v["shape"], 8 + n + v["data_offsets"][0]) for k, v in h.items()}


def as_f32(raw, dt):
    if dt == "BF16": return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, NP[dt]).astype(np.float32)


def cast(raw, sdt, gty):
    """the upstream slice as the bits the converter would write for GGUF type gty"""
    v = as_f32(raw, sdt)
    with np.errstate(all="ignore"):
        if gty == "F32": return v.view(np.uint32)
        if gty == "F16": return v.astype(np.float16).view(np.uint16)
    u = v.view(np.uint32); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)          # BF16: round to nearest even


def main():
    up, grepo = sys.argv[1], sys.argv[2]; files, info = X.ggufs(grepo)
    gf = sys.argv[3] if len(sys.argv) > 3 else sorted((f for f in files if X.kind(f[0]) <= 2 and "mmproj" not in f[0].lower()), key=lambda f: (X.kind(f[0]), f[1]))[0][0]
    R = X.Remote(grepo, gf, dict(files)[gf]); assert R.tl, "GGUF header not readable"
    upf = [s.rfilename for s in X.api.model_info(up).siblings if s.rfilename.endswith(".safetensors")]
    st = {}
    for fn in upf:
        for k, v in st_header(up, fn).items(): st[k] = v + (fn,)
    ft = [t for t in R.tl if t[1] in G.FLOAT]; fbytes = sum(t[4] for t in ft); allb = sum(t[4] for t in R.tl)
    print("upstream %s: %d safetensors tensors in %d file(s), dtypes %s | GGUF %s / %s: %d tensors, %d float (%.1f %% of the tensor bytes), types %s"
          % (up, len(st), len(upf), sorted({v[0] for v in st.values()}), grepo, gf, len(R.tl), len(ft), 100.0 * fbytes / allb, sorted({t[1] for t in ft})), flush=True)
    bycount = {}
    for k, (dt, shape, off, fn) in st.items(): bycount.setdefault(int(np.prod(shape)) if shape else 1, []).append(k)
    paired = sum(t[4] for t in ft if t[2] in bycount); print("float tensors with an upstream tensor of the same element count: %.2f %% of the float bytes" % (100.0 * paired / fbytes))
    order = sorted(ft, key=lambda t: -t[4]); pick = order[:10] + order[len(order) // 2 - 4:len(order) // 2 + 4] + order[-6:]; pick = list(dict.fromkeys(pick))
    zc = zs.ZstdCompressor(level=9); tot = eq = 0; wsum = wres = wnow = 0.0; t0 = time.time()
    for t in pick:
        name, ty, n, off, nb = t[:5]; isz = 4 if ty == "F32" else 2; cands = bycount.get(n, [])
        if not cands: print("   %-44s %-5s %9d values: no upstream tensor of this size" % (name[:44], ty, n)); continue
        num = re.findall(r"\d+", name); same = [c for c in cands if re.findall(r"\d+", c)[:1] == num[:1]] or cands
        k0 = min(n, 4096); R.need(off, off + isz * k0); R.f.seek(off); g0 = np.frombuffer(R.f.read(isz * k0), np.uint32 if ty == "F32" else np.uint16)
        best = None
        for c in same[:12]:
            dt, shape, soff, fn = st[c]; ssz = np.dtype(NP[dt]).itemsize; sraw = rng(up, fn, soff, soff + ssz * k0)
            gv = g0.view(np.float32 if ty == "F32" else np.float16).astype(np.float32) if ty != "BF16" else (g0.astype(np.uint32) << 16).view(np.float32)
            with np.errstate(all="ignore"): cr = float(np.nan_to_num(np.corrcoef(as_f32(sraw, dt), gv)[0, 1])) if k0 > 2 else 0.0
            e = float((cast(sraw, dt, ty) == g0).mean()) + cr                # equal positions first, correlation to break ties among near-zero
            if best is None or e > best[0]: best = (e, c, cr)
        c = best[1]; dt, shape, soff, fn = st[c]; ssz = np.dtype(NP[dt]).itemsize; m = min(n, 1 << 20); w0 = (n - m) // 2
        R.need(off + isz * w0, off + isz * (w0 + m)); R.f.seek(off + isz * w0); graw = R.f.read(isz * m); g = np.frombuffer(graw, np.uint32 if ty == "F32" else np.uint16)
        p = cast(rng(up, fn, soff + ssz * w0, soff + ssz * (w0 + m)), dt, ty); same_bits = int((p == g).sum()); res = len(zc.compress((p ^ g).tobytes()))
        now = len(mlcodec.compress(np.frombuffer(graw, np.float32 if ty == "F32" else np.uint16 if ty == "BF16" else np.float16)))
        tot += m; eq += same_bits; wsum += nb; wres += nb * res / len(graw); wnow += nb * now / len(graw)
        print("   %-30s %-4s %10d values <- %-44s %-4s | equal after the cast %8.4f %% | correlation %.3f | residual %6.3f %% | float coder today %5.1f %%"
              % (name[:30], ty, n, c[-44:], dt, 100.0 * same_bits / m, best[2], 100.0 * res / len(graw), 100.0 * now / len(graw)), flush=True)
    print("STREF %s <- %s | %d tensors sampled (%.0f %% of the float bytes by tensor size) | values equal after the cast %.4f %% | float file cost, weighted by tensor size: %.2f %% given the upstream weights, %.1f %% today | traffic %.0f MB, %.0f s"
          % (gf, up, len(pick), 100.0 * wsum / fbytes, 100.0 * eq / max(tot, 1), 100.0 * wres / max(wsum, 1), 100.0 * wnow / max(wsum, 1), R.bytes / 1e6, time.time() - t0))
    R.close()


if __name__ == "__main__":
    main()
