"""Baselines and ablation for the paper, all on this one machine.
Baselines: FM-Delta (public code, github.com/ningwanyi/FM-Delta, against the same reference), ZipNN (delta mode),
zstd level 3 / 19 and xz preset 6 on the target alone and on the XOR with the reference.
Ablation: four builds of our library, each adding one group of block forms to the one before:
  A 0.2.9   ordered-integer differences, exponent-class contexts, rANS (compact) / prefix codes (fast)
  B 7f8eac3 + zero and mixed-width wrappers, low halves from a dictionary
  C be94bd3 + unchanged-values marking, small steps as bytes
  D 5039cf1 + sign / magnitude symbol (compact profile)
Every coded result is decoded and compared. One thread for all timings. Pairs: Pythia-70m 100k->101k (float16, cast
as in the ULPack paper), MultiBERTs 80k->100k, Amber ckpt_100->101 shard 2,
three SmolLM2-360M fine-tunes against the base (bfloat16 as served)."""
import ctypes, json, lzma, os, subprocess, sys, time, urllib.request
import numpy as np, torch
import zstandard
T0 = time.time(); BUDGET = float(os.environ.get("BUDGET_MIN", "170")) * 60
def left(): return BUDGET - (time.time() - T0)
H = "https://huggingface.co"
LIBS = {}
for tag in ("A", "B", "C", "D"):
    so = os.path.abspath("lib_%s.so" % tag)
    r = subprocess.run(["clang", "-O3", "-march=x86-64-v2", "-shared", "-fPIC", "-pthread", "-o", so, "abl_%s/fdl4.c" % tag], capture_output=True, text=True)
    if r.returncode: print("build %s FAILED: %s" % (tag, r.stderr[-300:])); continue
    L = ctypes.CDLL(so); L.fdl4_bound.restype = ctypes.c_size_t; L.fdl4_bound.argtypes = [ctypes.c_int, ctypes.c_size_t]
    L.fdl4_encode2.restype = ctypes.c_size_t; L.fdl4_encode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    L.fdl4_decode2.restype = ctypes.c_int; L.fdl4_decode2.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    LIBS[tag] = L
print("built:", sorted(LIBS), flush=True)
try:
    import fmd
except Exception as e:
    fmd = None; print("FM-Delta not available: %r" % (e,))
try:
    from zipnn import ZipNN
except Exception as e:
    ZipNN = None; print("ZipNN not available: %r" % (e,))

def ours(L, x, y, w, level):
    n = x.size; cap = L.fdl4_bound(w, n); out = np.empty(cap, np.uint8)
    t = time.perf_counter(); ln = L.fdl4_encode2(w, x.ctypes.data, y.ctypes.data if y is not None else None, n, out.ctypes.data, cap, 1, level); te = time.perf_counter() - t
    assert ln, "encode failed"
    back = np.empty_like(x); t = time.perf_counter(); rc = L.fdl4_decode2(w, out.ctypes.data, ln, y.ctypes.data if y is not None else None, back.ctypes.data, n, 1); td = time.perf_counter() - t
    assert rc == 0 and back.tobytes() == x.tobytes(), "round trip failed"
    return ln, te, td

class Acc:
    def __init__(s): s.raw = 0; s.b = {}; s.te = {}; s.td = {}
    def add(s, key, b, te=0.0, td=0.0):
        s.b[key] = s.b.get(key, 0) + b; s.te[key] = s.te.get(key, 0.0) + te; s.td[key] = s.td.get(key, 0.0) + td

def tensors(tgt, ref, cast16):
    for k, v in tgt.items():
        if not torch.is_tensor(v) or k not in ref or not torch.is_tensor(ref[k]) or ref[k].shape != v.shape or v.numel() == 0: continue
        r = ref[k]
        if v.dtype not in (torch.float32, torch.float16, torch.bfloat16) or r.dtype not in (torch.float32, torch.float16, torch.bfloat16): continue
        if v.dtype != r.dtype:                                # as served: both in the base's 16-bit type (round to nearest even)
            to = r.dtype if r.dtype != torch.float32 else torch.bfloat16
            v = v.to(to); r = r.to(to)
        if cast16 and v.dtype == torch.float32: v = v.half(); r = r.half()
        if v.dtype == torch.float32: yield k, np.ascontiguousarray(v.numpy().reshape(-1)).view(np.uint32), np.ascontiguousarray(r.numpy().reshape(-1)).view(np.uint32), 32, "float32"
        elif v.dtype == torch.float16: yield k, np.ascontiguousarray(v.numpy().reshape(-1)).view(np.uint16), np.ascontiguousarray(r.numpy().reshape(-1)).view(np.uint16), 16, "float16"
        else: yield k, np.ascontiguousarray(v.contiguous().view(torch.int16).numpy().reshape(-1)).view(np.uint16), np.ascontiguousarray(r.contiguous().view(torch.int16).numpy().reshape(-1)).view(np.uint16), 16, "bfloat16"

def measure(label, tgt, ref, cast16=False, heavy=True):
    a = Acc(); kinds = set(); zc3 = zstandard.ZstdCompressor(level=3); zc19 = zstandard.ZstdCompressor(level=19)
    for k, x, y, w, kind in tensors(tgt, ref, cast16):
        a.raw += x.nbytes; kinds.add(kind)
        for tag, L in LIBS.items():
            for lv in (0, 1):
                b, te, td = ours(L, x, y, w, lv); a.add("%s%d" % (tag, lv), b, te, td)
        if fmd is not None:
            xf = x.view(np.float32 if w == 32 else np.float16); yf = y.view(np.float32 if w == 32 else np.float16)       # bfloat16 bits viewed as float16: same sign and order
            try:
                t = time.perf_counter(); c = fmd.compress_param(yf, xf); te = time.perf_counter() - t
                t = time.perf_counter(); d = fmd.decompress_param(c, yf); td = time.perf_counter() - t
                assert np.asarray(d).view(x.dtype).reshape(-1).tobytes() == x.tobytes(), "FM-Delta round trip failed"
                a.add("fmdelta", len(c), te, td)
            except Exception as e:
                print("    FM-Delta failed on %s: %r" % (k, repr(e)[:100]), flush=True); a.add("fmdelta", x.nbytes * 10)
        if ZipNN is not None:
            try:
                z = ZipNN(bytearray_dtype=("float32" if w == 32 else ("bfloat16" if kind == "bfloat16" else "float16")), threads=1, delta_compressed_type="byte")
                t = time.perf_counter(); c = z.compress(bytearray(x.tobytes()), delta_second_data=bytearray(y.tobytes())); te = time.perf_counter() - t
                t = time.perf_counter(); d = z.decompress(c, delta_second_data=bytearray(y.tobytes())); td = time.perf_counter() - t
                a.add("zipnn", len(c), te, td)
            except Exception as e:
                print("    ZipNN failed on %s: %r" % (k, repr(e)[:100]), flush=True); a.add("zipnn", x.nbytes * 10)
        xb = x.tobytes(); xr = (x ^ y).tobytes()
        t = time.perf_counter(); c = zc3.compress(xb); a.add("zstd3", len(c), time.perf_counter() - t)
        a.add("zstd3xor", len(zc3.compress(xr)))
        if heavy:
            t = time.perf_counter(); c = zc19.compress(xb); a.add("zstd19", len(c), time.perf_counter() - t)
            a.add("zstd19xor", len(zc19.compress(xr)))
            t = time.perf_counter(); c = lzma.compress(xb, preset=6); a.add("xz6", len(c), time.perf_counter() - t)
            a.add("xz6xor", len(lzma.compress(xr, preset=6)))
    if not a.raw: print("  %s: nothing comparable" % label); return None
    mb = a.raw / 1e6; f = lambda k: ("%.4f" % (a.b[k] / a.raw)) if k in a.b else "  -   "
    sp = lambda k: ("%.0f/%.0f" % (mb / a.te[k], mb / a.td[k])) if a.te.get(k) and a.td.get(k) else "-"
    print("  %s (%s, %.0f MB, one thread)" % (label, "+".join(sorted(kinds)), mb))
    print("      ours compact: A %s  B %s  C %s  D %s   | ours fast: A %s  B %s  C %s  D %s" % (f("A1"), f("B1"), f("C1"), f("D1"), f("A0"), f("B0"), f("C0"), f("D0")))
    print("      speed MB/s encode/decode, compact: A %s B %s C %s D %s | fast: A %s B %s C %s D %s | FM-Delta %s, ZipNN %s" % (
        sp("A1"), sp("B1"), sp("C1"), sp("D1"), sp("A0"), sp("B0"), sp("C0"), sp("D0"), sp("fmdelta"), sp("zipnn")))
    print("      FM-Delta %s | ZipNN %s | zstd-3 %s (XOR %s) | zstd-19 %s (XOR %s) | xz-6 %s (XOR %s)" % (f("fmdelta"), f("zipnn"), f("zstd3"), f("zstd3xor"), f("zstd19"), f("zstd19xor"), f("xz6"), f("xz6xor")), flush=True)
    return {k: v / a.raw for k, v in a.b.items()}

def fetch(repo, rev, fname, path):
    if os.path.exists(path): return True
    ok = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", path, "%s/%s/resolve/%s/%s" % (H, repo, rev, fname)]).returncode == 0
    if not ok: print("    DOWNLOAD FAILED %s@%s %s" % (repo, rev, fname), flush=True)
    return ok
def load(path):
    if path.endswith(".st"):
        from safetensors.torch import load_file; return load_file(path)
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True); return sd.get("state_dict", sd)
def run(label, a, b, cast16=False, heavy=True):
    if left() < 600: print("  time budget reached before", label); return
    try:
        if fetch(*a) and fetch(*b): measure(label, load(a[3]), load(b[3]), cast16, heavy)
    except Exception as e: print("  %s failed: %r" % (label, repr(e)[:200]), flush=True)
    for p in (a[3], b[3]):
        if os.path.exists(p): os.remove(p)

print("machine:", subprocess.run("lscpu | grep -m1 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip(), flush=True)
print("\n######## checkpoint against the previous checkpoint (pairs of ULPack Table 2) ########", flush=True)
run("Pythia-70m 100k -> 101k (as float16)", ("EleutherAI/pythia-70m", "step101000", "model.safetensors", "p101.st"), ("EleutherAI/pythia-70m", "step100000", "model.safetensors", "p100.st"), cast16=True)
run("MultiBERTs 80k -> 100k", ("google/multiberts-seed_0-step_100k", "main", "pytorch_model.bin", "mb100.bin"), ("google/multiberts-seed_0-step_80k", "main", "pytorch_model.bin", "mb80.bin"))
print("\n######## fine-tunes against their base (as served, bfloat16) ########", flush=True)
for repo in ("trantam31/smollm2-360m-e2-pilot-lr1e-5", "ShadyAdham0/smol-sft-test", "HuggingFaceTB/SmolLM2-360M-Instruct"):
    run(repo, (repo, "main", "model.safetensors", "ft.st"), ("HuggingFaceTB/SmolLM2-360M", "main", "model.safetensors", "base.st"), heavy=False)
print("\n######## larger checkpoint pairs (no zstd-19 / xz: too slow) ########", flush=True)
run("Amber ckpt_100 -> ckpt_101, shard 2", ("LLM360/Amber", "ckpt_101", "pytorch_model-00002-of-00002.bin", "a101.bin"), ("LLM360/Amber", "ckpt_100", "pytorch_model-00002-of-00002.bin", "a100.bin"), heavy=False)
print("\n######## weights alone, float32 (no reference) ########", flush=True)
def alone(label, spec):
    if left() < 600: print("  time budget reached before", label); return
    try:
        if not fetch(*spec): return
        sd = load(spec[3]); a = Acc(); zc = zstandard.ZstdCompressor(level=3)
        for k, v in sd.items():
            if not torch.is_tensor(v) or v.dtype != torch.float32 or v.numel() == 0: continue
            x = np.ascontiguousarray(v.numpy().reshape(-1)).view(np.uint32); a.raw += x.nbytes
            for tag, L in LIBS.items():
                for lv in (0, 1):
                    b, te, td = ours(L, x, None, 32, lv); a.add("%s%d" % (tag, lv), b)
            if ZipNN is not None:
                z = ZipNN(bytearray_dtype="float32", threads=1); a.add("zipnn", len(z.compress(bytearray(x.tobytes()))))
            a.add("zstd3", len(zc.compress(x.tobytes())))
        f = lambda k: ("%.4f" % (a.b[k] / a.raw)) if k in a.b else "-"
        print("  %s (%.0f MB): ours compact A %s B %s C %s D %s | fast A %s B %s C %s D %s | ZipNN %s | zstd-3 %s" % (label, a.raw / 1e6, f("A1"), f("B1"), f("C1"), f("D1"), f("A0"), f("B0"), f("C0"), f("D0"), f("zipnn"), f("zstd3")), flush=True)
    except Exception as e: print("  %s failed: %r" % (label, repr(e)[:200]), flush=True)
    if os.path.exists(spec[3]): os.remove(spec[3])
def toy_training():
    if left() < 900: print("  time budget reached before the training case"); return
    torch.manual_seed(0)
    emb = torch.nn.Embedding(50000, 256); body = torch.nn.Sequential(torch.nn.Linear(256, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 256)); head = torch.nn.Linear(256, 2000)
    with torch.no_grad(): emb.weight.copy_(emb.weight.to(torch.bfloat16).float())      # starts as 16-bit numbers, as when a bf16 model is trained in fp32
    ps = list(emb.parameters()) + list(body.parameters()) + list(head.parameters()); opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.1)
    snaps = {}
    for step in range(1, 301):
        tok = torch.randint(0, 2000, (32, 16))                                           # only 2000 of the 50000 rows ever get a gradient
        loss = torch.nn.functional.cross_entropy(head(body(emb(tok))).reshape(-1, 2000), torch.randint(0, 2000, (32 * 16,)))
        loss.backward(); opt.step(); opt.zero_grad()
        if step in (200, 300):
            snaps[step] = {"w%d" % i: p.detach().clone() for i, p in enumerate(ps)}
            snaps[step].update({"m%d" % i: opt.state[p]["exp_avg"].clone() for i, p in enumerate(ps)}); snaps[step].update({"v%d" % i: opt.state[p]["exp_avg_sq"].clone() for i, p in enumerate(ps)})
    measure("toy AdamW training checkpoint, step 300 against step 200 (weights + m + v, float32; 96% of embedding rows untouched)", snaps[300], snaps[200], heavy=False)
    a = Acc()
    for k, v in snaps[300].items():
        if not k.startswith("w"): continue
        x = np.ascontiguousarray(v.numpy().reshape(-1)).view(np.uint32); a.raw += x.nbytes
        for tag, L in LIBS.items():
            for lv in (0, 1):
                b, te, td = ours(L, x, None, 32, lv); a.add("%s%d" % (tag, lv), b)
        if ZipNN is not None: a.add("zipnn", len(ZipNN(bytearray_dtype="float32", threads=1).compress(bytearray(x.tobytes()))))
    f = lambda k: ("%.4f" % (a.b[k] / a.raw)) if k in a.b else "-"
    print("  same, weights alone at step 300 (no reference): ours compact A %s B %s C %s D %s | fast A %s B %s C %s D %s | ZipNN %s" % (f("A1"), f("B1"), f("C1"), f("D1"), f("A0"), f("B0"), f("C0"), f("D0"), f("zipnn")), flush=True)
toy_training()
alone("SmolLM2-360M-WikiSQL (float32 fine-tune)", ("adiitya0929/SmolLM2-360M-WikiSQL-baseline", "main", "model.safetensors", "w32.st"))
alone("Pythia-70m step 100k, float32", ("EleutherAI/pythia-70m", "step100000", "model.safetensors", "p32.st"))
print("total time %.0f min" % ((time.time() - T0) / 60))
print("ALL DONE")
