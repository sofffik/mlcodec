"""Profile 'auto' against fast and compact on real fine-tunes stored against their base (as served, bfloat16), and on
optimizer state against an earlier checkpoint. For each storage speed S: load time = stored bytes / S + measured decode
time (all threads of this machine). 'auto:S' is coded for that S. The question: is auto's load time at most the better of
the two profiles at every S, and how far is it from that best?"""
import json, os, struct, sys, time, subprocess
import numpy as np
import mlcodec
from huggingface_hub import hf_hub_download
NP = os.cpu_count(); SPEEDS = (25, 100, 400, 1600)
def bits16(repo):
    path = hf_hub_download(repo, "model.safetensors")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    mm = np.memmap(path, np.uint8, "r"); out = {}
    for k in h:
        if k == "__metadata__" or h[k]["dtype"] not in ("F32", "F16", "BF16"): continue
        a, b = h[k]["data_offsets"]; x = np.frombuffer(mm[8 + n + a:8 + n + b], {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}[h[k]["dtype"]])
        if h[k]["dtype"] == "F16": x = x.astype(np.float32)
        if x.dtype == np.float32:
            u = x.view(np.uint32).astype(np.uint64); x = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        out[k] = np.ascontiguousarray(x)
    return out
def pair(base, ver):
    ks = [k for k in base if k in ver and ver[k].size == base[k].size]
    return np.concatenate([ver[k] for k in ks]).view(np.float16), np.concatenate([base[k] for k in ks]).view(np.float16)
def dec_time(blob, a, ref):
    best = 1e9
    for _ in range(3):
        t = time.perf_counter(); o = mlcodec.decompress(blob, a.dtype, a.shape, ref=ref); best = min(best, time.perf_counter() - t)
    assert np.asarray(o).tobytes() == a.tobytes(); return best
def run(label, a, ref):
    raw = a.nbytes; res = {}
    for lv in [0, 1] + ["auto:%d" % s for s in SPEEDS]:
        b = mlcodec.compress(a, ref, level=lv); res[lv] = (len(b), dec_time(b, a, ref))
    print("  %s (%.0f MB): fast %.2f%% decode %.0f MB/s | compact %.2f%% decode %.0f MB/s" % (label, raw / 1e6, 100.0 * res[0][0] / raw, raw / 1e6 / res[0][1], 100.0 * res[1][0] / raw, raw / 1e6 / res[1][1]))
    worst = 0.0
    for s in SPEEDS:
        lt = {k: v[0] / (s * 1e6) + v[1] for k, v in res.items()}; au = lt["auto:%d" % s]; best = min(lt[0], lt[1]); worst = max(worst, au / best)
        print("      storage %5d MB/s: load fast %6.3f s, compact %6.3f s, auto %6.3f s (%.2f%%)  -> auto / best of the two %.3f%s" % (
            s, lt[0], lt[1], au, 100.0 * res["auto:%d" % s][0] / raw, au / best, "" if au <= best * 1.02 else "   <-- auto LOSES"))
    return worst
print("machine: %d threads; %s" % (NP, subprocess.run("lscpu | grep -m1 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip()), flush=True)
W = []
base = bits16("HuggingFaceTB/SmolLM2-360M")
for repo in ("trantam31/smollm2-360m-e2-pilot-lr1e-5", "trantam31/smollm2-360m-e2-pilot-lr1e-4", "ShadyAdham0/smol-sft-test", "adiitya0929/SmolLM2-360M-WikiSQL-baseline", "HuggingFaceTB/SmolLM2-360M-Instruct"):
    try: a, r = pair(base, bits16(repo)); W.append(run(repo, a, r))
    except Exception as e: print("  %s FAILED: %r" % (repo, e))
# optimizer state, float32: the second moment of AdamW, 100 steps apart, without prediction (a plain reference)
try:
    import torch
    torch.manual_seed(0); p = torch.nn.Parameter(torch.randn(8_000_000) * 0.02); opt = torch.optim.AdamW([p], lr=1e-4)
    snaps = []
    for step in range(201):
        p.grad = torch.randn_like(p) * 0.01; opt.step()
        if step in (100, 200): snaps.append(opt.state[p]["exp_avg_sq"].numpy().copy())
    W.append(run("AdamW exp_avg_sq, 100 steps apart (float32)", snaps[1], snaps[0]))
    W.append(run("float32 weights alone, no reference", p.detach().numpy().copy(), None))
except Exception as e: print("  optimizer case FAILED: %r" % (e,))
print("worst auto / best-of-two over all cases and speeds: %.3f" % max(W))
print("ALL DONE")
