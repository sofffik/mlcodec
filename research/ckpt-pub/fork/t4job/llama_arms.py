"""Arms 1-3: llama.cpp (built from source with CUDA on this machine) on Qwen2.5-7B: F16, Q8_0, Q4_K_M.
For each GPU cap (6 / 8 GB) the largest -ngl whose CUDA buffers (model + KV + compute, as llama.cpp reports them) fit
the cap, context 640 = prompt 512 + 128 generated. Speeds by llama-bench: prefill pp512, generation tg128 at depth 512
(after a 512-token prompt), 3 repetitions. Perplexity by llama-perplexity on WikiText-2 test, -c 512, CHUNKS chunks.
usage: llama_arms.py <out dir> <hf model dir> <wiki.test.raw>   (SMOKE=1: small caps, 8 chunks)"""
import os, re, subprocess, sys, json, time
W, MDIR, WIKI = sys.argv[1:4]; SMOKE = os.environ.get("SMOKE") == "1"; os.makedirs(W, exist_ok=True)
B = "/content/llama.cpp/build/bin"; OUT = os.path.join(W, "llama_results.txt")
CAPS = [float(x) for x in os.environ.get("CAPS", "0.5,0.7" if SMOKE else "6,8").split(",")]; CHUNKS = int(os.environ.get("CHUNKS", "8" if SMOKE else "200"))
def say(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
def run(cmd, timeout=7200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout); return r.returncode, r.stdout + r.stderr
say("=== %s llama.cpp %s" % (time.strftime("%Y-%m-%d %H:%M"), run("cd /content/llama.cpp && git rev-parse --short HEAD")[1].strip()))
f16 = "/content/gguf/m-f16.gguf"; os.makedirs("/content/gguf", exist_ok=True)
if not os.path.exists(f16):
    rc, o = run("python /content/llama.cpp/convert_hf_to_gguf.py %s --outtype f16 --outfile %s" % (MDIR, f16)); say("convert rc %d %s" % (rc, o.strip().splitlines()[-1][:160] if o.strip() else ""))
MODELS = [("F16", f16)]
for q in ("Q8_0", "Q4_K_M"):
    p = "/content/gguf/m-%s.gguf" % q
    if not os.path.exists(p): rc, o = run("%s/llama-quantize %s %s %s 8" % (B, f16, p, q)); say("quantize %s rc %d" % (q, rc))
    MODELS.append((q, p))
for name, p in MODELS: say("  %s: %.2f GB file" % (name, os.path.getsize(p) / 1e9))
NL = json.load(open(os.path.join(MDIR, "config.json")))["num_hidden_layers"]
def buffers(m, ngl):
    rc, o = run("%s/llama-perplexity -m %s -f %s -c 640 -b 640 -ub 512 --chunks 1 -ngl %d -lv 4" % (B, m, WIKI, ngl), timeout=1800)
    o = o[o.rfind("load_tensors: offloaded"):]        # the real load (an earlier dry 'fit' pass reports 0.00 MiB buffers)
    tot = sum(float(x) for x in re.findall(r"CUDA0 [A-Za-z_ ]*buffer size\s*=\s*([\d.]+) MiB", o))
    if "load_tensors: offloaded" not in o or tot == 0: raise RuntimeError("no CUDA0 buffer lines for -ngl %d: %s" % (ngl, o[-400:]))
    return tot * 2 ** 20 / 1e9, o
def best_ngl(m, cap):
    lo, hi, best = 0, NL + 1, (0, None)
    while lo <= hi:
        mid = (lo + hi) // 2; gb, _ = buffers(m, mid)
        if gb <= cap: best = (mid, gb); lo = mid + 1
        else: hi = mid - 1
    return best
res = {"rows": []}; PPL = {}
for name, m in MODELS:
    for cap in CAPS:
        ngl, gb = best_ngl(m, cap)
        rc, o = run("%s/llama-bench -m %s -ngl %d -p 512 -n 0 -r 3 -o json" % (B, m, ngl))
        try: pp = json.loads(o[o.index("["):o.rindex("]") + 1])[0]["avg_ts"]
        except Exception: pp = None; say("bench pp failed: %s" % o[-300:])
        rc, o = run("%s/llama-bench -m %s -ngl %d -p 0 -n 128 -d 512 -r 3 -o json" % (B, m, ngl)); depth = 512
        if rc != 0: rc, o = run("%s/llama-bench -m %s -ngl %d -p 0 -n 128 -r 3 -o json" % (B, m, ngl)); depth = 0
        try: tg = json.loads(o[o.index("["):o.rindex("]") + 1])[0]["avg_ts"]
        except Exception: tg = None; say("bench tg failed: %s" % o[-300:])
        if name not in PPL:
            rc, o = run("%s/llama-perplexity -m %s -f %s -c 512 --chunks %d -ngl %d" % (B, m, WIKI, CHUNKS, ngl))
            mm = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", o); PPL[name] = (float(mm.group(1)), float(mm.group(2))) if mm else None
            if not mm: say("perplexity failed: %s" % o[-300:])
        say("llama.cpp %-7s cap %.1f GB: -ngl %d/%d (CUDA buffers %.2f GB), prefill %s tok/s, generation %s tok/s (depth %d), perplexity %s" % (
            name, cap, ngl, NL + 1, gb, "%.1f" % pp if pp else "-", "%.2f" % tg if tg else "-", depth, "%.4f +/- %.4f" % PPL[name] if PPL[name] else "-"))
        res["rows"].append({"arm": name, "cap_gb": cap, "ngl": ngl, "cuda_gb": gb, "prefill_tps": pp, "gen_tps": tg, "depth": depth, "ppl": PPL[name]})
        json.dump(res, open(os.path.join(W, "llama_result.json"), "w"), indent=1)
say("LLAMA DONE")
