"""Where the fast profile's decode time goes, on real data, next to ZipNN in the same job. PREDICTION_phase.md.
usage: phase_job.py      (runner: clang, zipnn; the package source in ./pkg)
Builds research/decode_speed/phase.c twice (as shipped; -DFDL4_NO_VERIFY = without the per-block checksum check) and
times one thread: full decode, decode without the check, the checksum alone, memcpy. ZipNN 0.5.4 on the same arrays,
one call per tensor and one call on the whole buffer, best of 7, both alternated with ours."""
import json, os, struct, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get("WORK", "/mnt/work"); PKG = os.environ.get("PKG", os.path.join(HERE, "pkg")); EXE = ".exe" if os.name == "nt" else ""
SETS = [("gpt2 float32 single", "openai-community/gpt2", "main", None, None, "F32"),
        ("pythia-70m float32 pair", "EleutherAI/pythia-70m", "step101000", "EleutherAI/pythia-70m", "step100000", "F32"),
        ("multiberts float32 pair", None, None, None, None, "F32"),
        ("smollm2 bf16 fine-tune pair", "HuggingFaceTB/SmolLM2-360M-Instruct", "main", "HuggingFaceTB/SmolLM2-360M", "main", "BF16"),
        ("qwen2.5-0.5b bf16 fine-tune pair", "Qwen/Qwen2.5-0.5B-Instruct", "main", "Qwen/Qwen2.5-0.5B", "main", "BF16")]
SETS = [x for x in SETS if not os.environ.get("PH_SETS") or any(w in x[0] for w in os.environ["PH_SETS"].split(","))]


def st(repo, rev, dt):
    p = os.path.join(W, "m.st")
    subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://huggingface.co/%s/resolve/%s/model.safetensors" % (repo, rev)], check=True)
    b = np.fromfile(p, np.uint8); n = int(b[:8].view("<u8")[0]); h = json.loads(bytes(b[8:8 + n])); out = {}
    for k, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
        if k == "__metadata__" or v["dtype"] != dt: continue
        a, e = v["data_offsets"]; out[k] = b[8 + n + a:8 + n + e].copy().view(np.uint32 if dt == "F32" else np.uint16)
    os.remove(p); return out


def bert(rev):
    import torch
    p = os.path.join(W, "b.bin")
    subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://huggingface.co/google/multiberts-seed_0-%s/resolve/main/pytorch_model.bin" % rev], check=True)
    sd = torch.load(p, map_location="cpu", weights_only=True); os.remove(p)
    return {k: v.contiguous().numpy().reshape(-1).view(np.uint32).copy() for k, v in sd.items() if torch.is_tensor(v) and v.dtype == torch.float32}


def zn(xs, refs, dt, whole):
    from zipnn import ZipNN
    zd = "float32" if dt == "F32" else "bfloat16"
    if whole: xs = [np.concatenate(xs)]; refs = [np.concatenate(refs)] if refs else None
    kw = {"delta_compressed_type": "byte"} if refs else {}
    zs = [ZipNN(bytearray_dtype=zd, threads=1, **kw) for _ in xs]
    cs = [z.compress(bytearray(x.tobytes()), **({"delta_second_data": bytearray(refs[i].tobytes())} if refs else {})) for i, (z, x) in enumerate(zip(zs, xs))]
    best = 1e9
    for _ in range(7):
        rin = [bytearray(r.tobytes()) for r in refs] if refs else None; cin = [bytearray(c) for c in cs]
        t = time.perf_counter(); out = [zs[i].decompress(cin[i], **({"delta_second_data": rin[i]} if refs else {})) for i in range(len(xs))]; best = min(best, time.perf_counter() - t)
    assert all(bytes(o) == x.tobytes() for o, x in zip(out, xs))
    return sum(len(c) for c in cs), best


def main():
    cpu = subprocess.run("lscpu | grep -m1 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip()
    builds = [("phase_r1", PKG, ["-DFX_RAWZ=1"]), ("phase_r2", PKG, ["-DFX_RAWZ=2"]), ("phase", PKG, []), ("phase_prof", PKG, ["-DFDL4_PROF"])]
    if os.path.exists(os.path.join(HERE, "base_src.tar.gz")):                  # the decoder as on dev (format-v1 tag), for a same-machine before/after
        os.makedirs(os.path.join(W, "base"), exist_ok=True); subprocess.run(["tar", "-xzf", os.path.join(HERE, "base_src.tar.gz"), "-C", os.path.join(W, "base")], check=True)
        builds.insert(0, ("phase_base", os.path.join(W, "base"), []))
    for tag, src, flags in builds:
        subprocess.run(os.environ.get("CC", "clang").split() + ["-O3", "-ffp-contract=off", "-pthread", '-DFDL4_SRC="%s"' % os.path.join(src, "src_c", "fdl4.c")] + flags + ["-o", os.path.join(W, tag + EXE), os.path.join(HERE, "phase.c")], check=True, cwd=HERE)
    tags = [b[0] for b in builds]; NAMES = {"phase_base": "dev (before)", "phase_sc": "new, AVX2 off (FDL4_NO_FX)", "phase": "new default (FX_RAWZ=3: words and k by shuffles)", "phase_nv": "new, no checksum check", "phase_prof": "new, pass timers", "phase_r1": "raw bits: gathers (FX_RAWZ=1)", "phase_r2": "raw bits: shuffled words, k by gather (FX_RAWZ=2)"}
    print("PH %s | %d cpus" % (cpu, os.cpu_count()), flush=True)
    for name, repo, rev, rrepo, rrev, dt in SETS:
        try:
            if repo is None: tg, rf = bert("step_100k"), bert("step_80k")
            else: tg = st(repo, rev, dt); rf = st(rrepo, rrev, dt) if rrepo else None
            keys = [k for k in tg if rf is None or (k in rf and rf[k].size == tg[k].size)]
            xs = [tg[k] for k in keys]; refs = [rf[k] for k in keys] if rf else None
            X = np.concatenate(xs); X.tofile(os.path.join(W, "t.raw"))
            if refs: np.concatenate(refs).tofile(os.path.join(W, "r.raw"))
            w = "32" if dt == "F32" else "16"; mb = X.nbytes / 1e6
            for tag in tags + [t for t in tags if t not in ("phase_nv", "phase_prof")]:            # before/after twice, alternated
                args = [os.path.join(W, tag + EXE), w, "0", os.path.join(W, "t.raw")] + ([os.path.join(W, "r.raw")] if refs else [])
                out = subprocess.run(args, capture_output=True, text=True).stdout.strip()
                print("PH %s | %.0f MB | %s | %s" % (name, mb, NAMES[tag], out), flush=True)
            for whole in (False, True):
                sz, t = zn(xs, refs, dt, whole)
                print("PH %s | ZipNN %s | %.4f of raw | decode %.0f MB/s" % (name, "one call on the whole buffer" if whole else "one call a tensor", sz / X.nbytes, mb / t), flush=True)
        except Exception as e:
            print("PH %s failed: %r" % (name, repr(e)[:300]), flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
