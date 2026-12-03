"""TensorDex (SOSP 2026, github.com/ds2-lab/TensorDex) and mlcodec on the same fine-tune / base pairs, one pair at a time.
PREDICTION_fmdelta.md. usage: td_job.py           (free runner; run_codec.sh installs TensorDex from its repository)

TensorDex is a hub store, not a pair coder: models are ingested, `compress --auto-all` picks a base per tensor and
recodes. To get a figure per pair, each pair gets a hub of its own (a fresh HOME): the base is ingested and compressed
alone, then the fine-tune is ingested and the hub compressed again; the fine-tune's cost is the growth of the hub.
The hub directory is listed after every step so the accounting can be checked from this file. mlcodec codes the same
fine-tune file against the same base file (mlcodec.st.compress_file) and both tools' outputs are restored and hashed."""
import hashlib, os, re, shutil, subprocess, sys, time

W = os.environ.get("WORK", "/mnt/work")
ANSI = re.compile(chr(27) + r"\[[0-9;]*m")
PAIRS = [("HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-360M"),          # the pair of round 51 (figure derived from its console: about 74 %)
         ("trantam31/smollm2-360m-e2-pilot-lr1e-5", "HuggingFaceTB/SmolLM2-360M"),
         ("ShadyAdham0/smol-sft-test", "HuggingFaceTB/SmolLM2-360M"),
         ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B")]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def du(d):
    tot = 0; tops = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            if os.path.islink(p): continue
            s = os.path.getsize(p); tot += s; rel = os.path.relpath(p, d).split(os.sep); key = "/".join(rel[:3]) if len(rel) > 3 else "/".join(rel[:-1]) or "."
            tops[key] = tops.get(key, 0) + s
    return tot, tops


def td(env, *args, timeout=3000):
    t0 = time.time()
    try: p = subprocess.run(["tensordex"] + list(args), capture_output=True, text=True, env=env, timeout=timeout); out = p.stdout + p.stderr; rc = p.returncode
    except subprocess.TimeoutExpired: out = "timeout"; rc = -1
    except OSError as e: out = "tensordex could not be started: %r" % (e,); rc = -2
    out = ANSI.sub("", out)
    return rc, time.time() - t0, [l for l in out.splitlines() if l.strip()]


def show(label, home):
    tot, tops = du(home); big = sorted(tops.items(), key=lambda kv: -kv[1])[:6]
    print("    %-34s home %.1f MB | %s" % (label, tot / 1e6, "; ".join("%s %.1f MB" % (k, v / 1e6) for k, v in big)), flush=True)
    return tot


def fetch(repo):
    p = os.path.join(W, repo.replace("/", "__") + ".safetensors")
    if not os.path.exists(p):
        if subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://huggingface.co/%s/resolve/main/model.safetensors" % repo]).returncode: return None
    return p


def pair(i, ft, base):
    from mlcodec import st
    pf, pb = fetch(ft), fetch(base)
    if not pf or not pb: print("== %s: download failed" % ft); return
    raw = os.path.getsize(pf); print("\n== %s against %s | fine-tune file %.1f MB, base file %.1f MB" % (ft, base, raw / 1e6, os.path.getsize(pb) / 1e6), flush=True)
    # mlcodec, both profiles
    for level, name in ((1, "compact"), (0, "fast")):
        out = os.path.join(W, "ours.fdlt"); back = os.path.join(W, "ours_back.safetensors")
        t0 = time.time(); st.compress_file(pf, out, base=pb, level=level); te = time.time() - t0; nb = os.path.getsize(out)
        t0 = time.time(); st.decompress_file(out, back, base=pb); tdec = time.time() - t0; ok = sha(back) == sha(pf); os.remove(out); os.remove(back)
        print("  TD pair %d mlcodec %s: %.2f %% of the fine-tune file (%.1f MB) | encode %.0f MB/s, decode %.0f MB/s, %d threads | restored file sha256-identical: %s"
              % (i, name, 100.0 * nb / raw, nb / 1e6, raw / 1e6 / te, raw / 1e6 / tdec, os.cpu_count(), ok), flush=True)
    # TensorDex, a hub of its own
    home = os.path.join(W, "td_home_%d" % i); shutil.rmtree(home, ignore_errors=True); os.makedirs(home)
    env = dict(os.environ, HOME=home, XDG_CACHE_HOME=os.path.join(home, ".cache"), XDG_DATA_HOME=os.path.join(home, ".local", "share"), HF_HOME=os.path.join(home, "hf"))
    rc, t, o = td(env, "download", base); print("    download base: exit %d, %.0f s | %s" % (rc, t, (o[-1] if o else "")[:160])); show("after ingesting the base", home)
    rc, t, o = td(env, "compress", "--auto-all"); print("    compress (base alone): exit %d, %.0f s | %s" % (rc, t, " | ".join(l[:120] for l in o[-2:]))); b0 = show("base alone, compressed", home)
    hf0 = du(os.path.join(home, "hf"))[0] if os.path.isdir(os.path.join(home, "hf")) else 0
    rc, t, o = td(env, "download", ft); print("    download fine-tune: exit %d, %.0f s | %s" % (rc, t, (o[-1] if o else "")[:160])); b1 = show("after ingesting the fine-tune", home)
    rc, tc, o = td(env, "compress", "--auto-all"); print("    compress (both): exit %d, %.0f s | %s" % (rc, tc, " | ".join(l[:120] for l in o[-3:]))); b2 = show("both, compressed", home)
    hf1 = du(os.path.join(home, "hf"))[0] if os.path.isdir(os.path.join(home, "hf")) else 0
    rc, t, o = td(env, "info", ft); print("    info: " + " | ".join(" ".join(l.split()) for l in o[:14])[:600])
    rc, t, o = td(env, "stats"); print("    stats: " + " | ".join(" ".join(l.split()) for l in o[:14])[:600])
    outd = os.path.join(W, "td_out_%d" % i); shutil.rmtree(outd, ignore_errors=True)
    rc, tp, o = td(env, "pull", ft, "-o", outd, "--verify"); got = [os.path.join(r, f) for r, _, fs in os.walk(outd) for f in fs if f.endswith(".safetensors")]
    same = [sha(g) == sha(pf) for g in got]
    print("    pull --verify: exit %d, %.0f s | %s | restored safetensors files %d, sha256-identical to the original %s" % (rc, tp, (o[-1] if o else "")[:140], len(got), same), flush=True)
    grow = (b2 - hf1) - (b0 - hf0)                                    # growth of the hub without the download cache
    print("  TD pair %d TensorDex: the hub grew by %.1f MB for the fine-tune = %.2f %% of its file (ingested raw it grew by %.1f MB) | compress %.0f s = %.0f MB/s, pull + verify %.0f s = %.0f MB/s"
          % (i, grow / 1e6, 100.0 * grow / raw, ((b1 - hf1) - (b0 - hf0)) / 1e6, tc, raw / 1e6 / max(tc, 1e-9), tp, raw / 1e6 / max(tp, 1e-9)), flush=True)
    shutil.rmtree(home, ignore_errors=True); shutil.rmtree(outd, ignore_errors=True); os.remove(pf)
    if base not in [b for _, b in PAIRS[i + 1:]]: os.remove(pb)


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pkg"))
    rc, t, o = td(dict(os.environ), "--help"); print("tensordex --help: exit %d | commands: %s" % (rc, " ".join(l.split()[1] for l in o if l.startswith("│ ") and len(l.split()) > 2)[:300]), flush=True)
    for i, (ft, base) in enumerate(PAIRS):
        try: pair(i, ft, base)
        except Exception as e: print("  pair %d failed: %r" % (i, repr(e)[:300]), flush=True)
    print("ALL DONE")
