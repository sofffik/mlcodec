"""GGUF repo mode, C path, on many real repos (PREDICTION_gguf2.md). Repos are picked from the Hub survey
(gguf_survey.json, top 300 by downloads) by rule, not by hand: 2-15 GB of .gguf, >= 3 files, one repo per uploader, in
download order, first N. For each repo, on the SAME files:
  ours  - mlcodec.gguf_repo pack + full rebuild, every file sha256-checked (unpack raises on a mismatch)
  Xet   - emulation of HF's storage: gear CDC chunks (8-128 KiB, Xet's table), identical chunks stored once across
          the repo, each unique chunk min(raw, LZ4, BG4-LZ4) + 8 bytes (as round 57)
  zstd  - the whole repo as one stream, zstd level 9, long-distance matching, 2 GB window (catches repeated tensors
          across files); level 19 on all bytes would take hours
usage: gguf_bench2.py OUT N [extra repo ...]  (extras are added by name on top of the rule)"""
import os, sys, time, json, shutil, subprocess, hashlib
import numpy as np
from huggingface_hub import list_repo_files, hf_hub_download
from mlcodec import gguf_repo as G
OUT = sys.argv[1]; N = int(sys.argv[2]); os.makedirs(OUT, exist_ok=True); RES = os.path.join(OUT, "gguf2_results.txt")
def say(s): print(s, flush=True); open(RES, "a").write(s + "\n")
def disk(): return shutil.disk_usage("/content").free / 1e9
rows = json.load(open("/content/gguf_survey.json"))
pick = []; owners = set()
for r in (sorted(rows, key=lambda r: -(r["downloads"] or 0)) if N else []):
    o = r["id"].split("/")[0]
    if 2e9 <= r["bytes"] <= 15e9 and r["files"] >= 3 and o not in owners:
        pick.append(r); owners.add(o)
    if len(pick) == N: break
for extra in sys.argv[3:]:                                     # named on top of the rule (labelled in the log)
    pick += [r for r in rows if r["id"] == extra]
say("=== %s | %d CPUs | free disk %.0f GB | repos: %s" % (time.strftime("%Y-%m-%d %H:%M"), os.cpu_count(), disk(), ", ".join(r["id"] for r in pick)))

def xet(paths):
    import lz4.frame
    seen = set(); total = 0; nch = 0; uniq = 0
    for p in paths:
        ends = [int(x) for x in subprocess.run(["/content/gear", "/content/gear_table.txt", p], capture_output=True, text=True).stdout.split()]
        b = np.memmap(p, np.uint8, "r"); a = 0
        for z in ends:
            c = bytes(b[a:z]); a = z; nch += 1
            h = hashlib.blake2b(c, digest_size=16).digest()
            if h in seen: total += 8; continue
            seen.add(h); uniq += 1
            g = b"".join(c[j::4] for j in range(4))
            total += 8 + min(len(c), len(lz4.frame.compress(c)), len(lz4.frame.compress(g)))
        del b
    return total, nch, uniq

def zlong(paths):
    import zstandard as zs
    prm = zs.ZstdCompressionParameters.from_level(9, window_log=31, enable_ldm=True, threads=-1)
    out = 0
    cobj = zs.ZstdCompressor(compression_params=prm).compressobj()
    for p in paths:
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 26), b""): out += len(cobj.compress(blk))
    out += len(cobj.flush())
    return out

summary = []
for r in pick:
    repo = r["id"]; DL = "/content/dl"; shutil.rmtree(DL, ignore_errors=True)
    try:
        files = sorted(f for f in list_repo_files(repo) if f.endswith(".gguf") and "/" not in f)
        t0 = time.time(); paths = [hf_hub_download(repo, f, local_dir=DL) for f in files]
        raw = sum(os.path.getsize(p) for p in paths)
        say("--- %s: %d files, %.2f GB (downloaded in %.0f s; group %s, F16 %s, release %s)" % (repo, len(paths), raw / 1e9, time.time() - t0, r["group"], r["f16"], r["release"]))
        box = "/content/repo.fdlg"; rb = "/content/rebuilt"; shutil.rmtree(rb, ignore_errors=True)
        t0 = time.time(); res = G.pack(paths, box, log=lambda s: say("   " + s)); tp = time.time() - t0
        t0 = time.time(); G.unpack(box, rb, log=lambda s: say("   " + s)); tu = time.time() - t0
        ours = res["total_out"]; shutil.rmtree(rb, ignore_errors=True); os.remove(box)
        t0 = time.time(); xb, nch, uq = xet(paths); tx = time.time() - t0
        t0 = time.time(); zb = zlong(paths); tz = time.time() - t0
        line = "   TOTAL %s: %.2f GB | ours %.2f %% (pack %.0f MB/s, rebuild %.0f MB/s, every file EXACT) | Xet emulation %.2f %% (%d chunks, %d unique, %.0f s) | zstd-9 long 2 GB window %.2f %% (%.0f s)" % (
            repo, raw / 1e9, 100.0 * ours / raw, raw / 1e6 / tp, raw / 1e6 / tu, 100.0 * xb / raw, nch, uq, tx, 100.0 * zb / raw, tz)
        say(line); summary.append((repo, raw, ours, xb, zb, raw / 1e6 / tp, raw / 1e6 / tu, r["group"]))
    except Exception as e:
        import traceback; say("   FAILED %s: %r" % (repo, e)); say(traceback.format_exc()[-1500:])
    shutil.rmtree(DL, ignore_errors=True)
say("=== SUMMARY (%% of repo bytes; measured) repo | GB | ours | Xet emulation | zstd-9 long | pack / rebuild MB/s | survey group")
for repo, raw, o, x, z, sp, su, g in summary:
    say("  %-55s %6.2f GB | %6.2f %% | %6.2f %% | %6.2f %% | %4.0f / %4.0f | %s" % (repo, raw / 1e9, 100.0 * o / raw, 100.0 * x / raw, 100.0 * z / raw, sp, su, g))
if summary:
    tr = sum(s[1] for s in summary)
    say("  ALL %d repos %.1f GB: ours %.2f %% | Xet %.2f %% | zstd long %.2f %%" % (len(summary), tr / 1e9, 100.0 * sum(s[2] for s in summary) / tr, 100.0 * sum(s[3] for s in summary) / tr, 100.0 * sum(s[4] for s in summary) / tr))
say("GGUF2 DONE")
