"""One GGUF repository: bytes the REAL Xet code stores (xet-core's own uploader writing to a local folder, no Hub, no
token) next to our emulation of it (gear chunks, chunk dedup, BG4-LZ4) on the same files. PREDICTION_xet.md."""
import hashlib, os, shutil, subprocess, sys, time
import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files

REPOS = ["handy-computer/Qwen3-ASR-1.7B-gguf", "prism-ml/Ternary-Bonsai-2-9B-gguf", "turintech/gemma-4-E2B-it-Artemis-GGUF", "peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF",
         "CompendiumLabs/bge-large-en-v1.5-gguf", "HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "openbmb/MiniCPM5-2B-GGUF",
         "ccore/Qwen3.5-4B-3D-Coder", "Serveurperso/OmniVoice-GGUF", "unsloth/Qwen3.5-0.8B-GGUF"]
RUN6 = {"handy-computer/Qwen3-ASR-1.7B-gguf": (14.89, 18.90, 90.17), "prism-ml/Ternary-Bonsai-2-9B-gguf": (12.77, 82.06, 79.00), "turintech/gemma-4-E2B-it-Artemis-GGUF": (10.39, 47.83, 67.48),
        "peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF": (9.54, 45.95, 82.60), "CompendiumLabs/bge-large-en-v1.5-gguf": (2.57, 22.14, 80.62), "HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced": (7.81, 95.29, 98.52),
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF": (13.32, 22.80, 80.57), "openbmb/MiniCPM5-2B-GGUF": (9.28, 46.30, 99.76), "ccore/Qwen3.5-4B-3D-Coder": (7.87, 64.17, 98.51),
        "Serveurperso/OmniVoice-GGUF": (6.40, 38.87, 88.19), "unsloth/Qwen3.5-0.8B-GGUF": (14.08, 12.37, 47.49)}
WORK = os.environ.get("WORK", "/mnt/work"); HERE = os.path.dirname(os.path.abspath(__file__))


def emulation(paths):
    import lz4.frame
    seen = set(); total = 0; nch = 0; uniq = 0
    for p in paths:
        ends = [int(x) for x in subprocess.run([os.path.join(HERE, "gear"), os.path.join(HERE, "gear_table.txt"), p], capture_output=True, text=True).stdout.split()]
        b = np.memmap(p, np.uint8, "r"); a = 0
        for z in ends:
            c = bytes(b[a:z]); a = z; nch += 1; h = hashlib.blake2b(c, digest_size=16).digest()
            if h in seen: total += 8; continue
            seen.add(h); uniq += 1; g = b"".join(c[j::4] for j in range(4)); total += 8 + min(len(c), len(lz4.frame.compress(c)), len(lz4.frame.compress(g)))
        del b
    return total, nch, uniq


def main(k):
    repo = REPOS[k]; DL = os.path.join(WORK, "dl"); shutil.rmtree(DL, ignore_errors=True)
    files = sorted(f for f in list_repo_files(repo) if f.endswith(".gguf") and "/" not in f); t0 = time.time(); paths = [hf_hub_download(repo, f, local_dir=DL) for f in files]
    raw = sum(os.path.getsize(p) for p in paths); g6, ours6, emu6 = RUN6[repo]
    print("%s: %d files, %.2f GB (run 6 saw %.2f GB), downloaded in %.0f s, free disk %.0f GB" % (repo, len(paths), raw / 1e9, g6, time.time() - t0, shutil.disk_usage(WORK).free / 1e9), flush=True)
    t0 = time.time(); eb, nch, uq = emulation(paths); te = time.time() - t0
    print("   emulation: %.2f %% of raw, %d chunks, %d unique, %.0f s (run 6: %.2f %%)" % (100.0 * eb / raw, nch, uq, te, emu6), flush=True)
    env = dict(os.environ, XET_WORK=os.path.join(WORK, "xetw"), XET_GLOB="*.gguf"); t0 = time.time()
    r = subprocess.run(["bash", os.path.join(HERE, "xet_measure.sh"), DL], capture_output=True, text=True, env=env); tx = time.time() - t0
    line = [l for l in r.stdout.splitlines() if l.startswith("XET ")]
    if r.returncode or not line:
        print("   REAL XET FAILED rc %d after %.0f s; last lines of its log:" % (r.returncode, tx)); print("\n".join("      " + l[:230] for l in r.stderr.splitlines()[-40:])); return
    f = dict(x.split("=") for x in line[0].split()[1:]); xb, sb = int(f["xorb_bytes"]), int(f["shard_bytes"])
    print("   real Xet (%s): xorbs %.2f %% of raw, with shards %.2f %%; %s chunks, %s unique; %.0f s incl. build" % (line[0], 100.0 * xb / int(f["raw_bytes"]), 100.0 * (xb + sb) / int(f["raw_bytes"]), f["chunks"], f["unique_chunks"], tx))
    print("XETCMP %s | %.2f GB | ours (run 6) %.2f %% | emulation %.2f %% | real Xet %.2f %% | real - emulation %+.2f points | raw %d emu %d xorb %d shard %d"
          % (repo, raw / 1e9, ours6, 100.0 * eb / raw, 100.0 * (xb + sb) / raw, 100.0 * (xb + sb - eb) / raw, raw, eb, xb, sb), flush=True)
    for l in r.stderr.splitlines()[-6:]: print("      log: " + l[:200])


if __name__ == "__main__":
    main(int(sys.argv[1]))
