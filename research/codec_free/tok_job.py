"""Where her BlockLZ (LITERAL / COPY parse) would apply in the codec: REAL token-id streams, where lzma finds repeats and
our integer coder (no memory of earlier values) was never measured. Real text tokenised with two real tokenizers.
Columns: our coder as it is, lzma, zstd, pcodec, and a COPY front end in front of our coder (a greedy parse in Python:
literals, match lengths, match distances and the flags each go through our coder; the sum of the four coded streams is
reported - a parser prototype, no container, no decoder yet). PREDICTION_tok_layout.md."""
import glob, lzma, os, sys, sysconfig, time
import numpy as np, zstandard
import mlcodec.ints as ints
from pcodec import standalone, ChunkConfig
from tokenizers import Tokenizer


def corpus(kind, cap):
    out = []; n = 0
    pats = [os.path.join(sysconfig.get_paths()["stdlib"], "**", "*.py")] if kind == "code" else ["/usr/share/doc/**/*", "/usr/share/common-licenses/*", "/usr/share/perl5/**/*.pod", "/usr/share/man/man1/*"]
    for pat in pats:
        for f in sorted(glob.glob(pat, recursive=True)):
            if n >= cap or not os.path.isfile(f): continue
            try:
                b = open(f, "rb").read()
                if f.endswith(".gz"):
                    import gzip; b = gzip.decompress(b)
                s = b.decode("utf-8")
            except Exception: continue
            if len(s) > 200: out.append(s); n += len(s)
    return out, n


def parse(ids, minlen=3, window=1 << 20):
    """greedy longest match on token ids -> literals, lengths, distances, flags"""
    a = ids.tolist(); n = len(a); last = {}; lit = []; lens = []; dist = []; flag = []; i = 0
    while i < n:
        best = 0; bd = 0
        if i + minlen <= n:
            key = (a[i], a[i + 1], a[i + 2]); j = last.get(key, -1)
            if j >= 0 and i - j <= window:
                k = 3
                while i + k < n and a[j + k] == a[i + k] and k < 4096: k += 1
                best, bd = k, i - j
            last[key] = i
        if best >= minlen:
            flag.append(1); lens.append(best - minlen); dist.append(bd)
            for q in range(i + 1, min(i + best, n - 2)): last[(a[q], a[q + 1], a[q + 2])] = q
            i += best
        else:
            flag.append(0); lit.append(a[i]); i += 1
    return np.array(lit, np.int32), np.array(lens, np.int32), np.array(dist, np.int32), np.array(flag, np.uint8)


def main():
    print("REAL TOKEN IDS, bits per token (int32 array = 32)")
    for tname in ("gpt2", "Qwen/Qwen2.5-0.5B"):
        tok = Tokenizer.from_pretrained(tname)
        for kind in ("code", "docs"):
            texts, nch = corpus(kind, 12_000_000)
            if nch < 500_000: print("  %s / %s: only %d characters of text on this machine, skipped" % (tname, kind, nch)); continue
            ids = np.array([t for e in tok.encode_batch(texts) for t in e.ids], np.int32)[:3_000_000]; n = ids.size; raw = ids.tobytes()
            t0 = time.time(); ours = ints.encode(ids, stride=0); to = time.time() - t0
            t0 = time.time(); lit, lens, dist, flag = parse(ids); tp = time.time() - t0
            cp = [len(ints.encode(x, stride=0)) for x in (lit, lens, dist, flag)]
            row = {"ours as it is": 8 * len(ours) / n, "ours + COPY front end (prototype)": 8 * sum(cp) / n, "lzma -6": 8 * len(lzma.compress(raw, preset=6)) / n, "xz -9e": 8 * len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)) / n,
                   "zstd -19": 8 * len(zstandard.ZstdCompressor(level=19).compress(raw)) / n, "pcodec": 8 * len(standalone.simple_compress(ids, ChunkConfig(compression_level=8))) / n}
            print("  %-18s %-5s %d tokens from %.1f M characters | %s" % (tname, kind, n, nch / 1e6, " | ".join("%s %.2f" % kv for kv in row.items())), flush=True)
            print("       parse: %d literals, %d matches (mean length %.1f tokens, %.1f %% of the tokens are inside a match), streams literals / lengths / distances / flags = %.2f / %.2f / %.2f / %.2f bits a token, parser %.0f s"
                  % (lit.size, lens.size, float(lens.mean() + 3) if lens.size else 0, 100.0 * (n - lit.size) / n, 8 * cp[0] / n, 8 * cp[1] / n, 8 * cp[2] / n, 8 * cp[3] / n, tp), flush=True)
    print("TOK DONE", flush=True)


if __name__ == "__main__":
    main()
