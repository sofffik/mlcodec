"""Token ids: what xz -9e finds that our copy mode does not (prediction T1 in PREDICTIONS.md, written before the run).

For each of the four token streams of docs/RESULTS.md section 6 (GPT-2 and Qwen2.5 tokenisers, Python code and
system docs, 3 M tokens, int32): our package's stream split into its parts (literal values, literal runs, match
lengths, match distances), and xz's LZMA stream at -9e split the same way by lzma_cost (an LZMA decoder that adds up
-log2 p of every decoded bit by what the bit codes; written by OpenCode from SPEC in this folder, reviewed and its
own test run before use). All figures in bits a token. Every stream is decoded and compared.
usage: tok_xz_job.py [lzma_cost binary]
"""
import glob, lzma, os, struct, subprocess, sys, sysconfig, tempfile, time
import numpy as np
import mlcodec.ints as ints

SMOKE = os.environ.get("INTS_SMOKE") == "1"
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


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


def streams():
    if SMOKE:
        r = np.random.default_rng(8); phrases = [r.zipf(1.3, int(r.integers(3, 30))) % 50257 for _ in range(400)]
        yield "synthetic phrases", np.concatenate([phrases[int(i)] for i in r.zipf(1.2, 20000) % 400]).astype(np.int32)
        return
    from tokenizers import Tokenizer
    for tname in ("gpt2", "Qwen/Qwen2.5-0.5B"):
        tok = Tokenizer.from_pretrained(tname)
        for kind in ("code", "docs"):
            texts, nch = corpus(kind, 12_000_000)
            yield "%s %s" % (tname, kind), np.array([t for e in tok.encode_batch(texts) for t in e.ids], np.int32)[:3_000_000]


def ours_parts(blob):
    """bits of each part of our container, summed over pieces"""
    b = memoryview(blob); n, piece, k = struct.unpack("<QQI", b[4:24]); lens = struct.unpack("<%dQ" % k, b[24:24 + 8 * k]); off = 24 + 8 * k
    parts = {"literals": 0, "literal runs": 0, "match lengths": 0, "match distances": 0, "pieces without copies": 0, "container": 24 + 8 * k}
    nl = nm = 0
    for ln in lens:
        kind = bytes(b[off:off + 4])
        if kind in (b"FDLZ", b"FDLY"):
            a, m, crc, l0, l1, l2, l3 = struct.unpack("<IIIIIII", b[off + 4:off + 32])
            parts["literals"] += l0; parts["literal runs"] += l1; parts["match lengths"] += l2; parts["match distances"] += l3; parts["container"] += 32; nl += a; nm += m
        else:
            parts["pieces without copies"] += ln
        off += ln
    return parts, nl, nm


def main():
    tool = sys.argv[1] if len(sys.argv) > 1 else "./lzma_cost"
    for name, ids in streams():
        n = ids.size; raw = ids.tobytes()
        for c in (1024, 4096):                       # deeper searches for repeats (copy=...): size and encode speed
            t = time.perf_counter(); bc = ints.encode(ids, stride=0, copy=c); tc = time.perf_counter() - t
            t = time.perf_counter(); back = ints.decode(bc, ids.dtype, ids.shape, threads=1); tcd = time.perf_counter() - t
            assert back.tobytes() == raw
            say("DEPTH | %s | ours with copy=%d: %.3f bits a token (encode %.1f MB/s all threads, decode %.0f MB/s one thread)" % (name, c, 8.0 * len(bc) / n, 4 * n / tc / 1e6, 4 * n / tcd / 1e6))
        t = time.perf_counter(); blob = ints.encode(ids, stride=0); te = time.perf_counter() - t
        t = time.perf_counter(); back = ints.decode(blob, ids.dtype, ids.shape, threads=1); td = time.perf_counter() - t
        assert back.tobytes() == raw
        parts, nl, nm = ours_parts(blob)
        t = time.perf_counter(); xz = lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME); txe = time.perf_counter() - t
        t = time.perf_counter(); assert lzma.decompress(xz) == raw; txd = time.perf_counter() - t
        say("TOK | %s | %d tokens | ours %.3f bits a token (encode %.1f MB/s all threads, decode %.0f MB/s one thread) | xz -9e %.3f (encode %.1f, decode %.0f MB/s)"
            % (name, n, 8.0 * len(blob) / n, 4 * n / te / 1e6, 4 * n / td / 1e6, 8.0 * len(xz) / n, 4 * n / txe / 1e6, 4 * n / txd / 1e6))
        say("OURS | %s | %s | %d literal tokens, %d matches (%.1f %% of tokens inside a match)" % (name, " | ".join("%s %.3f" % (k, 8.0 * v / n) for k, v in parts.items()), nl, nm, 100.0 * (n - nl) / n))
        for label, filt in (("xz -9e (lc3 lp0 pb2)", [{"id": lzma.FILTER_LZMA1, "preset": 9 | lzma.PRESET_EXTREME}]),
                            ("lzma -9e lc0 lp2 pb2 (4-byte aligned)", [{"id": lzma.FILTER_LZMA1, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 2, "pb": 2}])):
            al = lzma.compress(raw, format=lzma.FORMAT_ALONE, filters=filt)
            with tempfile.TemporaryDirectory() as d:
                fa, fo = os.path.join(d, "a.lzma"), os.path.join(d, "o.bin"); open(fa, "wb").write(al); open(fo, "wb").write(raw)
                r = subprocess.run([tool, fa, fo, "4"], capture_output=True, text=True)
            lines = r.stdout.splitlines()
            if r.returncode or not lines or not lines[0].startswith("DECODE OK"):
                say("XZ | %s | %s | lzma_cost failed: %s %s" % (name, label, r.returncode, (r.stdout + r.stderr)[:200])); continue
            cost = {l.split()[1]: float(l.split()[2]) for l in lines if l.startswith("COST ")}
            cnt = {l.split()[1]: (int(l.split()[2]), int(l.split()[3])) for l in lines if l.startswith("COUNT ")}
            copy = [l.split()[1:] for l in lines if l.startswith("COPY ")]
            lit_b = cost["lit"] + cost["lit_matched"]; match_b = sum(cost[c] for c in ("is_rep", "rep_sel", "len", "rep_len", "dist_slot", "dist_extra", "dist_align"))
            say("XZ | %s | %s | %.3f bits a token: literal bytes %.3f (plain %.3f, after a match %.3f) | is_match flags %.3f | matches %.3f (rep choice %.3f, lengths %.3f, repeat lengths %.3f, distances %.3f)"
                % (name, label, 8.0 * len(al) / n, lit_b / n, cost["lit"] / n, cost["lit_matched"] / n, cost["is_match"] / n, match_b / n,
                   (cost["is_rep"] + cost["rep_sel"]) / n, cost["len"] / n, cost["rep_len"] / n, (cost["dist_slot"] + cost["dist_extra"] + cost["dist_align"]) / n))
            say("XZ COUNT | %s | %s | %s" % (name, label, " | ".join("%s %d packets %d bytes" % (k, p, b) for k, (p, b) in cnt.items())))
            say("XZ COPY | %s | %s | %s" % (name, label, " | ".join("%s/%s %s packets %s bytes %.3f bits a token" % (a, c, p, b, float(x) / n) for a, c, p, b, x in copy if int(p))))
            say("XZ LITPOS | %s | %s | %s" % (name, label, " | ".join("byte %s: %s literals %.3f bits a token" % (l.split()[1], l.split()[2], float(l.split()[3]) / n) for l in lines if l.startswith("LITPOS "))))
        say()
    with open("ints_results_tokxz.txt", "w") as f:
        f.write("\n".join(OUT) + "\n")
    print("JOB DONE", flush=True)


if __name__ == "__main__":
    main()
