"""Why ZipNN decodes faster in research/finish/results/zn_result_job0.txt than in the records (round 12: our decode
1.2-1.9x ZipNN's on float32; today 0.4-0.6x). Same ZipNN 0.5.4 both times. The two methods differ: round 12 coded the
whole checkpoint as ONE buffer and took the best of three with ZipNN's input copies subtracted; zn_job.py codes one
call per tensor, best of three, buffers built outside the clock. This job times both methods on the same data and
the same machine. usage: zmeth_job.py   (runner; zipnn installed)"""
import json, os, struct, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "pkg"))
import mlcodec
from zipnn import ZipNN
W = os.environ.get("WORK", "/mnt/work")


def st(repo, rev="main"):
    p = os.path.join(W, repo.replace("/", "_") + ".st")
    subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://huggingface.co/%s/resolve/%s/model.safetensors" % (repo, rev)], check=True)
    b = np.fromfile(p, np.uint8); n = int(b[:8].view("<u8")[0]); h = json.loads(bytes(b[8:8 + n])); out = {}
    for k, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
        if k == "__metadata__" or v["dtype"] != "F32": continue
        a, e = v["data_offsets"]; out[k] = b[8 + n + a:8 + n + e].copy().view(np.float32)
    os.remove(p); return out


def best(f, n=3):
    b = 1e9; r = None
    for _ in range(n):
        t = time.perf_counter(); r = f(); b = min(b, time.perf_counter() - t)
    return r, b


def zn_whole(x, ref, th):
    tb = x.tobytes(); rb = ref.tobytes() if ref is not None else None
    if ref is None:
        z = ZipNN(bytearray_dtype="float32", threads=th); c, te = best(lambda: z.compress(bytearray(tb))); d, td = best(lambda: z.decompress(c))
        _, tc = best(lambda: bytearray(tb)); te -= tc
    else:
        z = ZipNN(bytearray_dtype="float32", threads=th, delta_compressed_type="byte")
        c, te = best(lambda: z.compress(bytearray(tb), delta_second_data=bytearray(rb))); d, td = best(lambda: z.decompress(c, delta_second_data=bytearray(rb)))
        _, tc = best(lambda: (bytearray(tb), bytearray(rb))); te -= tc; _, tc1 = best(lambda: bytearray(rb)); td -= tc1
    assert bytes(d) == tb
    return len(c), te, td


def zn_tensors(xs, refs, th):
    tbs = [x.tobytes() for x in xs]; rbs = [r.tobytes() for r in refs] if refs else None
    kw = (lambda i, r: {"delta_second_data": r[i]}) if refs else (lambda i, r: {})
    zs = [ZipNN(bytearray_dtype="float32", threads=th, **({"delta_compressed_type": "byte"} if refs else {})) for _ in xs]
    te = td = 1e9; cs = None
    for _ in range(3):
        ins = [bytearray(b) for b in tbs]; rin = [bytearray(b) for b in rbs] if refs else None
        t = time.perf_counter(); out = [zs[i].compress(ins[i], **kw(i, rin)) for i in range(len(xs))]; dt = time.perf_counter() - t
        if dt < te: te = dt; cs = [bytes(c) for c in out]
    for _ in range(3):
        cin = [bytearray(c) for c in cs]; rin = [bytearray(b) for b in rbs] if refs else None
        t = time.perf_counter(); out = [zs[i].decompress(cin[i], **kw(i, rin)) for i in range(len(xs))]; dt = time.perf_counter() - t; td = min(td, dt)
    assert all(bytes(o) == tbs[i] for i, o in enumerate(out))
    return sum(len(c) for c in cs), te, td


def ours_whole(x, ref, th, lv):
    c, te = best(lambda: mlcodec.compress(x, ref, threads=th, level=lv)); d, td = best(lambda: mlcodec.decompress(c, "float32", x.shape, ref=ref, threads=th))
    assert np.asarray(d).tobytes() == x.tobytes(); return len(c), te, td


def ours_tensors(xs, refs, th, lv):
    jobs = [(x, 32, refs[i] if refs else None) for i, x in enumerate(xs)]
    pay, te = best(lambda: [bytes(p) for p in mlcodec._encode_stream(jobs, th, lv)])
    outs = [np.empty_like(x) for x in xs]
    _, td = best(lambda: list(mlcodec._decode_stream([(np.frombuffer(p, np.uint8), outs[i], refs[i] if refs else None) for i, p in enumerate(pay)], th)))
    assert all(outs[i].tobytes() == xs[i].tobytes() for i in range(len(xs))); return sum(len(p) for p in pay), te, td


def main():
    cpu = subprocess.run("lscpu | grep -m1 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip()
    print("ZM %s | %d cpus | mlcodec %s" % (cpu, os.cpu_count(), mlcodec.__version__), flush=True)
    g = st("openai-community/gpt2"); a = st("EleutherAI/pythia-70m", "step101000"); b = st("EleutherAI/pythia-70m", "step100000")
    keys = [k for k in a if k in b and a[k].shape == b[k].shape]
    sets = [("gpt2 float32 single", list(g.values()), None), ("pythia float32 pair", [a[k] for k in keys], [b[k] for k in keys])]
    for name, xs, refs in sets:
        raw = sum(x.nbytes for x in xs); X = np.concatenate(xs); R = np.concatenate(refs) if refs else None
        for th in (1, 4):
            rows = [("ZipNN, one buffer (round-12 method)", zn_whole(X, R, th)), ("ZipNN, one call a tensor (zn_job method)", zn_tensors(xs, refs, th)),
                    ("ours fast, one buffer", ours_whole(X, R, th, 0)), ("ours fast, one call a tensor", ours_tensors(xs, refs, th, 0))]
            for lab, (sz, te, td) in rows:
                print("ZM %s | %d thr | %-42s %.3f %% | enc %5.0f | dec %5.0f MB/s" % (name, th, lab, 100.0 * sz / raw, raw / 1e6 / te, raw / 1e6 / td), flush=True)


if __name__ == "__main__":
    main()
