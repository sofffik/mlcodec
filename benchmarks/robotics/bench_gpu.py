"""nvCOMP on the arrays of bench_cpu.py: size and decode speed on the card, every decode compared bit for bit.

    python bench_gpu.py DATA_DIR OUT.json NAME [NAME ...]

Decode time covers compressed bytes already in card memory to arrays in card memory, after a warm-up, with the queue
drained (torch.cuda.synchronize) before and after. 'episode' decodes all episodes as one batch; 'one episode' decodes a
single payload, which is what one random sample costs.
Element type: nvCOMP's own typed modes where it has them. 'split' = byte planes made on the CPU before nvCOMP (undoing
them on the card is included in the decode time).
"""
import json, sys, time
import numpy as np, torch
from nvidia import nvcomp
from bench_cpu import load, payloads, split

ROUNDS = 7


def algos(width):
    """nvCOMP's codecs; the typed ones get the integer type of the field's width"""
    t = {1: "|u1", 2: "<i2", 4: "<i4", 8: "<i8"}[width]
    return {"Cascaded": dict(algorithm="Cascaded", data_type=t), "Bitcomp": dict(algorithm="Bitcomp", data_type=t),
            "ANS": dict(algorithm="ANS"), "Zstd": dict(algorithm="Zstd"), "GDeflate": dict(algorithm="GDeflate"),
            "GDeflate 5": dict(algorithm="GDeflate", algorithm_type=5), "LZ4": dict(algorithm="LZ4")}


def sync(): torch.cuda.synchronize()


def each(b): return [b[i] for i in range(len(b))]                       # nvCOMP 6 gives and takes a BatchArray


def timed(fn, rounds=ROUNDS):
    fn(); best = 9e9
    for _ in range(rounds):
        sync(); t = time.perf_counter(); r = fn(); sync(); best = min(best, time.perf_counter() - t)
    return best, r


def unsplit_gpu(arr, itemsize):
    return torch.as_tensor(arr, device="cuda").view(torch.uint8).reshape(itemsize, -1).T.contiguous()


def one_width(xs, pre, kw):
    """(bytes, seconds for all, seconds for one) of payloads whose values are equally wide"""
    w = xs[0].itemsize; src = [np.frombuffer(split(x) if pre == "split" else x.tobytes(), np.uint8) for x in xs]
    codec = nvcomp.Codec(**kw); held = [torch.from_numpy(s.copy()).cuda() for s in src]; dev = nvcomp.as_arrays(held)
    sync(); enc = codec.encode(dev); sync(); size = sum(int(e.buffer_size) for e in each(enc))
    def dec(e=enc):
        out = each(codec.decode(e, data_type="|u1")); return [unsplit_gpu(o, w) for o in out] if pre == "split" else out
    t, got = timed(dec)
    for x, g in zip(xs, got):
        if torch.as_tensor(g, device="cuda").cpu().numpy().tobytes() != x.tobytes(): raise RuntimeError("not bit-exact")
    one = nvcomp.as_arrays([enc[len(enc) // 2]]); return size, t, timed(lambda: dec(one))[0]


def run(name, data):
    arrays, ids, _ = load(data, name); res = {}
    for lay, xs in payloads(arrays, ids).items():
        raw = sum(x.nbytes for x in xs); row = {"raw": raw, "payloads": len(xs)}; widths = sorted({x.itemsize for x in xs})
        for pre in ("plain", "split"):
            for a in algos(1):
                try:
                    r = [one_width([x for x in xs if x.itemsize == w], pre, algos(1 if pre == "split" else w)[a]) for w in widths]
                    row[a if pre == "plain" else f"split+{a}"] = dict(bytes=sum(q[0] for q in r), decode_GBps=round(raw / sum(q[1] for q in r) / 1e9, 3), one_payload_us=round(max(q[2] for q in r) * 1e6, 1))
                except Exception as e:
                    row[a if pre == "plain" else f"split+{a}"] = dict(error=f"{type(e).__name__}: {str(e)[:600]}")
        res[lay] = row
        ok = {k: v["bytes"] for k, v in row.items() if isinstance(v, dict) and "bytes" in v}
        print(f"GPU {name:14s} {lay:9s} raw {raw:>9d} | " + " | ".join(f"{k} {v} {row[k]['decode_GBps']}GB/s {row[k]['one_payload_us']}us" for k, v in ok.items()),
              "| ERRORS", {k: v["error"][:60] for k, v in row.items() if isinstance(v, dict) and "error" in v}, flush=True)
    return res


if __name__ == "__main__":
    data, out, *names = sys.argv[1:]
    res = {"card": torch.cuda.get_device_name(), "nvcomp": nvcomp.__version__, "sets": {}}
    for n in names:
        res["sets"][n] = run(n, data); open(out, "w").write(json.dumps(res, indent=1))
        if not any("bytes" in v for row in res["sets"][n].values() for v in row.values() if isinstance(v, dict)): print(json.dumps(res)[:3000]); sys.exit("no codec ran")
