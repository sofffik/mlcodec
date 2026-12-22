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
    i = "<i4" if width == 4 else "<i8"
    return {"Cascaded": dict(algorithm="Cascaded", data_type=i), "Bitcomp": dict(algorithm="Bitcomp", data_type=i),
            "ANS": dict(algorithm="ANS"), "Zstd": dict(algorithm="Zstd"), "GDeflate": dict(algorithm="GDeflate"),
            "LZ4": dict(algorithm="LZ4")}


def sync(): torch.cuda.synchronize()


def timed(fn, rounds=ROUNDS):
    fn(); best = 9e9
    for _ in range(rounds):
        sync(); t = time.perf_counter(); r = fn(); sync(); best = min(best, time.perf_counter() - t)
    return best, r


def unsplit_gpu(arr, itemsize):
    return torch.as_tensor(arr, device="cuda").view(torch.uint8).reshape(itemsize, -1).T.contiguous()


def run(name, data):
    arrays, ids, _ = load(data, name); res = {}
    for lay, xs in payloads(arrays, ids).items():
        raw = sum(x.nbytes for x in xs); row = {"raw": raw, "payloads": len(xs)}
        for pre in ("plain", "split"):
            src = [np.frombuffer(split(x) if pre == "split" else x.tobytes(), np.uint8) for x in xs]
            for a, kw in algos(xs[0].itemsize).items():
                if pre == "split" and a in ("Cascaded", "Bitcomp"): kw = {**kw, "data_type": "<u1"}
                key = a if pre == "plain" else f"split+{a}"
                try:
                    codec = nvcomp.Codec(**kw)
                    dev = [nvcomp.as_array(torch.from_numpy(s.copy()).cuda()) for s in src]
                    enc = codec.encode(dev); sync(); size = sum(int(e.buffer_size) for e in enc)
                    def dec(e=enc, c=codec):
                        out = c.decode(e, data_type="|u1")
                        return [unsplit_gpu(o, xs[0].itemsize) for o in out] if pre == "split" else out
                    t, got = timed(dec)
                    for x, g in zip(xs, got):
                        if torch.as_tensor(g, device="cuda").cpu().numpy().tobytes() != x.tobytes(): raise RuntimeError("not bit-exact")
                    one = [enc[len(enc) // 2]]; t1, _ = timed(lambda: dec(one))
                    row[key] = dict(bytes=size, decode_GBps=round(raw / t / 1e9, 3), one_payload_us=round(t1 * 1e6, 1))
                except Exception as e:
                    row[key] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")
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
