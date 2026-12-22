"""Is decoding of numeric trajectories ever the bottleneck of training? Time per batch, one CPU worker.

    python bench_loader.py DATA_DIR OUT.json NAME [--video FILE.mp4 ...]

A sample is what an action-chunk policy reads: the state at a random step and the next 50 actions of the same episode,
here all numeric channels of 50 consecutive rows. A batch is 64 samples from random episodes.
Sources of the numbers:
  ram        arrays already decoded in RAM (what any loader has after the first pass)
  arrow      uncompressed Arrow file, memory-mapped (what LeRobot reads after its first conversion)
  parquet    one row group per episode, zstd, read again for every sample
  rules / pcodec   one compressed payload per episode, decoded again for every sample
  nvcomp     one ANS payload per episode, batch decoded on the card
With --video, two references: decoding one camera frame per sample and video file (PyAV, seek + decode), and one training
step of a small policy (ResNet-18 per camera at 224x224, two-layer head) on the card.
"""
import argparse, json, os, time
import numpy as np
from bench_cpu import load, payloads, cpu

BATCH, CHUNK = 64, 50


def main():
    p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("out"); p.add_argument("name"); p.add_argument("--video", nargs="*", default=[])
    a = p.parse_args()
    import pyarrow as pa, pyarrow.parquet as pq
    from pcodec import standalone, ChunkConfig
    from mlcodec import rules
    arrays, ids, _ = load(a.data, a.name); eps = [x for x in payloads(arrays, ids)["episode"] if x.shape[1] > CHUNK]
    rng = np.random.default_rng(0); n_batches = 10
    plan = [[(e, int(rng.integers(eps[e].shape[1] - CHUNK))) for e in rng.integers(len(eps), size=BATCH)] for _ in range(n_batches)]
    C = eps[0].shape[0]; names = [f"c{i}" for i in range(C)]
    ram = [np.ascontiguousarray(x.T) for x in eps]
    tb = lambda x: pa.table({n: c for n, c in zip(names, x)})
    w = pq.ParquetWriter("l.parquet", tb(eps[0]).schema, compression="zstd")
    for x in eps: w.write_table(tb(x), row_group_size=x.shape[1])
    w.close(); pf = pq.ParquetFile("l.parquet")
    start = np.cumsum([0] + [x.shape[1] for x in eps])
    rows = pa.table({"x": pa.FixedSizeListArray.from_arrays(pa.array(np.concatenate(ram).reshape(-1)), C)})
    with pa.OSFile("l.arrow", "wb") as f, pa.ipc.new_file(f, rows.schema) as g: g.write_table(rows, max_chunksize=1000)
    table = pa.ipc.open_file(pa.memory_map("l.arrow")).read_all()
    rb = [rules.encode_each(x, threads=1) for x in eps]
    pb = [[standalone.simple_compress(c, ChunkConfig(compression_level=8)) for c in x] for x in eps]
    def pq_get(e, s):
        t = pf.read_row_group(e, use_threads=False); return np.stack([t[i].to_numpy()[s:s + CHUNK] for i in range(C)], 1)
    src = {"ram": lambda e, s: ram[e][s:s + CHUNK],
           "arrow": lambda e, s: table["x"].slice(start[e] + s, CHUNK).combine_chunks().flatten().to_numpy().reshape(-1, C),
           "parquet": pq_get,
           "rules": lambda e, s: rules.decode_each(rb[e], threads=1)[:, s:s + CHUNK].T,
           "pcodec": lambda e, s: np.stack([standalone.simple_decompress(b)[s:s + CHUNK] for b in pb[e]], 1)}
    res = {"cpu": cpu(), "name": a.name, "episodes": len(eps), "rows_per_episode": float(np.mean([x.shape[1] for x in eps])), "channels": C, "ms_per_batch": {}}
    ref = [np.stack([ram[e][s:s + CHUNK] for e, s in b]) for b in plan]
    for k, get in src.items():
        ts = []
        for r in range(3):
            for b, want in zip(plan, ref):
                t = time.perf_counter(); got = np.stack([get(e, s) for e, s in b]); ts.append(time.perf_counter() - t)
                assert got.tobytes() == want.tobytes(), k
        res["ms_per_batch"][k] = round(1e3 * float(np.median(ts)), 3)
    try:
        import torch; gpu = torch.cuda.is_available()
    except ImportError: gpu = False
    if gpu:
        from nvidia import nvcomp
        res["card"] = torch.cuda.get_device_name(); codec = nvcomp.Codec(algorithm="ANS")
        blobs = codec.encode([nvcomp.as_array(torch.from_numpy(np.frombuffer(x.tobytes(), np.uint8).copy()).cuda()) for x in eps])
        ts = []
        for r in range(3):
            for b, want in zip(plan, ref):
                torch.cuda.synchronize(); t = time.perf_counter(); out = codec.decode([blobs[e] for e, _ in b], data_type="|u1")
                y = torch.stack([torch.as_tensor(o, device="cuda").view(torch.uint8).view(torch.float32 if eps[0].itemsize == 4 else torch.float64).reshape(C, -1)[:, s:s + CHUNK].T for o, (_, s) in zip(out, b)])
                torch.cuda.synchronize(); ts.append(time.perf_counter() - t); assert y.cpu().numpy().tobytes() == want.tobytes()
        res["ms_per_batch"]["nvcomp ANS (card)"] = round(1e3 * float(np.median(ts)), 3)
    if a.video:
        import av
        def frame(path, u):
            with av.open(path) as c:
                v = c.streams.video[0]; v.thread_type = "NONE"; pts = int(u * v.duration); c.seek(pts, stream=v)
                for f in c.decode(v):
                    if f.pts >= pts: return f.to_ndarray(format="rgb24")
        us = rng.random(24) * 0.98; t = time.perf_counter(); k = 0
        for p_ in a.video:
            for u in us: fr = frame(p_, u); k += 1
        ms = 1e3 * (time.perf_counter() - t) / k
        res["video"] = dict(files=len(a.video), frame_shape=list(fr.shape), ms_per_frame=round(ms, 2), ms_per_batch=round(ms * BATCH * len(a.video), 1))
        if gpu:
            import torchvision
            nets = torch.nn.ModuleList([torchvision.models.resnet18() for _ in a.video]).cuda(); head = torch.nn.Sequential(torch.nn.Linear(1000 * len(a.video), 512), torch.nn.ReLU(), torch.nn.Linear(512, C * CHUNK)).cuda()
            opt = torch.optim.AdamW([*nets.parameters(), *head.parameters()]); img = torch.rand(BATCH, 3, 224, 224, device="cuda"); y = torch.rand(BATCH, C * CHUNK, device="cuda"); ts = []
            for i in range(25):
                torch.cuda.synchronize(); t = time.perf_counter()
                with torch.autocast("cuda", torch.float16): l = ((head(torch.cat([n(img) for n in nets], 1)) - y) ** 2).mean()
                l.backward(); opt.step(); opt.zero_grad(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            res["train_step_ms"] = round(1e3 * float(np.median(ts[5:])), 1)
    print("LOADER", json.dumps(res), flush=True); open(a.out, "w").write(json.dumps(res, indent=1))
    for f in ("l.parquet", "l.arrow"): os.remove(f)


if __name__ == "__main__":
    main()
