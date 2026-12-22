"""Download one dataset of datasets.json and store its numeric arrays as <out>/<name>.npz (+ .json with facts).

    python fetch.py NAME OUT_DIR
"""
import hashlib, io, json, os, sys, tarfile, time, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
CFG = json.loads((HERE / "datasets.json").read_text())


def get(repo, rev, path, tries=6):
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=120) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def cut(ids, width_bytes, limit):
    """Rows of the first complete episodes that fit in the limit (always at least one episode)."""
    ends = np.flatnonzero(np.diff(ids)) + 1
    ends = np.append(ends, len(ids))
    ok = ends[ends * width_bytes <= limit]
    return int(ok[-1]) if len(ok) else int(ends[0])


def lerobot(s, blobs):
    import pyarrow.parquet as pq
    fields = ["action", "observation.state", *s.get("extra_fields", [])]
    parts = {f: [] for f in fields}; ids = []; shipped = 0; codecs = set(); file_bytes = 0
    for b in blobs:
        pf = pq.ParquetFile(io.BytesIO(b)); file_bytes += len(b)
        t = pf.read(columns=[*fields, "episode_index"])
        for f in fields:
            c = t[f].combine_chunks(); assert c.null_count == 0
            v = c.flatten().to_numpy(zero_copy_only=False); assert v.dtype.kind == "f", v.dtype
            parts[f].append(v.reshape(len(c), -1))
        ids.append(t["episode_index"].to_numpy())
        for g in range(pf.metadata.num_row_groups):
            rg = pf.metadata.row_group(g)
            for c in range(rg.num_columns):
                col = rg.column(c)
                if any(col.path_in_schema == f or col.path_in_schema.startswith(f + ".list") for f in fields):
                    shipped += col.total_compressed_size; codecs.add(col.compression + ":" + "/".join(sorted(col.encodings)))
    arrays = {f: np.concatenate(p) for f, p in parts.items()}
    return arrays, np.concatenate(ids), dict(shipped_bytes=shipped, shipped_how=sorted(codecs), file_bytes=file_bytes)


def hdf5(s, blobs):
    import h5py
    h = h5py.File(io.BytesIO(blobs[0]), "r"); fields = s["extra_fields"]
    demos = sorted(h["data"], key=lambda k: int(k.split("_")[1]))
    arrays = {f: np.concatenate([h["data"][d][f][()] for d in demos]) for f in fields}
    ids = np.concatenate([np.full(len(h["data"][d][fields[0]]), i) for i, d in enumerate(demos)])
    ship = sum(h["data"][d][f].id.get_storage_size() for d in demos for f in fields)
    comp = {str(h["data"][d][f].compression) for d in demos for f in fields}
    return arrays, ids, dict(shipped_bytes=ship, shipped_how=["HDF5 " + "/".join(sorted(comp))], file_bytes=len(blobs[0]))


def zarr_tar(s, blobs, tmp):
    import zarr
    arrays, ship, how = {}, 0, set()
    for f, b in zip(s["files"], blobs):
        d = tmp / Path(f).stem; d.mkdir(parents=True, exist_ok=True)
        tarfile.open(fileobj=io.BytesIO(b)).extractall(d, filter="data")
        for meta in sorted(d.rglob(".zarray")):
            a = zarr.open(str(meta.parent), mode="r"); m = json.loads(meta.read_text())
            size = sum(p.stat().st_size for p in meta.parent.iterdir() if p.is_file() and not p.name.startswith("."))
            name = Path(f).stem + "/" + meta.parent.name
            print("  zarr", name, a.shape, a.dtype, "chunks", a.chunks, "stored", size, m.get("compressor"), flush=True)
            if a.dtype.kind == "f" and a.ndim >= 1 and a.shape[0] > 1000:
                v = np.asarray(a[:]); arrays[name] = v.reshape(len(v), -1); ship += size; how.add(json.dumps(m.get("compressor")))
    return arrays, None, dict(shipped_bytes=ship, shipped_how=sorted(how), file_bytes=sum(map(len, blobs)))


def main(name, out):
    s = CFG["sets"][name]; out = Path(out); out.mkdir(exist_ok=True, parents=True)
    files = s.get("files") or [s["files_range"][0] % i for i in range(s["files_range"][1])]
    with ThreadPoolExecutor(8) as p:
        blobs = list(p.map(lambda f: get(s["repo"], s["revision"], f), files))
    sha = hashlib.sha256(b"".join(hashlib.sha256(b).digest() for b in blobs)).hexdigest()
    if s["kind"] == "lerobot":
        arrays, ids, info = lerobot(s, blobs)
    elif s["kind"] == "hdf5":
        arrays, ids, info = hdf5(s, blobs)
    else:
        arrays, ids, info = zarr_tar(s, blobs, out / ("_" + name))
    lim = CFG["max_raw_bytes"]
    if ids is not None:
        width = sum(a.shape[1] * a.itemsize for a in arrays.values()); total = len(ids)
        n = cut(ids, width, lim); arrays = {k: v[:n] for k, v in arrays.items()}; ids = ids[:n]
        raw = n * width; info["shipped_bytes"] = round(info["shipped_bytes"] * n / total)
    else:  # sensor streams of different rates: each stream keeps its own row count, cut to an equal share of the limit
        share = lim // len(arrays)
        full = sum(a.nbytes for a in arrays.values())
        arrays = {k: v[: max(1, share // (v.shape[1] * v.itemsize))] for k, v in arrays.items()}
        raw = sum(a.nbytes for a in arrays.values()); info["shipped_bytes"] = round(info["shipped_bytes"] * raw / full); total = n = 0
    np.savez(out / f"{name}.npz", **{f"f{i}": np.ascontiguousarray(a) for i, a in enumerate(arrays.values())},
             **({} if ids is None else {"ids": ids}))
    info.update(name=name, fields=list(arrays), shapes=[list(a.shape) for a in arrays.values()],
                dtypes=[str(a.dtype) for a in arrays.values()], raw_bytes=int(raw), rows=n, rows_in_files=total,
                episodes=0 if ids is None else int(len(np.unique(ids))), files=len(files), sha256_of_file_digests=sha)
    (out / f"{name}.json").write_text(json.dumps(info, indent=1))
    print("FETCHED", name, info["raw_bytes"], "raw", info["shapes"], info["dtypes"], "episodes", info["episodes"], "shipped", info["shipped_bytes"], info["shipped_how"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
