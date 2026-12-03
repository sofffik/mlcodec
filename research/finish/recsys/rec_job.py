"""research/finish/recsys/rec_job.py [--smoke]   -   one job, two measurements. README.md next to this file.

Part 1 (lines "REC"): sparse-gradient training. A recommender-style click model (one embedding table per categorical
feature, hashed into fixed table sizes, + a small MLP, binary cross-entropy on clicks) is trained from one
initialisation and one data order with four optimizers: Adam (dense), AdamW (weight_decay 0.01), Adagrad, and
SparseAdam (sparse=True embeddings) + Adam for the MLP. After a warm-up of s steps the FULL checkpoint (model state
dict + optimizer state dict, all float32) is captured at s, s+1, s+10, s+100. Each later checkpoint is saved with the
shipped package, compact profile (level=1): (a) torch_save(prev=ckpt_s, predict=False) = plain delta, rules off;
(b) torch_save(prev=ckpt_s, predict=True) = rules on (the package default); (c) torch_save with no prev. Reported:
bytes as % of the raw float32 bytes per group, save / load wall time, exact bits after torch_load, the fraction of
embedding rows with no gradient in the gap, the fraction of bit-identical values, and ZipNN's delta when it installs.

Part 2 (lines "AFF"): EMULATION, not a file format. Each dense optimizer-state tensor is predicted as a * old + b with
one (a, b) per tensor: least squares in float64 on a sample, prediction computed in float32 exactly as a decoder
could (np.float32(a) * old + np.float32(b)), the true tensor coded against it with mlcodec.compress(new, ref=pred,
level=1), 8 bytes added for (a, b), compared with ref=old. Run on the MLP tensors of the Adam and AdamW runs of
Part 1, and on EleutherAI/pythia-70m (revision step100000) continued with AdamW on wikitext-2.

Data (real job; fetched on the runner by plain anonymous HTTPS, the job fails loudly when it cannot):
  click data  Criteo 1TB Click Logs, Hugging Face Hub dataset criteo/CriteoClickLogs, commit e11d69ae913b, three
              parquet parts of day=2015-02-15 (766,864 rows each, about 48 MB each); licence CC BY-NC-SA 4.0
              (Criteo); label + 13 integer features + 26 hashed categorical features.
  model       EleutherAI/pythia-70m, revision step100000, model.safetensors (281,715,176 bytes); Apache-2.0.
  text        Salesforce/wikitext, wikitext-2-raw-v1 train parquet (6.4 MB); CC BY-SA 3.0 / GFDL.

--smoke: a synthetic click generator (Zipf ids, tables of about 20k rows), no network, no pip; the language-model
part runs the same code on a tiny random model (weights file and tokenizer made on the spot) when transformers is
importable and is skipped otherwise; the parquet readers are run on tiny files written on the spot.

The real job installs what is missing with pip at the start (torch CPU, pyarrow, transformers, zipnn --no-deps);
mlcodec itself must already be installed (or MLCODEC_PKG must point at a folder that holds it).

Environment: BUDGET_MIN (60) no new part starts after it; WORK scratch folder; MLCODEC_PKG a folder to import mlcodec
from; REC_WARM, REC_BATCH, REC_MAXROWS, REC_PARTS, REC_REPS (timing repetitions, the minimum is reported), REC_NO_PIP;
smoke only: REC_ZIPNN=1 (use an importable zipnn), REC_SMOKE_SEEDS=1 (run seeds 1 and 2 too).
"""
import copy, hashlib, importlib, json, os, platform, shutil, struct, subprocess, sys, tempfile, time, traceback
import urllib.request

SMOKE = "--smoke" in sys.argv[1:]
T0 = time.time()
BUDGET = float(os.environ.get("BUDGET_MIN", "60")) * 60.0
_pkg = os.environ.get("MLCODEC_PKG")
if not _pkg and SMOKE and os.path.isdir("C:/tmp/finish-scratch/pkg_rec/mlcodec"):   # the laptop's private copy of the package
    _pkg = "C:/tmp/finish-scratch/pkg_rec"
if _pkg:
    sys.path.insert(0, _pkg)


def ensure(mod, pip_name=None, extra=()):
    """the module, installed with pip when missing (never in --smoke); None when it cannot be had"""
    try:
        return importlib.import_module(mod)
    except Exception:
        if SMOKE or os.environ.get("REC_NO_PIP"):
            return None
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name or mod] + list(extra), capture_output=True)
    try:
        importlib.invalidate_caches()
        return importlib.import_module(mod)
    except Exception:
        return None


import numpy as np
torch = ensure("torch", extra=("--index-url", "https://download.pytorch.org/whl/cpu"))
if torch is None:
    print("REC FAILED: torch is not installed", flush=True); sys.exit(1)
import mlcodec
import mlcodec.torch_ckpt as tc

ZipNN = None
if not SMOKE or os.environ.get("REC_ZIPNN"):
    try:                                                   # --no-deps: pip must not replace the numpy this process has loaded
        _z = ensure("zipnn", extra=("--no-deps",)) if ensure("zstandard") is not None else None
        ZipNN = _z.ZipNN if _z is not None else None
    except Exception:
        ZipNN = None
HAVE = {m: ensure(m) is not None for m in ("pyarrow", "safetensors", "tokenizers", "transformers")}   # installed now, before any timing

NP = os.cpu_count() or 1
GAPS = (1, 10, 100)
DIM = 16
OPTS = ("adam", "adamw", "sparse_adam", "adagrad")
WARM = int(os.environ.get("REC_WARM", "30" if SMOKE else "200"))
BATCH = int(os.environ.get("REC_BATCH", "256" if SMOKE else "4096"))
MAXROWS = int(os.environ.get("REC_MAXROWS", "200000" if SMOKE else "4000000"))
HIDDEN = (128, 64) if SMOKE else (512, 256)
REPS = max(1, int(os.environ.get("REC_REPS", "1")))
HF = "https://huggingface.co"
CRITEO_REV = "e11d69ae913b16cdd7387706a2133def0fdc6ced"
CRITEO_DIR = "data/day=2015-02-15"
CRITEO_PARTS = [   # (file, bytes, sha256) as listed by the Hub for that commit
    ("part-00079-99c339d5-fbac-4110-9dcf-75453a61a5c1.c000.snappy.parquet", 47872279, "d0733ed6b4925d0dceadca865e50cfefbccfe8c2f2e5a2d49166aa6368e2435d"),
    ("part-00104-99c339d5-fbac-4110-9dcf-75453a61a5c1.c000.snappy.parquet", 47718593, "6e8e441acbae372eccf591e3bb5c5411f72365d0a1a3fecbe5ca02b3582930a4"),
    ("part-00115-99c339d5-fbac-4110-9dcf-75453a61a5c1.c000.snappy.parquet", 47695926, "ebd2318b448597cdb8e28286c2c4c10c740009ad5a31c172096aff96ab9f5043"),
    ("part-00119-99c339d5-fbac-4110-9dcf-75453a61a5c1.c000.snappy.parquet", 47798713, "31e58d3c1e1e2722956db0321ddb610d7c683fa5de97f60d82c48a518faf987e"),
]
NPARTS = int(os.environ.get("REC_PARTS", "3"))
PYTHIA = "EleutherAI/pythia-70m"; PYTHIA_REV = "step100000"; PYTHIA_BYTES = 281715176
WIKI_URL = HF + "/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet"
LM_WARM, LM_BATCH, LM_LEN = (30, 4, 32) if SMOKE else (30, 8, 128)
FAILS, SKIPPED, RAN = [], [], []


def out(prefix, msg):
    print((prefix + " " + msg)[:380], flush=True)


def elapsed():
    return time.time() - T0


def over():
    return elapsed() > BUDGET


def pct(coded, raw):
    return "%.3f%%" % (100.0 * coded / raw) if raw else "-"


def mega(n):
    return "%.1fM" % (n / 1e6) if n >= 1e6 else "%.1fk" % (n / 1e3)


def machine():
    model = platform.processor() or platform.machine()
    ram = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip(); break
        with open("/proc/meminfo") as f:
            ram = " | RAM %.1f GB" % (int(f.readline().split()[1]) / 1048576.0)
    except OSError:
        pass
    return "%s | %d cores%s | %s | python %s" % (model, NP, ram, platform.platform()[:60], platform.python_version())


# ------------------------------------------------------------------------------------------------ data

def download(url, path, size=None, sha256=None, tries=3):
    """plain HTTPS GET to a file; checks the length and the SHA-256 when given; raises when it cannot be fetched"""
    err = None
    for i in range(tries):
        try:
            h = hashlib.sha256(); n = 0
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b); h.update(b); n += len(b)
            if size is not None and n != size:
                raise IOError("got %d bytes, expected %d" % (n, size))
            if sha256 is not None and h.hexdigest() != sha256:
                raise IOError("SHA-256 mismatch")
            return n
        except Exception as e:
            err = e; time.sleep(3 + 5 * i)
    raise RuntimeError("DOWNLOAD FAILED after %d tries: %s (%s)" % (tries, url.split("/resolve/")[-1][-90:], repr(err)[:120]))


def parse_criteo(paths):
    """Criteo click-log parquet parts -> (y float32 [N], xi float32 [N, 13] = log1p(max(x, 0)), missing = 0,
    codes int32 [N, 26] = index of each categorical value in order of first appearance (a missing value is a value),
    card = number of distinct values per categorical feature)"""
    import pyarrow as pa, pyarrow.parquet as pq
    t = pa.concat_tables([pq.read_table(p) for p in paths])
    names = t.column_names
    num = lambda n: int(n.rsplit("_", 1)[1])
    ints = sorted((n for n in names if n.startswith("integer_feature_")), key=num)
    cats = sorted((n for n in names if n.startswith("categorical_feature_")), key=num)
    if "label" not in names or len(ints) != 13 or len(cats) != 26:
        raise RuntimeError("unexpected Criteo schema: %d columns, first %s" % (len(names), names[:3]))
    N = t.num_rows
    y = np.nan_to_num(np.asarray(t.column("label").to_numpy(), np.float64)).astype(np.float32)
    xi = np.empty((N, 13), np.float32)
    for j, n in enumerate(ints):
        v = np.nan_to_num(np.asarray(t.column(n).to_numpy(), np.float64), nan=0.0)
        xi[:, j] = np.log1p(np.maximum(v, 0.0))
    codes = np.empty((N, 26), np.int32); card = []
    for j, n in enumerate(cats):
        col = t.column(n).combine_chunks()
        if isinstance(col, pa.ChunkedArray):
            col = pa.concat_arrays(col.chunks)
        d = col.dictionary_encode(null_encoding="encode")
        codes[:, j] = d.indices.to_numpy(zero_copy_only=False)
        card.append(len(d.dictionary))
    return y, xi, codes, card


def parquet_selftest(work):
    """--smoke only: the real parser on a tiny file of the Criteo schema (the real files are not fetched here)"""
    try:
        import pyarrow as pa, pyarrow.parquet as pq
    except Exception:
        out("REC", "selftest parquet parser SKIPPED (pyarrow not installed here)"); return
    rng = np.random.default_rng(1); n = 500; cols = {"label": pa.array(rng.integers(0, 2, n), pa.int32())}
    for j in range(1, 14):
        v = rng.integers(-2, 1000, n).tolist(); v[j] = None
        cols["integer_feature_%d" % j] = pa.array(v, pa.int32())
    for j in range(1, 27):
        v = ["%08x" % x for x in rng.integers(0, 40 + 10 * j, n)]; v[j] = None
        cols["categorical_feature_%d" % j] = pa.array(v, pa.string())
    p1, p2 = os.path.join(work, "t1.parquet"), os.path.join(work, "t2.parquet")
    tab = pa.table(cols); pq.write_table(tab.slice(0, 300), p1, compression="snappy"); pq.write_table(tab.slice(300), p2, compression="snappy")
    y, xi, codes, card = parse_criteo([p1, p2])
    ok = (y.shape == (n,) and xi.shape == (n, 13) and codes.shape == (n, 26) and np.isfinite(xi).all() and xi.min() >= 0
          and all(0 <= codes[:, j].min() and codes[:, j].max() == card[j] - 1 for j in range(26)) and xi[1, 0] == 0.0)
    pq.write_table(pa.table({"text": pa.array(["", " = Title = \n", "Hello world .\n", "  \n", None], pa.string())}), p1)
    ok = ok and read_text_lines(p1) == [" = Title = \n", "Hello world .\n"]            # the reader of the wikitext file
    os.remove(p1); os.remove(p2)
    out("REC", "selftest parquet parser %s rows=%d ints=%d cats=%d card[0..3]=%s" % ("ok" if ok else "WRONG", n, xi.shape[1], codes.shape[1], card[:4]))
    if not ok:
        FAILS.append("parquet selftest")


def synthetic_clicks():
    """--smoke only: Zipf ids, clicks from a hidden per-id effect"""
    rng = np.random.default_rng(7); N = 40000
    card = [20000, 20000, 20000, 5000, 20000, 1000, 50, 300]
    codes = np.stack([(rng.zipf(1.25, N) - 1) % c for c in card], 1).astype(np.int32)
    xi = np.log1p(rng.gamma(1.0, 3.0, (N, 4))).astype(np.float32)
    z = -1.2 + xi @ rng.normal(0, 0.2, 4)
    for j, c in enumerate(card):
        z = z + rng.normal(0, 0.6, c)[codes[:, j]]
    y = (rng.random(N) < 1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    return y, xi, codes, card


def hash_into_tables(codes, card, max_total):
    """Every feature gets a table of min(distinct values, cap) rows, cap = the largest value that keeps the total at
    max_total rows or fewer; a value's row is (its index * 2654435761 + 97 * feature) mod table size: a scramble
    for the small features, a hash with collisions for the capped ones."""
    lo, hi = 16, 1 << 26
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(c, mid) for c in card) <= max_total:
            lo = mid
        else:
            hi = mid - 1
    sizes = [int(min(c, lo)) for c in card]
    X = np.empty(codes.shape, np.int32)
    for f in range(codes.shape[1]):
        X[:, f] = (codes[:, f].astype(np.int64) * 2654435761 + 97 * f) % sizes[f]
    return X, sizes, lo


def load_data(work):
    t = time.time()
    if SMOKE:
        y, xi, codes, card = synthetic_clicks(); src = "synthetic(smoke)"
    else:
        if not HAVE["pyarrow"]:
            raise RuntimeError("pyarrow is not installed and pip could not install it")
        paths = []
        for name, size, sha in CRITEO_PARTS[:NPARTS]:
            p = os.path.join(work, name.split("-99c3")[0] + ".parquet")
            download("%s/datasets/criteo/CriteoClickLogs/resolve/%s/%s/%s" % (HF, CRITEO_REV, CRITEO_DIR, name), p, size, sha)
            paths.append(p)
        td = time.time() - t
        y, xi, codes, card = parse_criteo(paths); src = "criteo/CriteoClickLogs@%s %d parts (download %.0fs)" % (CRITEO_REV[:12], len(paths), td)
        for p in paths:
            os.remove(p)
    X, sizes, cap = hash_into_tables(codes, card, MAXROWS)
    out("REC", "data src=%s rows=%d click_rate=%.4f int_feats=%d cat_feats=%d distinct_total=%d | tables: rows_total=%d cap=%d capped=%d dim=%d emb_values=%s | load+parse %.0fs"
        % (src, len(y), float(y.mean()), xi.shape[1], X.shape[1], sum(card), sum(sizes), cap, sum(c > cap for c in card), DIM, mega(sum(sizes) * DIM), time.time() - t))
    out("REC", "data table_rows=%s" % ",".join(str(s) for s in sizes))
    need = (WARM + max(GAPS)) * BATCH
    if len(y) < need:
        raise RuntimeError("only %d rows, %d needed for %d steps of batch %d" % (len(y), need, WARM + max(GAPS), BATCH))
    return {"y": y, "xi": xi, "X": X, "sizes": sizes}


# ------------------------------------------------------------------------------------------------ model, checkpoints

class ClickModel(torch.nn.Module):
    def __init__(self, sizes, n_int, sparse):
        super().__init__()
        self.emb = torch.nn.ModuleList([torch.nn.Embedding(n, DIM, sparse=sparse) for n in sizes])
        for e, n in zip(self.emb, sizes):                 # the DLRM reference initialisation: uniform(+-1/sqrt(rows))
            torch.nn.init.uniform_(e.weight, -(1.0 / n) ** 0.5, (1.0 / n) ** 0.5)
        d = len(sizes) * DIM + n_int; layers = []
        for h in HIDDEN:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]; d = h
        layers.append(torch.nn.Linear(d, 1))
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, xc, xi):
        return self.mlp(torch.cat([e(xc[:, j]) for j, e in enumerate(self.emb)] + [xi], 1)).squeeze(1)


def leaves(obj, path=()):
    """(path, tensor) for every torch tensor inside nested dicts / lists"""
    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (k,))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (i,))


def to_np(v):
    return v.detach().cpu().contiguous().numpy() if isinstance(v, torch.Tensor) else v


def bits(a):
    a = np.ascontiguousarray(to_np(a)).reshape(-1)
    return a.view(np.uint32) if a.dtype.itemsize == 4 else a.view(np.uint8)


def same_bits(a, b):
    """-> (every leaf equal bit for bit, number of tensors compared)"""
    if isinstance(a, (torch.Tensor, np.ndarray)):
        if not isinstance(b, (torch.Tensor, np.ndarray)):
            return False, 1
        x, y = to_np(a), to_np(b)
        return bool(x.dtype == y.dtype and x.shape == y.shape and np.array_equal(bits(x), bits(y))), 1
    if isinstance(a, dict):
        if not isinstance(b, dict) or list(a.keys()) != list(b.keys()):
            return False, 0
        r = [same_bits(a[k], b[k]) for k in a]
    elif isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            return False, 0
        r = [same_bits(x, y) for x, y in zip(a, b)]
    else:
        return bool(a == b), 0
    return all(x[0] for x in r), sum(x[1] for x in r)


GROUPS = ("emb_w", "emb_m", "emb_v", "dense_w", "dense_st", "other")


def classify(path, pidmap):
    """the group of a tensor: embedding weights / first moment / second moment (Adagrad: its sum), MLP weights, MLP state"""
    if len(path) == 2 and path[0] == "model":
        return "emb_w" if str(path[1]).startswith("emb.") else "dense_w"
    if len(path) == 4 and path[1] == "state" and path[0] in pidmap:
        k = {"exp_avg": "m", "exp_avg_sq": "v", "sum": "v"}.get(path[3])
        if k is None:
            return "other"
        return "emb_" + k if pidmap[path[0]][int(path[2])].startswith("emb.") else "dense_st"
    return "other"


def dense_kind(path, pidmap):
    """w / m / v for an MLP tensor, else None"""
    if len(path) == 2 and path[0] == "model" and not str(path[1]).startswith("emb."):
        return "w", str(path[1])
    if len(path) == 4 and path[1] == "state" and path[0] in pidmap and path[3] in ("exp_avg", "exp_avg_sq"):
        name = pidmap[path[0]][int(path[2])]
        if not name.startswith("emb."):
            return ("m" if path[3] == "exp_avg" else "v"), name
    return None, None


def train_capture(opt_name, data, seed):
    """-> ({steps after s: checkpoint}, pidmap, info). The same seed gives the same initial weights and batches."""
    sizes, X, XI, Y = data["sizes"], data["X"], data["xi"], data["y"]
    torch.manual_seed(seed)
    model = ClickModel(sizes, XI.shape[1], sparse=(opt_name == "sparse_adam"))
    named = list(model.named_parameters())
    h = hashlib.blake2b(digest_size=4)
    for _, p in named:
        h.update(p.detach().numpy().reshape(-1)[:262144].tobytes())
    emb = [(n, p) for n, p in named if n.startswith("emb.")]; mlp = [(n, p) for n, p in named if not n.startswith("emb.")]
    if opt_name == "adam":
        opts = {"optimizer": (torch.optim.Adam([p for _, p in named], lr=1e-3), named)}
    elif opt_name == "adamw":
        opts = {"optimizer": (torch.optim.AdamW([p for _, p in named], lr=1e-3, weight_decay=0.01), named)}
    elif opt_name == "adagrad":
        opts = {"optimizer": (torch.optim.Adagrad([p for _, p in named], lr=0.01), named)}
    elif opt_name == "sparse_adam":
        opts = {"optimizer": (torch.optim.SparseAdam([p for _, p in emb], lr=1e-3), emb),
                "optimizer_dense": (torch.optim.Adam([p for _, p in mlp], lr=1e-3), mlp)}
    else:
        raise ValueError(opt_name)
    pidmap = {k: [n for n, _ in v[1]] for k, v in opts.items()}      # optimizer state index -> parameter name
    perm = np.random.default_rng(seed).permutation(len(Y))
    lossf = torch.nn.BCEWithLogitsLoss()
    want = {WARM: 0}; want.update({WARM + g: g for g in GAPS})
    caps, losses = {}, []
    t0 = time.time()
    for step in range(WARM + max(GAPS)):
        idx = np.sort(perm[step * BATCH:(step + 1) * BATCH])
        xc = torch.from_numpy(X[idx]).long(); xi = torch.from_numpy(XI[idx]); y = torch.from_numpy(Y[idx])
        loss = lossf(model(xc, xi), y)
        for o, _ in opts.values():
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o, _ in opts.values():
            o.step()
        losses.append(loss.item())
        if step + 1 in want:
            ck = {"model": {k: v.detach().clone() for k, v in model.state_dict().items()}, "step": step + 1}
            for k, (o, _) in opts.items():
                ck[k] = copy.deepcopy(o.state_dict())
            caps[want[step + 1]] = ck
    dt = (time.time() - t0) / len(losses)
    dts = sorted({str(t.dtype).replace("torch.", "") for _, t in leaves(caps[0])})
    info = "steps=%d batch=%d s=%d s/step=%.3f loss first10=%.4f at_s=%.4f last10=%.4f init=%s tensors=%d dtypes=%s" % (
        len(losses), BATCH, WARM, dt, float(np.mean(losses[:10])), float(np.mean(losses[WARM - 10:WARM])), float(np.mean(losses[-10:])),
        h.hexdigest(), sum(1 for _ in leaves(caps[0])), "+".join(dts))
    return caps, pidmap, info


def row_stats(data, seed):
    """per gap: the fraction of embedding rows that occur in no batch of the gap, and in no batch since step 0"""
    X, sizes = data["X"], data["sizes"]; total = float(sum(sizes))
    perm = np.random.default_rng(seed).permutation(len(data["y"]))
    for g in GAPS:
        hit = ever = 0
        for f, n in enumerate(sizes):
            m = np.zeros(n, bool); m[X[perm[WARM * BATCH:(WARM + g) * BATCH], f]] = True; hit += int(m.sum())
            m[X[perm[:WARM * BATCH], f]] = True; ever += int(m.sum())
        out("REC", "rows seed=%d gap=%d emb_rows=%d rows_without_gradient_in_gap=%.4f%% rows_never_seen_since_step0=%.4f%% (a row counts as having a gradient when its id is in a batch)"
            % (seed, g, int(total), 100.0 * (1 - hit / total), 100.0 * (1 - ever / total)))


def pred_summary(path, pidmap):
    """which tensors of a file carry a rule prediction: 'emb_m:20/26,...' and the kinds used"""
    try:
        meta = tc._read_meta(path)
    except Exception as e:
        return "pred=? (%s)" % repr(e)[:40]
    n, hit, kinds = {}, {}, {}
    for m in meta["tensors"]:
        p = tuple(c[1] if c[0] == "s" else int(c[1]) for c in json.loads(m["id"]))
        g = classify(p, pidmap); n[g] = n.get(g, 0) + 1
        if "pred" in m:
            hit[g] = hit.get(g, 0) + 1; k = m["pred"].get("kind", "?"); kinds[k] = kinds.get(k, 0) + 1
    s = ",".join("%s:%d/%d" % (g, hit.get(g, 0), n[g]) for g in GROUPS if g in n and g != "other")
    return "pred=%s kinds=%s" % (s, ",".join("%s:%d" % kv for kv in sorted(kinds.items())) or "none")


def zipnn_delta(new, old, pidmap):
    """ZipNN's delta of the same raw float32 tensors (called as in research/finish/fmd_job.py, function zn)"""
    g = {k: [0, 0] for k in GROUPS}; oldl = dict(leaves(old)); t = time.perf_counter(); checked = None
    for path, v in leaves(new):
        a = np.ascontiguousarray(to_np(v)); grp = classify(path, pidmap); g[grp][1] += a.nbytes
        r = oldl.get(path)
        if a.dtype != np.float32 or a.size < 256 or r is None:
            g[grp][0] += a.nbytes; continue
        rb = np.ascontiguousarray(to_np(r)).tobytes()
        z = ZipNN(bytearray_dtype="float32", threads=NP, delta_compressed_type="byte")
        c = z.compress(bytearray(a.tobytes()), delta_second_data=bytearray(rb))
        g[grp][0] += len(c)
        if checked is None and grp == "dense_w":            # one decode per checkpoint as a sanity check of the column
            try:
                checked = bytes(z.decompress(c, delta_second_data=bytearray(rb))) == a.tobytes()
            except Exception:
                checked = False
    return g, time.perf_counter() - t, checked


def measure(opt, seed, gap, new, old, pidmap, work):
    path = os.path.join(work, "ck.fdls"); res = {}
    for mode, kw in (("delta_norules", {"prev": old, "predict": False}), ("delta_rules", {"prev": old, "predict": True}), ("alone", {})):
        ts = tl = 1e9
        for _ in range(REPS):
            t = time.perf_counter(); size, raw = mlcodec.torch_save(path, new, level=1, **kw); ts = min(ts, time.perf_counter() - t)
            t = time.perf_counter(); back = mlcodec.torch_load(path, prev=kw.get("prev")); tl = min(tl, time.perf_counter() - t)
        ok, nt = same_bits(new, back); del back
        g = {k: [0, 0] for k in GROUPS}
        for e in mlcodec.list_tensors(path):
            k = classify(e["path"], pidmap); g[k][0] += e["coded_bytes"]; g[k][1] += e["raw_bytes"]
        extra = " " + pred_summary(path, pidmap) if mode == "delta_rules" else ""
        os.remove(path)
        if not ok:
            FAILS.append("round trip %s seed %d gap %d %s" % (opt, seed, gap, mode))
        res[mode] = (size, raw, ts, tl, ok)
        out("REC", "size opt=%s seed=%d gap=%d mode=%s total=%s %s raw=%.1fMB save=%.2fs load=%.2fs exact=%s(%d tensors)%s" % (
            opt, seed, gap, mode, pct(size, raw), " ".join("%s=%s" % (k, pct(*g[k])) for k in GROUPS[:5]), raw / 1e6, ts, tl, "yes" if ok else "NO", nt, extra))
    zs = "n/a"
    if ZipNN is not None:
        try:
            g, tz, chk = zipnn_delta(new, old, pidmap); zc = sum(v[0] for v in g.values()); zr = sum(v[1] for v in g.values()); zs = pct(zc, zr)
            out("REC", "size opt=%s seed=%d gap=%d mode=zipnn_delta total=%s %s raw=%.1fMB encode=%.2fs decode_check_one_tensor=%s" % (
                opt, seed, gap, zs, " ".join("%s=%s" % (k, pct(*g[k])) for k in GROUPS[:5]), zr / 1e6, tz, {True: "ok", False: "WRONG", None: "none"}[chk]))
        except Exception as e:
            zs = "n/a"; out("REC", "size opt=%s seed=%d gap=%d mode=zipnn_delta FAILED %s" % (opt, seed, gap, repr(e)[:160]))
    a, b, c = res["delta_norules"], res["delta_rules"], res["alone"]
    out("REC", "sum opt=%s seed=%d gap=%d alone=%s delta_norules=%s delta_rules=%s zipnn_delta=%s | rules vs no rules: size %+.2f%% save %+.0f%% load %+.0f%% | exact=%s" % (
        opt, seed, gap, pct(c[0], c[1]), pct(a[0], a[1]), pct(b[0], b[1]), zs, 100.0 * (b[0] / a[0] - 1), 100.0 * (b[2] / a[2] - 1), 100.0 * (b[3] / a[3] - 1),
        "all" if a[4] and b[4] and c[4] else "NO"))


def rec_run(opt, seed, data, work, stash):
    caps, pidmap, info = train_capture(opt, data, seed)
    out("REC", "train opt=%s seed=%d %s" % (opt, seed, info))
    old = caps[0]; oldl = dict(leaves(old))
    for g in GAPS:
        new = caps[g]; same = {k: [0, 0] for k in GROUPS}
        for path, v in leaves(new):
            k = classify(path, pidmap)
            if k.startswith("emb_"):
                same[k][0] += int((bits(v) == bits(oldl[path])).sum()); same[k][1] += v.numel()
            kind, name = dense_kind(path, pidmap)
            if kind and opt in ("adam", "adamw"):
                stash.setdefault((seed, opt, g), []).append((name, kind, to_np(oldl[path]).copy(), to_np(v).copy()))
        out("REC", "same opt=%s seed=%d gap=%d bit-identical to step s: emb_w=%s emb_m=%s emb_v%s=%s (of %s values per kind)" % (
            opt, seed, g, pct(*same["emb_w"]), pct(*same["emb_m"]), "(sum)" if opt == "adagrad" else "", pct(*same["emb_v"]), mega(same["emb_w"][1])))
        measure(opt, seed, g, new, old, pidmap, work)
        del caps[g], new


def rec_seed(seed, data, work, stash):
    t = time.time()
    try:
        row_stats(data, seed)
    except Exception as e:
        out("REC", "FAILED rows seed=%d: %s" % (seed, repr(e)[:200])); FAILS.append("rows")
    for opt in OPTS:
        tag = "rec seed %d %s" % (seed, opt)
        if over():
            SKIPPED.append(tag); continue
        try:
            rec_run(opt, seed, data, work, stash); RAN.append(tag)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            out("REC", "FAILED opt=%s seed=%d: %s" % (opt, seed, repr(e)[:250])); FAILS.append(tag)
    return time.time() - t


# ------------------------------------------------------------------------------------------------ part 2: affine predictor

def aff_fit(old, new, sample=65536):
    """least squares new ~ a * old + b on a strided sample, in float64; (1, 0) when there is nothing to fit"""
    st = max(1, old.size // sample)
    x = old.reshape(-1)[::st].astype(np.float64); y = new.reshape(-1)[::st].astype(np.float64)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if x.size < 2:
        return np.float32(1.0), np.float32(0.0)
    mx, my = x.mean(), y.mean(); vx = float(((x - mx) ** 2).sum())
    a = float(((x - mx) * (y - my)).sum()) / vx if vx > 0.0 else 1.0
    b = my - a * mx
    a32, b32 = np.float32(a), np.float32(b)
    if not (np.isfinite(a32) and np.isfinite(b32)):
        return np.float32(1.0), np.float32(0.0)
    return a32, b32


def aff_pred(old, a32, b32):
    """what a decoder would compute: two float32 operations per value"""
    p = np.multiply(old, np.float32(a32), dtype=np.float32)
    np.add(p, np.float32(b32), out=p)
    return p


def aff_one(old, new):
    """-> (plain delta bytes, affine bytes incl. 8 for (a, b), a, b, decode exact)"""
    old = np.ascontiguousarray(old, np.float32); new = np.ascontiguousarray(new, np.float32)
    plain = len(mlcodec.compress(new, ref=old, level=1))
    a32, b32 = aff_fit(old, new)
    side = struct.pack("<ff", float(a32), float(b32))                      # all the decoder gets besides `old`
    blob = mlcodec.compress(new, ref=aff_pred(old, a32, b32), level=1)
    a2, b2 = np.frombuffer(side, "<f4")
    back = np.asarray(mlcodec.decompress(blob, "float32", new.shape, ref=aff_pred(old, a2, b2)))
    exact = bool(back.shape == new.shape and np.array_equal(bits(back), bits(new)))
    return plain, len(blob) + len(side), float(a32), float(b32), exact


def aff_report(src, gap, items, also_without=None, top=0):
    """items: (name, kind, old, new). One line per kind; with also_without, a second line without those tensors."""
    per = {}
    for name, kind, old, new in items:
        if new.size < 256:
            continue
        per.setdefault(kind, []).append((name, new.size) + aff_one(old, new))
    for kind in ("w", "m", "v"):
        rows = per.get(kind)
        if not rows:
            continue
        subsets = [(src, rows)]
        if also_without:
            subsets.append((src + "_no_" + also_without, [r for r in rows if also_without not in r[0]]))
        for label, rs in subsets:
            if not rs:
                continue
            n = float(sum(r[1] for r in rs)); p = sum(r[2] for r in rs); a = sum(r[3] for r in rs); b = sum(min(r[2], r[3]) for r in rs)
            ex = all(r[6] for r in rs)
            if not ex:
                FAILS.append("affine decode %s gap %d %s" % (label, gap, kind))
            out("AFF", "src=%s gap=%d kind=%s tensors=%d values=%s plain=%.3f b/v affine=%.3f b/v best_per_tensor=%.3f b/v | affine vs plain %+.2f%% best vs plain %+.2f%% | affine smaller on %d/%d tensors (by >1%%: %d) a_median=%.5f decode_exact=%s"
                % (label, gap, kind, len(rs), mega(n), 8 * p / n, 8 * a / n, 8 * b / n, 100.0 * (a / p - 1), 100.0 * (b / p - 1),
                   sum(r[3] < r[2] for r in rs), len(rs), sum(r[3] < 0.99 * r[2] for r in rs), float(np.median([r[4] for r in rs])), "yes" if ex else "NO"))
        for r in sorted(rows, key=lambda r: r[3] - r[2])[:top]:
            if r[3] < r[2]:
                out("AFF", "top src=%s gap=%d kind=%s tensor=%s values=%s plain=%.3f b/v affine=%.3f b/v (%+.2f%%) a=%.6f b=%.3e"
                    % (src, gap, kind, r[0][-60:], mega(r[1]), 8.0 * r[2] / r[1], 8.0 * r[3] / r[1], 100.0 * (r[3] / r[2] - 1), r[4], r[5]))


def aff_rec(stash, seed):
    for opt in ("adam", "adamw"):
        for g in GAPS:
            items = stash.pop((seed, opt, g), None)
            if not items:
                continue
            try:
                aff_report("rec_mlp_%s_seed%d" % (opt, seed), g, items)
            except Exception as e:
                traceback.print_exc(file=sys.stderr)
                out("AFF", "FAILED src=rec_mlp_%s gap=%d: %s" % (opt, g, repr(e)[:200])); FAILS.append("aff rec %s" % opt)


def load_weights(model, path):
    """the float values stored in a safetensors file into `model`, whatever dtype config.json names; every parameter
    of the model must be in the file. -> (stored float dtypes, number of file entries the model has no place for)"""
    from safetensors.torch import load_file
    sd = load_file(path)
    pn0 = {n for n, _ in model.named_parameters()}
    if "lm_head.weight" in pn0 and "lm_head.weight" not in sd and "embed_out.weight" in sd:   # transformers 5 names Pythia's output head lm_head; the file says embed_out
        sd["lm_head.weight"] = sd.pop("embed_out.weight")
    stored = sorted({str(v.dtype).replace("torch.", "") for v in sd.values() if v.is_floating_point()})
    miss = model.load_state_dict(sd, strict=False)
    pn = {n for n, _ in model.named_parameters()}
    lost = [k for k in miss.missing_keys if k in pn]
    if lost:
        raise RuntimeError("%d parameters are not in the weights file, e.g. %s" % (len(lost), lost[0]))
    return stored, len(miss.unexpected_keys)


def read_text_lines(parquet):
    """the non-empty lines of the `text` column of a parquet file (wikitext)"""
    import pyarrow.parquet as pq
    return [s for s in pq.read_table(parquet, columns=["text"]).column("text").to_pylist() if s and s.strip()]


def tokenize(tok_json, lines, need):
    """token ids of the lines, in order, until at least `need` tokens; raises when the text is too short"""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_json)
    chunks, n = [], 0
    for i in range(0, len(lines), 2000):
        for e in tok.encode_batch(lines[i:i + 2000]):
            chunks.append(np.asarray(e.ids, np.int64)); n += len(e.ids)
        if n >= need:
            break
    if n < need:
        raise RuntimeError("only %d tokens, %d needed" % (n, need))
    return np.concatenate(chunks)


def lm_part(work):
    """pythia-70m continued with AdamW; capture w, m, v of every parameter at s, s+1, s+10, s+100; affine emulation.
    --smoke: the same code on a tiny random model, weights file and tokenizer made on the spot. -> True when it ran"""
    if not (HAVE["transformers"] and HAVE["safetensors"] and HAVE["tokenizers"]):
        if SMOKE:
            out("AFF", "language-model part SKIPPED in this smoke run: transformers / safetensors / tokenizers not all installed in this Python")
            SKIPPED.append("aff language model (smoke, no transformers here)"); return False
        raise RuntimeError("transformers / safetensors / tokenizers missing and pip could not install them: %s" % HAVE)
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    steps = LM_WARM + max(GAPS); need = steps * LM_BATCH * LM_LEN
    d = os.path.join(work, "lm"); os.makedirs(d, exist_ok=True); t = time.time()
    cfg_p, st_p, tok_p, txt_p = (os.path.join(d, f) for f in ("config.json", "model.safetensors", "tokenizer.json", "wiki.parquet"))
    if SMOKE:
        from safetensors.torch import save_file
        from tokenizers import Tokenizer, models, pre_tokenizers
        name = "tiny_random_gpt_neox(smoke)"; V = 2000
        GPTNeoXConfig(vocab_size=V, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=256, max_position_embeddings=128).to_json_file(cfg_p)
        torch.manual_seed(5); src = GPTNeoXForCausalLM(GPTNeoXConfig.from_json_file(cfg_p))
        save_file({k: v.contiguous() for k, v in src.state_dict().items()}, st_p)
        probe = src.gpt_neox.embed_in.weight.detach().clone(); del src
        tk = Tokenizer(models.WordLevel({"w%d" % i: i for i in range(V)}, unk_token="w0")); tk.pre_tokenizer = pre_tokenizers.Whitespace(); tk.save(tok_p)
        z = (np.random.default_rng(3).zipf(1.2, need + 40) - 1) % V
        lines = [" ".join("w%d" % x for x in z[i:i + 40]) for i in range(0, need + 40, 40)]
    else:
        name = "pythia70m"
        base = "%s/%s/resolve/%s/" % (HF, PYTHIA, PYTHIA_REV)
        download(base + "config.json", cfg_p)
        download(base + "tokenizer.json", tok_p)
        download(base + "model.safetensors", st_p, PYTHIA_BYTES)
        download(WIKI_URL, txt_p)
        if not HAVE["pyarrow"]:
            raise RuntimeError("pyarrow missing")
        lines = read_text_lines(txt_p)
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(GPTNeoXConfig.from_json_file(cfg_p))
    stored, unexpected = load_weights(model, st_p)
    if SMOKE and not torch.equal(model.gpt_neox.embed_in.weight.detach(), probe):
        raise RuntimeError("smoke: the weights read back are not the weights written")
    ids = tokenize(tok_p, lines, need)
    out("AFF", "lm loaded %s stored_dtypes=%s params=%s file_entries_without_a_place=%d | %d tokens used of %d lines | %.0fs"
        % (name if SMOKE else "%s@%s + wikitext-2-raw-v1 train" % (PYTHIA, PYTHIA_REV), "+".join(stored), mega(sum(p.numel() for p in model.parameters())), unexpected, need, len(lines), time.time() - t))
    shutil.rmtree(d, ignore_errors=True)
    model = model.float(); model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in named], lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
    want = {LM_WARM: 0}; want.update({LM_WARM + g: g for g in GAPS})
    caps, losses = {}, []; t0 = time.time()
    for step in range(steps):
        x = torch.from_numpy(ids[step * LM_BATCH * LM_LEN:(step + 1) * LM_BATCH * LM_LEN].reshape(LM_BATCH, LM_LEN))
        loss = model(input_ids=x, labels=x).loss
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item())
        if step + 1 in want:
            caps[want[step + 1]] = {n: (p.detach().numpy().copy(), opt.state[p]["exp_avg"].numpy().copy(), opt.state[p]["exp_avg_sq"].numpy().copy()) for n, p in named}
    out("AFF", "lm train src=%s AdamW lr=1e-4 betas=(0.9,0.95) wd=0.01 fresh optimizer state, steps=%d batch=%dx%d tokens s=%d s/step=%.2f loss first5=%.3f at_s=%.3f last5=%.3f tensors=%d"
        % (name, steps, LM_BATCH, LM_LEN, LM_WARM, (time.time() - t0) / steps, float(np.mean(losses[:5])), float(np.mean(losses[LM_WARM - 5:LM_WARM])), float(np.mean(losses[-5:])), len(named)))
    del model, opt
    for g in GAPS:
        items = []
        for n in caps[0]:
            for j, kind in enumerate(("w", "m", "v")):
                items.append((n, kind, caps[0][n][j], caps[g][n][j]))
        aff_report(name, g, items, also_without="embed_in", top=2)
        del caps[g]
    return True


# ------------------------------------------------------------------------------------------------ main

def main():
    env_work = os.environ.get("WORK")
    work = os.path.join(env_work, "recjob_%d" % os.getpid()) if env_work else tempfile.mkdtemp(prefix="recjob_")
    os.makedirs(work, exist_ok=True)
    out("REC", "machine: %s | torch %s (%d threads) | numpy %s | mlcodec %s | zipnn %s | missing: %s | %s" % (
        machine(), torch.__version__, torch.get_num_threads(), np.__version__, mlcodec.__version__, "yes" if ZipNN is not None else "no",
        ",".join(m for m, ok in HAVE.items() if not ok) or "nothing", "SMOKE" if SMOKE else "REAL JOB"))
    out("REC", "config: warm-up s=%d batch=%d gaps=%s dim=%d mlp=%s max_table_rows=%d level=1 (compact) rules switch = torch_save(predict=True/False) timing reps=%d budget=%.0f min"
        % (WARM, BATCH, "/".join(map(str, GAPS)), DIM, "x".join(map(str, HIDDEN)), MAXROWS, REPS, BUDGET / 60))
    stash, data, seed_time, seeds = {}, None, None, 0
    try:
        if SMOKE:
            try:
                parquet_selftest(work)
            except Exception as e:
                out("REC", "FAILED selftest parquet parser: %s" % repr(e)[:200]); FAILS.append("parquet selftest")
        try:
            data = None if os.environ.get("REC_ONLY_LM") else load_data(work)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            out("REC", "FAILED data (no synthetic fallback, Part 1 not run): %s" % repr(e)[:260]); FAILS.append("data")
        if os.environ.get("REC_ONLY_LM"): data = None; SKIPPED.append("part 1 (REC_ONLY_LM)")
        if data is not None:
            seed_time = rec_seed(0, data, work, stash); seeds = int(any(t.startswith("rec seed 0 ") for t in RAN))
            aff_rec(stash, 0)
        if over():
            SKIPPED.append("aff language model")
        else:
            try:
                if lm_part(work):
                    RAN.append("aff language model")
            except Exception as e:
                traceback.print_exc(file=sys.stderr)
                out("AFF", "FAILED language-model part: %s" % repr(e)[:260]); FAILS.append("aff language model")
        for seed in (1, 2):
            if data is None:
                break
            if SMOKE and not os.environ.get("REC_SMOKE_SEEDS"):
                SKIPPED.append("rec seed %d (smoke runs one seed)" % seed); continue
            if elapsed() + 1.1 * seed_time > BUDGET:
                SKIPPED.append("rec seed %d (one seed takes %.1f min)" % (seed, seed_time / 60)); continue
            rec_seed(seed, data, work, stash); seeds += int(any(t.startswith("rec seed %d " % seed) for t in RAN))
            aff_rec(stash, seed)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out("REC", "done: seeds run=%d | parts run=%d | skipped=%s | failures=%s | %.1f min" % (
        seeds, len(RAN), "; ".join(SKIPPED) or "none", "; ".join(FAILS) or "none", elapsed() / 60))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
