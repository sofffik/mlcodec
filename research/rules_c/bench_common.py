"""Shared pieces of the whole-number-rule jobs on the free runner (rules_job.py): timing, the competitors, the row format.

Every codec is run in this process (or through its own command-line tool where that is the only way to get threads),
on the same bytes, and every result is decoded and compared with the input before its row is printed.

What "1 thread" and "4 threads" mean for each row:
  ours       mlcodec.rules with threads=1 / threads=4 (a thread pool over columns, fields or pieces; C code under it)
  pcodec     the Python binding, one call per column or field; 4 threads = the same calls on a pool of 4 threads
  zstd -19   python-zstandard, threads=0 (in the caller) / threads=4 (its own workers); decoding has no thread option
  xz -9e     1 thread: Python's lzma (liblzma). 4 threads: the `xz` tool, -T4, through pipes
  parquet    pyarrow, zstd, use_threads False / True (with 4 CPUs)
Speed is megabytes of ORIGINAL data per second, best of up to three runs (one run when a run takes over 20 s).
"""
import hashlib, io, lzma, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

OUT = []                                           # every printed row, for the results file


def say(s=""):
    print(s, flush=True); OUT.append(s)


def machine():
    cpu = "?"
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip(); break
    except OSError:
        import platform; cpu = platform.processor()
    return "%s, %d logical CPUs" % (cpu, os.cpu_count() or 1)


def best(f, reps=3, slow=20.0):
    """(seconds of the fastest run, its result); a run over `slow` seconds is not repeated"""
    t, out = 1e18, None
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); dt = time.perf_counter() - t0
        if dt < t:
            t, out = dt, r
        if dt > slow:
            break
    return t, out


def pmap(f, items, threads):
    if threads <= 1 or len(items) < 2:
        return [f(x) for x in items]
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(f, items))


def row(data, codec, threads, raw, size, values, te, td, exact, note=""):
    say("ROW | %-34s | %-44s | %d | %12d | %7.3f %% | %7.3f bits | enc %8.2f MB/s | dec %8.2f MB/s | %s%s"
        % (data, codec, threads, size, 100.0 * size / raw, 8.0 * size / values, raw / 1e6 / te if te else float("nan"), raw / 1e6 / td if td else float("nan"),
           "exact" if exact else "NOT EXACT", (" | " + note) if note else ""))


def run(data, codec, threads, raw, values, enc, dec, same, note="", reps=3):
    """time enc() and dec(blob); `same(decoded)` must be true. Returns the coded size."""
    te, blob = best(enc, reps); td, back = best(lambda: dec(blob), reps)
    size = sum(len(b) for b in blob) if isinstance(blob, (list, tuple)) else len(blob)
    row(data, codec, threads, raw, size, values, te, td, bool(same(back)), note)
    return size


# ---------------------------------------------------------------- competitors
def zstd19(data, raw_bytes, values, threads_list=(1, 4), level=19):
    import zstandard
    for t in threads_list:
        c = zstandard.ZstdCompressor(level=level, threads=0 if t == 1 else t)
        run(data, "zstd -%d" % level, t, len(raw_bytes), values, lambda: c.compress(raw_bytes), lambda b: zstandard.ZstdDecompressor().decompress(b, max_output_size=len(raw_bytes)),
            lambda o: o == raw_bytes, "decoding has no thread option" if t > 1 else "")


def xz9e(data, raw_bytes, values, threads_list=(1, 4)):
    for t in threads_list:
        if t == 1:
            run(data, "xz -9e", 1, len(raw_bytes), values, lambda: lzma.compress(raw_bytes, preset=9 | lzma.PRESET_EXTREME), lzma.decompress, lambda o: o == raw_bytes)
        else:
            try:
                run(data, "xz -9e -T%d (tool)" % t, t, len(raw_bytes), values, lambda: subprocess.run(["xz", "-9e", "-T%d" % t, "-c"], input=raw_bytes, capture_output=True, check=True).stdout,
                    lambda b: subprocess.run(["xz", "-dc", "-T%d" % t], input=b, capture_output=True, check=True).stdout, lambda o: o == raw_bytes, "one block under 192 MiB: the tool cannot split it")
            except (OSError, subprocess.CalledProcessError) as e:
                say("SKIP | %s | xz tool with threads: %s" % (data, type(e).__name__))


def pco_one(a, level=8, mode=None, delta=None):
    from pcodec import ChunkConfig, standalone
    kw = {"compression_level": level}
    if mode is not None: kw["mode_spec"] = mode
    if delta is not None: kw["delta_spec"] = delta
    return standalone.simple_compress(np.ascontiguousarray(a), ChunkConfig(**kw))


def pcodec(data, units, raw, values, name="pcodec (auto, level 8)", level=8, modes=None, threads_list=(1, 4)):
    """units: list of numpy arrays (columns or fields); modes: None or one pcodec ModeSpec per unit"""
    from pcodec import standalone
    jobs = list(zip(units, modes if modes is not None else [None] * len(units)))
    size = None
    for t in threads_list:
        size = run(data, name, t, raw, values, lambda: pmap(lambda j: pco_one(j[0], level, j[1]), jobs, t), lambda bl: pmap(standalone.simple_decompress, bl, t),
                   lambda outs: all(o.tobytes() == np.ascontiguousarray(u).tobytes() for o, u in zip(outs, units)))
    return size


def parquet_zstd(data, table2d, names, values, threads_list=(1, 4)):
    try:
        import pyarrow as pa, pyarrow.parquet as pq
    except ImportError:
        say("SKIP | %s | parquet: pyarrow missing" % data); return
    tb = pa.table({n: table2d[:, j] for j, n in enumerate(names)}); raw = table2d.nbytes
    for t in threads_list:
        pa.set_cpu_count(t); pa.set_io_thread_count(t)

        def enc():
            buf = io.BytesIO(); pq.write_table(tb, buf, compression="zstd", use_dictionary=True); return buf.getvalue()
        run(data, "Parquet + zstd (pyarrow defaults)", t, raw, values, enc, lambda b: pq.read_table(io.BytesIO(b), use_threads=t > 1),
            lambda o: all(np.asarray(o.column(n)).tobytes() == np.ascontiguousarray(table2d[:, j]).tobytes() for j, n in enumerate(names)))


# ---------------------------------------------------------------- downloads
def fetch(url, path, tries=4):
    """download with curl; returns the path, raises SystemExit when the file cannot be had (a job never skips data)"""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for k in range(tries):
        r = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-m", "900", "-o", path + ".part", url])
        if r.returncode == 0 and os.path.getsize(path + ".part") > 0:
            os.replace(path + ".part", path); return path
        time.sleep(5 * (k + 1))
    raise SystemExit("DOWNLOAD FAILED: " + url)


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]
