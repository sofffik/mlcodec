"""Channel-graph coder (chg.c) on public many-channel recordings, on the free runner: size, speed, real-time factor.

usage: python chg_job.py            results: stdout and chg_results.txt
Recordings, fetched here by range request (nothing is stored in the repository):
  Allen Institute "Visual Coding - Neuropixels" raw data (public S3 bucket allen-brain-observatory): the spike band of
  one probe in each of three sessions (384 channels, int16, 30 kHz; 10 s taken 30 minutes into the recording), and the
  LFP band of the first (384 channels, 2.5 kHz, 60 s);
  PhysioNet EEG: CHB-MIT chb01_01 (23 channels, 256 Hz, one hour), EEG Motor Movement S001R03 (64 channels, 160 Hz).
Competitors, each on the same samples: FLAC (ffmpeg, level 12), TTA (ffmpeg), WavPack (-hh), mtscomp (the format the
International Brain Laboratory stores its probes in), zstd -19, xz -9e. FLAC, TTA and WavPack take at most 8 (or a few
hundred) channels, so they get the recording as ONE mono stream, channel after channel - as in the study.
With CHG_SMOKE=1 the job runs on a made-up recording and skips the tools that are missing: plumbing only.
"""
import os, struct, subprocess, sys, time, urllib.request, xml.etree.ElementTree as ET
import numpy as np

SMOKE = os.environ.get("CHG_SMOKE") == "1"
WORK = os.environ.get("WORK", "work")
CHG = os.environ.get("CHG_BIN", "./chg")
OUT = []
S3 = "https://allen-brain-observatory.s3.us-west-2.amazonaws.com/"


def say(s=""):
    print(s, flush=True); OUT.append(s)


def get_range(url, start, length, path):
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, start + length - 1)})
            data = urllib.request.urlopen(req, timeout=900).read()
            if len(data) == length:
                open(path, "wb").write(data); return path
        except Exception as e:
            err = e
        time.sleep(5 * (k + 1))
    raise SystemExit("DOWNLOAD FAILED: %s (%s)" % (url, err if "err" in dir() else "short read"))


def s3_keys(prefix, suffix):
    """keys under a prefix of the public bucket that end with `suffix`, with their sizes"""
    xml = urllib.request.urlopen(S3 + "?list-type=2&prefix=" + prefix + "&max-keys=200", timeout=120).read()
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    return [(c.find("s:Key", ns).text, int(c.find("s:Size", ns).text)) for c in ET.fromstring(xml).findall("s:Contents", ns) if c.find("s:Key", ns).text.endswith(suffix)]


def edf(path):
    """an EDF file -> (int16 array [T][C], sample rate, labels); signals of another rate than the first (and the
    annotation signal of EDF+) are left out"""
    b = open(path, "rb").read(); ns = int(b[252:256]); hb = int(b[184:192]); nrec = int(b[236:244]); dur = float(b[244:252])
    f = lambda off, w: [b[256 + off * ns + i * w:256 + off * ns + (i + 1) * w].decode("latin1").strip() for i in range(ns)]
    labels = f(0, 16); spr = [int(x) for x in [b[256 + 216 * ns + i * 8:256 + 216 * ns + (i + 1) * 8] for i in range(ns)]]
    rec = np.frombuffer(b[hb:hb + nrec * 2 * sum(spr)], "<i2").reshape(nrec, sum(spr)); offs = np.cumsum([0] + spr)
    keep = [i for i in range(ns) if spr[i] == spr[0] and "Annotations" not in labels[i]]
    x = np.stack([rec[:, offs[i]:offs[i + 1]].reshape(-1) for i in keep], axis=1)
    return np.ascontiguousarray(x), spr[0] / dur, [labels[i] for i in keep]


def run(cmd, **kw):
    t0 = time.perf_counter(); r = subprocess.run(cmd, capture_output=True, **kw); return time.perf_counter() - t0, r


def have(tool):
    from shutil import which
    return which(tool) is not None


def row(tag, codec, size, n, te, td, dur, note=""):
    say("ROW | %-44s | %-40s | %11d | %7.4f bits | enc %8.2f s | dec %8.2f s | real time x %6.2f / %6.2f%s"
        % (tag, codec, size, 8.0 * size / n, te, td, dur / te if te else float("nan"), dur / td if td else float("nan"), (" | " + note) if note else ""))


def bench(tag, x, rate):
    diag(tag, x)
    if os.environ.get("CHG_DIAG_ONLY") == "1":
        ranks_try(tag, x, rate)
        return
    """x: int16 [T][C]"""
    T, C = x.shape; n = T * C; dur = T / rate; raw = os.path.join(WORK, "x.raw"); x.tofile(raw)
    cm = os.path.join(WORK, "chmajor.raw"); np.ascontiguousarray(x.T).tofile(cm)                 # channel after channel, for the mono coders
    say("%s: %d samples x %d channels, int16, %.0f Hz, %.1f s, %.1f MB" % (tag, T, C, rate, dur, n * 2 / 1e6))
    for name, args in (("chg: 8 own taps, 4 neighbours, 4 groups, 1 thread", "8 4 1024 4 1 1"), ("chg: the same on 4 threads", "8 4 1024 4 4 1"),
                       ("chg: no neighbours (graph off), 4 threads", "8 0 1024 4 4 1"), ("chg: 1 group (the lab's form), 1 thread", "8 4 1024 1 1 1"),
                       ("chg: sums updated every 2nd sample, 4 threads", "8 4 1024 4 4 2")):
        t, r = run([CHG, "bench", raw, str(C), "16"] + args.split()); o = r.stdout.decode()
        if "BIT-EXACT" not in o:
            say("FAIL | %s | %s | %s" % (tag, name, (o + r.stderr.decode())[:200])); continue
        d = dict(p.split("=") for p in o.split() if "=" in p)
        row(tag, name, int(d["bytes"]), n, float(d["enc_s"]), float(d["dec_s"]), dur)
    ar = str(int(round(rate))) if rate >= 1000 else "8000"                                        # the mono coders need a rate they accept; it changes nothing
    for name, ext, enc in (("FLAC (ffmpeg, level 12), one mono stream", "flac", ["-c:a", "flac", "-compression_level", "12"]), ("TTA (ffmpeg), one mono stream", "tta", ["-c:a", "tta"])):
        if not have("ffmpeg"):
            say("SKIP | %s | %s: ffmpeg missing" % (tag, name)); continue
        o = os.path.join(WORK, "o." + ext); back = os.path.join(WORK, "back.raw")
        te, r = run(["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", ar, "-ac", "1", "-i", cm] + enc + [o])
        td, r2 = run(["ffmpeg", "-y", "-loglevel", "error", "-i", o, "-f", "s16le", "-c:a", "pcm_s16le", back])
        ok = r.returncode == 0 and r2.returncode == 0 and open(back, "rb").read() == open(cm, "rb").read()
        row(tag, name, os.path.getsize(o) if r.returncode == 0 else 0, n, te, td, dur, "" if ok else "NOT EXACT or failed: " + r.stderr.decode()[:80])
    if have("wavpack") and have("wvunpack"):
        o = os.path.join(WORK, "o.wv"); back = os.path.join(WORK, "back.raw")
        te, r = run(["wavpack", "-hh", "-q", "-y", "--raw-pcm=%s,16s,1,le" % ar, cm, "-o", o]); td, r2 = run(["wvunpack", "-q", "-y", "--raw", o, "-o", back])
        ok = r.returncode == 0 and r2.returncode == 0 and open(back, "rb").read() == open(cm, "rb").read()
        row(tag, "WavPack -hh, one mono stream", os.path.getsize(o) if r.returncode == 0 else 0, n, te, td, dur, "" if ok else "NOT EXACT or failed: " + r.stderr.decode()[:80])
    else:
        say("SKIP | %s | WavPack: tool missing" % tag)
    try:
        import mtscomp
        o = os.path.join(WORK, "o.cbin"); om = os.path.join(WORK, "o.ch")
        t0 = time.perf_counter(); mtscomp.compress(raw, o, om, sample_rate=rate, n_channels=C, dtype=np.int16, n_threads=1, check_after_compress=False); te = time.perf_counter() - t0
        t0 = time.perf_counter(); back = mtscomp.decompress(o, om)[:]; td = time.perf_counter() - t0
        row(tag, "mtscomp (its defaults: 1 s chunks, zlib)", os.path.getsize(o) + os.path.getsize(om), n, te, td, dur, "" if np.array_equal(back, x) else "NOT EXACT")
    except ImportError:
        say("SKIP | %s | mtscomp: module missing" % tag)
    b = x.tobytes()
    try:
        import zstandard
        t0 = time.perf_counter(); z = zstandard.ZstdCompressor(level=19).compress(b); te = time.perf_counter() - t0
        t0 = time.perf_counter(); ok = zstandard.ZstdDecompressor().decompress(z, max_output_size=len(b)) == b; td = time.perf_counter() - t0
        row(tag, "zstd -19 on the samples as they are", len(z), n, te, td, dur, "" if ok else "NOT EXACT")
    except ImportError:
        say("SKIP | %s | zstd: module missing" % tag)
    if len(b) <= 120 << 20:
        import lzma
        t0 = time.perf_counter(); z = lzma.compress(b, preset=9 | lzma.PRESET_EXTREME); te = time.perf_counter() - t0
        t0 = time.perf_counter(); ok = lzma.decompress(z) == b; td = time.perf_counter() - t0
        row(tag, "xz -9e on the samples as they are", len(z), n, te, td, dur, "" if ok else "NOT EXACT")


def h0(v):
    """order-0 entropy in bits of an integer array"""
    _, c = np.unique(v, return_counts=True); q = c / c.sum(); return float(-(q * np.log2(q)).sum())


def diag(tag, x):
    """why does the per-channel level reduction fail on a long stretch? measured, not coded"""
    xi = x.astype(np.int64); T, C = xi.shape
    g = np.gcd.reduce(np.abs(np.diff(xi, axis=0)), axis=0)
    vals, cnt = np.unique(g, return_counts=True)
    say("DIAG | %s | gcd of each channel's differences over %d samples: %s" % (tag, T, ", ".join("%d: %d ch" % (v, c) for v, c in zip(vals, cnt))))
    blk = 1000; nb = T // blk
    gb = np.gcd.reduce(np.abs(np.diff(xi[:nb * blk].reshape(nb, blk, C), axis=1)), axis=1)
    say("DIAG | %s | gcd per block of %d samples: share of (block, channel) with gcd 12: %.3f, with 6: %.3f, 3: %.3f, 4: %.3f, 2: %.3f, 1: %.3f" % (tag, blk, *(float(np.mean(gb == k)) for k in (12, 6, 3, 4, 2, 1))))
    same_prev = float(np.mean(xi[1:] == xi[:-1])); const = int(np.sum(xi.std(axis=0) == 0))
    rows = np.ascontiguousarray(x).view(np.dtype((np.void, x.shape[1] * x.dtype.itemsize))).ravel()
    _, first = np.unique(rows, return_index=True); dup_rows = 1.0 - first.size / T
    cols = np.ascontiguousarray(x.T).view(np.dtype((np.void, T * x.dtype.itemsize))).ravel()
    dup_cols = C - np.unique(cols).size
    hx = np.mean([h0(xi[:, c]) for c in range(0, C, max(1, C // 32))]); hd = np.mean([h0(np.diff(xi[:, c])) for c in range(0, C, max(1, C // 32))])
    nd = np.mean([np.unique(xi[:, c]).size for c in range(0, C, max(1, C // 32))])
    say("DIAG | %s | repeats: sample equal to the previous one %.3f; constant channels %d; time steps that repeat an earlier one exactly %.4f; channels identical to another %d" % (tag, same_prev, const, dup_rows, dup_cols))
    say("DIAG | %s | per channel (32 sampled): distinct values %.0f, order-0 entropy of samples %.2f bits, of first differences %.2f bits" % (tag, nd, hx, hd))
    for D in (12, 6, 4, 3, 2):
        r = xi % D; ref = int(np.argmax(xi.std(axis=0)))
        d = (r - r[:, [ref]]) % D
        frac = np.array([np.bincount(d[:, c], minlength=D).max() / T for c in range(C)])
        good = frac >= 0.999
        say("DIAG | %s | mod %2d against channel %d at the same time: per-channel constant on median %.4f of the samples; channels at 99.9 %%: %d of %d" % (tag, D, ref, float(np.median(frac)), int(good.sum()), C))
        if D == 12 and good.sum() > C // 2:
            a = np.array([np.bincount(d[:, c], minlength=D).argmax() for c in range(C)])
            ok = (d == a[None, :]) | ~good[None, :]
            rt = r[:, ref]
            L = (xi - rt[:, None] - a[None, :]) // D
            sel = good
            dx = np.diff(xi[:, sel], axis=0).ravel(); dl = np.diff(L[:, sel], axis=0).ravel()
            say("DIAG | %s | common time residue mod 12: samples breaking it on the good channels %d; residue series entropy %.2f bits a time step (%.4f a sample); first differences: samples %.2f bits, levels %.2f bits (order 0)" % (tag, int((~ok).sum()), h0(rt), h0(rt) / C, h0(dx), h0(dl)))


def ranks_try(tag, x, rate):
    """each channel as ranks in its own sorted distinct values (dictionary per channel), then chg on the ranks"""
    if not os.path.exists(CHG):
        say("SKIP | %s | ranks: no chg binary" % tag); return
    T, C = x.shape; n = T * C; dur = T / rate
    t0 = time.perf_counter(); rk = np.empty_like(x); dics = []
    for c in range(C):
        u, inv = np.unique(x[:, c], return_inverse=True); rk[:, c] = inv.astype(np.int16); dics.append(u)
    dic = np.concatenate([np.array([len(u)], np.int64)] + [np.diff(u.astype(np.int64), prepend=0) for u in dics]).astype(np.int32)
    import zlib
    db = zlib.compress(dic.tobytes(), 9); tr = time.perf_counter() - t0
    back = np.empty_like(x)
    for c in range(C): back[:, c] = dics[c][rk[:, c]]
    if not np.array_equal(back, x):
        say("FAIL | %s | ranks do not rebuild the samples" % tag); return
    hr = np.mean([h0(rk[:, c]) for c in range(0, C, max(1, C // 32))]); hrd = np.mean([h0(np.diff(rk[:, c].astype(np.int64))) for c in range(0, C, max(1, C // 32))])
    say("DIAG | %s | ranks: distinct values a channel %.0f, dictionaries %d bytes (%.4f bits a sample); order-0 of ranks %.2f, of rank differences %.2f bits" % (tag, np.mean([len(u) for u in dics]), len(db), 8 * len(db) / n, hr, hrd))
    raw = os.path.join(WORK, "rk.raw"); rk.tofile(raw)
    for name, args in (("chg on per-channel ranks: 8 own taps, 4 neighbours, 4 groups, 4 threads", "8 4 1024 4 4 1"), ("chg on per-channel ranks, no predictor taps of its own (0 taps), 4 threads", "0 4 1024 4 4 1"),
                       ("chg on per-channel ranks, 1 thread", "8 4 1024 4 1 1")):
        t, r = run([CHG, "bench", raw, str(C), "16"] + args.split()); o = r.stdout.decode()
        if "BIT-EXACT" not in o:
            say("FAIL | %s | %s | %s" % (tag, name, (o + r.stderr.decode())[:200])); continue
        d = dict(p.split("=") for p in o.split() if "=" in p)
        row(tag, name + " (+ dictionaries)", int(d["bytes"]) + len(db), n, float(d["enc_s"]) + tr, float(d["dec_s"]), dur)


def main():
    os.makedirs(WORK, exist_ok=True)
    cpu = "?"
    try:
        cpu = [ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")][0]
    except Exception:
        pass
    say("JOB chgraph%s | %s, %d logical CPUs" % (" (SMOKE: plumbing only)" if SMOKE else "", cpu, os.cpu_count() or 1))
    t0 = time.time()
    if SMOKE:
        r = np.random.default_rng(1); T, C = 20000, 48; common = np.cumsum(r.standard_normal((T, 1)) * 30, axis=0)
        x = np.clip(common * r.uniform(0.5, 1.5, (1, C)) + r.standard_normal((T, C)) * 12, -32000, 32000).astype(np.int16)
        bench("made-up recording", x, 30000.0)
    else:
        xml = urllib.request.urlopen(S3 + "?list-type=2&prefix=visual-coding-neuropixels/raw-data/&delimiter=/&max-keys=60", timeout=120).read()
        ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
        sessions = [p.find("s:Prefix", ns).text for p in ET.fromstring(xml).findall("s:CommonPrefixes", ns)]
        if len(sessions) < 12:
            raise SystemExit("Allen bucket: %d sessions listed, expected dozens" % len(sessions))
        first = None
        for si in (0, len(sessions) // 2, len(sessions) - 1):           # three sessions spread over the list: other animals, other days
            keys = s3_keys(sessions[si], "spike_band.dat")
            if not keys:
                raise SystemExit("no spike_band.dat under " + sessions[si])
            key, size = keys[len(keys) // 2]                          # a probe from the middle of the session's list
            rec = 384 * 2
            if size % rec:
                raise SystemExit("%s: %d bytes is not a whole number of 384-channel samples" % (key, size))
            p = get_range(S3 + key, 1800 * 30000 * rec, 300000 * rec, os.path.join(WORK, "ap.bin"))
            bench("Allen Neuropixels spike band %s" % "/".join(key.split("/")[2:4]), np.fromfile(p, "<i2").reshape(-1, 384), 30000.0)
            first = first or key
        lkey = first.replace("spike_band.dat", "lfp_band.dat")
        p = get_range(S3 + lkey, 600 * 2500 * 768, 150000 * 768, os.path.join(WORK, "lfp.bin"))
        bench("Allen Neuropixels LFP band %s" % "/".join(lkey.split("/")[2:4]), np.fromfile(p, "<i2").reshape(-1, 384), 2500.0)
        for tag, url in (("EEG CHB-MIT chb01_01", "https://physionet.org/files/chbmit/1.0.0/chb01/chb01_01.edf"), ("EEG Motor Movement S001R03", "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R03.edf")):
            p = os.path.join(WORK, "e.edf"); subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-m", "900", "-o", p, url], check=True)
            x, rate, labels = edf(p); bench("%s (%d channels)" % (tag, x.shape[1]), x, rate)
    say("JOB DONE chgraph in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    try:
        main()
    finally:
        open("chg_results.txt", "w").write("\n".join(OUT) + "\n")
