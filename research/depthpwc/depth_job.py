"""The "same as neighbour" depth-camera coder (pwc.c) on public RealSense recordings, on the free runner.

usage: python depth_job.py           results: stdout and depth_results.txt
Clips (Intel's public RealSense sample recordings, fetched here): stairs.bag (the study's clip), outdoors.bag,
depth_under_water.bag, and the bags inside d435i_sample_data.zip. Depth frames are read with `rosbags` exactly as the
study did (sensing/realsense_extract.py). At most MAXF frames of a clip are used.
Ours: frames -> level indices (0 = hole, else the rank of the depth value among the clip's distinct values), cut into
groups of GROUP frames; every group is one pwc stream with its own statistics, coded on a pool of threads; the level
table is stored as differences. Competitors on the same frames: JPEG-XL lossless (cjxl -d 0, effort 7 and 9; effort 9
on the first E9F frames only, it runs at 0.1 megapixel a second), PNG 16-bit (Pillow), zstd -19 per frame.
With DEPTH_SMOKE=1: a made-up clip, tools that are missing are skipped - plumbing only.
"""
import ctypes, io, os, struct, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SMOKE = os.environ.get("DEPTH_SMOKE") == "1"
WORK = os.environ.get("WORK", "work")
LIB = os.environ.get("PWC_LIB", "./libpwc.so")
MAXF, E9F, GROUP = (6, 2, 2) if SMOKE else (120, 24, 8)
BASE = "https://librealsense.realsenseai.com/rs-tests/TestData/"
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


L = ctypes.CDLL(LIB)
L.pwc_enc.restype = ctypes.c_size_t; L.pwc_enc.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
L.pwc_dec.restype = ctypes.c_int; L.pwc_dec.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]


def varints(a):
    out = bytearray()
    for v in a.tolist():
        while v >= 128:
            out.append((v & 127) | 128); v >>= 7
        out.append(v)
    return bytes(out)


def ours_encode(frames, threads, group=GROUP):
    """uint16 [F][H][W] -> bytes: header, level table, one pwc stream per group of frames"""
    F, H, W = frames.shape
    levels = np.unique(frames[frames > 0]).astype(np.int64)
    idx = np.where(frames > 0, np.searchsorted(levels, frames) + 1, 0).astype(np.int64)
    cuts = list(range(0, F, group))

    def one(c):
        part = np.ascontiguousarray(idx[c:c + group]); buf = np.empty(part.size * 3 + 1024, np.uint8)
        n = L.pwc_enc(part.ctypes.data, part.shape[0], H, W, buf.ctypes.data, buf.size)
        if not n:
            raise RuntimeError("pwc_enc failed")
        return buf[:n].tobytes()
    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(one, cuts))
    tab = varints(np.diff(levels, prepend=0))
    return b"PWC1" + struct.pack("<IIIIII", F, H, W, group, levels.size, len(tab)) + tab + b"".join(struct.pack("<Q", len(p)) for p in parts) + b"".join(parts)


def ours_decode(blob, threads):
    F, H, W, group, nlev, tl = struct.unpack("<IIIIII", blob[4:28]); p = 28
    lv = []; v = sh = 0
    for b in blob[p:p + tl]:
        v |= (b & 127) << sh; sh += 7
        if b < 128:
            lv.append(v); v = sh = 0
    levels = np.cumsum(np.array(lv, np.int64)); p += tl
    cuts = list(range(0, F, group)); lens = struct.unpack("<%dQ" % len(cuts), blob[p:p + 8 * len(cuts)]); p += 8 * len(cuts)
    offs = [p]
    for ln in lens: offs.append(offs[-1] + ln)
    src = np.frombuffer(blob, np.uint8); out = np.zeros((F, H, W), np.int64)

    def one(k):
        part = out[cuts[k]:cuts[k] + group]
        if L.pwc_dec(src.ctypes.data + offs[k], lens[k], part.shape[0], H, W, part.ctypes.data):
            raise RuntimeError("pwc_dec failed")
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, range(len(cuts))))
    return np.where(out > 0, levels[np.clip(out - 1, 0, max(nlev - 1, 0))] if nlev else 0, 0).astype(np.uint16)


def read_bag(path, maxf):
    from pathlib import Path
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS1_NOETIC); frames = []
    with Reader(Path(path)) as r:
        conns = [c for c in r.connections if "Depth" in c.topic and c.topic.endswith("/image/data")]
        if len(conns) != 1:
            raise SystemExit("%s: %d depth image topics: %s" % (path, len(conns), [c.topic for c in r.connections][:8]))
        for conn, t, raw in r.messages(connections=conns):
            m = ts.deserialize_ros1(raw, conn.msgtype)
            if m.encoding.lower() not in ("mono16", "16uc1", "z16"):
                raise SystemExit("%s: depth encoding %s" % (path, m.encoding))
            frames.append(np.frombuffer(bytes(m.data), "<u2").reshape(m.height, m.step // 2)[:, :m.width].copy())
            if len(frames) >= maxf:
                break
    return np.stack(frames)


def have(tool):
    from shutil import which
    return which(tool) is not None


def row(tag, codec, size, npx, te, td, note=""):
    say("ROW | %-34s | %-46s | %11d | %7.4f bits/px | enc %8.2f Mpx/s | dec %8.2f Mpx/s%s" % (tag, codec, size, 8.0 * size / npx, npx / 1e6 / te if te else float("nan"), npx / 1e6 / td if td else float("nan"), (" | " + note) if note else ""))


def bench(tag, fr):
    F, H, W = fr.shape; npx = fr.size
    say("%s: %d frames of %d x %d uint16, %.1f megapixels, %d distinct depth values, %.1f %% holes" % (tag, F, W, H, npx / 1e6, np.unique(fr).size, 100 * float((fr == 0).mean())))
    v = fr > 0; vt = v[1:] & v[:-1]; vl = v[:, :, 1:] & v[:, :, :-1]; vu = v[:, 1:] & v[:, :-1]
    say("DIAG | %s | of valid pixel pairs, equal: to the same pixel one frame back %.3f, to the left neighbour %.3f, to the one above %.3f; holes that stay holes %.3f" % (
        tag, float((fr[1:] == fr[:-1])[vt].mean()), float((fr[:, :, 1:] == fr[:, :, :-1])[vl].mean()), float((fr[:, 1:] == fr[:, :-1])[vu].mean()), float((~v[1:] & ~v[:-1]).sum() / max(1, (~v[:-1]).sum()))))
    if os.environ.get("DEPTH_DIAG_ONLY") == "1":
        return
    for name, th, grp in (("ours: groups of %d frames, 1 thread" % GROUP, 1, GROUP), ("ours: groups of %d frames, 4 threads" % GROUP, 4, GROUP), ("ours: one group (statistics kept over the clip), 1 thread", 1, F), ("ours: one frame a group, 4 threads", 4, 1)):
        t0 = time.perf_counter(); blob = ours_encode(fr, th, grp); te = time.perf_counter() - t0
        t0 = time.perf_counter(); back = ours_decode(blob, th); td = time.perf_counter() - t0
        row(tag, name, len(blob), npx, te, td, "" if np.array_equal(back, fr) else "NOT EXACT")
    if have("cjxl") and have("djxl"):
        for eff, nf in ((7, F), (9, min(F, E9F))):
            tot = 0; te = td = 0.0; ok = True
            for i in range(nf):
                p = os.path.join(WORK, "f.pgm"); o = os.path.join(WORK, "f.jxl"); b = os.path.join(WORK, "b.pgm")
                open(p, "wb").write(b"P5\n%d %d\n65535\n" % (W, H) + fr[i].astype(">u2").tobytes())
                t0 = time.perf_counter(); r = subprocess.run(["cjxl", p, o, "-d", "0", "-e", str(eff), "--quiet"], capture_output=True); te += time.perf_counter() - t0
                t0 = time.perf_counter(); r2 = subprocess.run(["djxl", o, b, "--quiet"], capture_output=True); td += time.perf_counter() - t0
                if r.returncode or r2.returncode:
                    ok = False; say("   cjxl/djxl failed: " + (r.stderr + r2.stderr).decode()[:160]); break
                tot += os.path.getsize(o); d = open(b, "rb").read(); ok &= d[-H * W * 2:] == fr[i].astype(">u2").tobytes()
            if tot:
                row(tag, "JPEG-XL lossless, effort %d (%d frames, 1 thread)" % (eff, nf), tot, nf * H * W, te, td, "" if ok else "NOT EXACT")
    else:
        say("SKIP | %s | JPEG-XL: cjxl missing" % tag)
    try:
        from PIL import Image
        tot = 0; te = td = 0.0; ok = True
        for i in range(F):
            t0 = time.perf_counter(); bio = io.BytesIO(); Image.fromarray(fr[i]).save(bio, "PNG", optimize=True); te += time.perf_counter() - t0; tot += bio.tell()
            t0 = time.perf_counter(); back = np.array(Image.open(io.BytesIO(bio.getvalue()))); td += time.perf_counter() - t0; ok &= np.array_equal(back.astype(np.uint16), fr[i])
        row(tag, "PNG 16-bit (Pillow, optimize)", tot, npx, te, td, "" if ok else "NOT EXACT")
    except ImportError:
        say("SKIP | %s | PNG: Pillow missing" % tag)
    try:
        import zstandard
        c = zstandard.ZstdCompressor(level=19); d = zstandard.ZstdDecompressor(); tot = 0; te = td = 0.0
        for i in range(F):
            raw = fr[i].tobytes(); t0 = time.perf_counter(); z = c.compress(raw); te += time.perf_counter() - t0; tot += len(z)
            t0 = time.perf_counter(); d.decompress(z, max_output_size=len(raw)); td += time.perf_counter() - t0
        row(tag, "zstd -19 per frame", tot, npx, te, td)
    except ImportError:
        say("SKIP | %s | zstd: module missing" % tag)


def main():
    os.makedirs(WORK, exist_ok=True)
    cpu = "?"
    try:
        cpu = [ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")][0]
    except Exception:
        pass
    say("JOB depth%s | %s, %d logical CPUs | up to %d frames a clip" % (" (SMOKE: plumbing only)" if SMOKE else "", cpu, os.cpu_count() or 1, MAXF))
    t0 = time.time()
    if SMOKE:
        r = np.random.default_rng(2); y, x = np.mgrid[0:120, 0:160]
        fr = np.stack([(600 + ((x + 2 * y + 3 * f) // 9) * 4).astype(np.uint16) for f in range(MAXF)]); fr[:, 30:50, 40:90] = 0
        bench("made-up clip", fr)
    else:
        for name in ("stairs.bag", "outdoors.bag", "depth_under_water.bag"):
            p = os.path.join(WORK, name); subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-m", "1800", "-o", p, BASE + name], check=True)
            bench("RealSense " + name, read_bag(p, MAXF)); os.remove(p)
        p = os.path.join(WORK, "d435i.zip"); subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-m", "1800", "-o", p, BASE + "d435i_sample_data.zip"], check=True)
        z = zipfile.ZipFile(p); bags = [n for n in z.namelist() if n.endswith(".bag")]
        say("d435i_sample_data.zip holds: %s" % bags)
        if not bags:
            raise SystemExit("no bag in d435i_sample_data.zip")
        for n in bags[:2]:
            z.extract(n, WORK); bench("RealSense D435i " + os.path.basename(n), read_bag(os.path.join(WORK, n), MAXF)); os.remove(os.path.join(WORK, n))
    say("JOB DONE depth in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    try:
        main()
    finally:
        open("depth_results.txt", "w").write("\n".join(OUT) + "\n")
