"""Binary wheels of mlcodec for five platforms, made on one machine with zig (no CI).

    python tools/build_wheels.py OUTDIR [--targets all|linux-x86_64,macos-arm64,...]

One base wheel is built natively (pip wheel); for every target, build_lib.py cross-compiles the C libraries
(MLCODEC_ZIG_TARGET) and a copy of the base wheel gets those libraries, the platform tag and a new RECORD. The libraries
do not use the Python C API, so one py3-none-<platform> wheel serves every Python 3. Each wheel is checked before it is
written: exactly the five libraries plus ggufq_gpu.cu, each library's header (ELF / Mach-O / PE and the CPU), RECORD.
At the end the native libraries are built again, so the checkout is as before.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import base64, glob, hashlib, os, re, struct, subprocess, sys, tempfile, zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBS = ("fdl4", "fdli", "fdlr", "ggufq", "mlreplay")
TARGETS = {   # name: (zig target, platform tag, system, check)
    "linux-x86_64": ("x86_64-linux-gnu.2.17", "manylinux2014_x86_64", "linux", ("elf", 62)),
    "linux-aarch64": ("aarch64-linux-gnu.2.17", "manylinux2014_aarch64", "linux", ("elf", 183)),
    "macos-x86_64": ("x86_64-macos.11.0", "macosx_11_0_x86_64", "darwin", ("macho", 0x01000007)),
    "macos-arm64": ("aarch64-macos.11.0", "macosx_11_0_arm64", "darwin", ("macho", 0x0100000C)),
    "windows-x86_64": ("x86_64-windows-gnu", "win_amd64", "win32", ("pe", 0x8664)),
}


def libname(base, system):
    return {"win32": base + ".dll", "darwin": "lib" + base + ".dylib"}.get(system, "lib" + base + ".so")


def header_ok(data, check):
    """does this library's first bytes say the right format and CPU?"""
    kind, want = check
    if kind == "elf":
        if data[:4] != b"\x7fELF" or data[5] != 1: return False      # little-endian
        return struct.unpack_from("<H", data, 18)[0] == want
    if kind == "macho":
        return data[:4] == b"\xcf\xfa\xed\xfe" and struct.unpack_from("<I", data, 4)[0] == want
    if kind == "pe":
        if data[:2] != b"MZ" or len(data) < 0x40: return False
        off = struct.unpack_from("<I", data, 0x3C)[0]
        return data[off:off + 4] == b"PE\0\0" and struct.unpack_from("<H", data, off + 4)[0] == want
    return False


def record_line(name, data):
    h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return "%s,sha256=%s,%d" % (name, h, len(data))


def verify_record(files):
    """files: {name: bytes}. Every file but RECORD listed once with the right hash and size."""
    rec = [n for n in files if n.endswith(".dist-info/RECORD")]
    if len(rec) != 1: return "no single RECORD"
    seen = set()
    for line in files[rec[0]].decode().splitlines():
        if not line.strip(): continue
        name = line.rsplit(",", 2)[0]
        if name == rec[0]:
            if not line.endswith(",,"): return "RECORD's own line must end ,,"
        elif name not in files or line != record_line(name, files[name]): return "bad RECORD line for " + name
        seen.add(name)
    missing = set(files) - seen
    return "not in RECORD: %s" % sorted(missing) if missing else None


def retag(wheel_text, tag):
    lines = [l for l in wheel_text.splitlines() if not l.startswith("Tag:")]
    lines.append("Tag: py3-none-" + tag)
    if not any(l.startswith("Root-Is-Purelib:") for l in lines): lines.append("Root-Is-Purelib: false")
    return "\n".join(lines) + "\n"


def make_wheel(base_files, libdir_files, tag):
    """base_files: {name: bytes} of the base wheel; libdir_files: {file name: bytes} for mlcodec/_lib -> {name: bytes}"""
    out = {n: d for n, d in base_files.items() if not n.startswith("mlcodec/_lib/")}
    for n, d in libdir_files.items(): out["mlcodec/_lib/" + n] = d
    wn = [n for n in out if n.endswith(".dist-info/WHEEL")][0]
    out[wn] = retag(out[wn].decode(), tag).encode()
    rn = [n for n in out if n.endswith(".dist-info/RECORD")][0]
    out[rn] = ("\n".join([record_line(n, d) for n, d in sorted(out.items()) if n != rn] + [rn + ",,"]) + "\n").encode()
    return out


def check_wheel(files, system, check):
    lib = {n[len("mlcodec/_lib/"):]: d for n, d in files.items() if n.startswith("mlcodec/_lib/")}
    want = {libname(b, system) for b in LIBS} | {"ggufq_gpu.cu"}
    if set(lib) != want: return "mlcodec/_lib holds %s, expected %s" % (sorted(lib), sorted(want))
    for b in LIBS:
        if not header_ok(lib[libname(b, system)], check): return "wrong binary format / CPU in " + libname(b, system)
    if b"k_full" not in lib["ggufq_gpu.cu"]: return "ggufq_gpu.cu is not the current GPU source"
    return verify_record(files)


def build_libs(target):
    env = dict(os.environ)
    if target: env["MLCODEC_ZIG_TARGET"] = target
    else: env.pop("MLCODEC_ZIG_TARGET", None)
    r = subprocess.run([sys.executable, os.path.join(HERE, "build_lib.py")], cwd=HERE, env=env, capture_output=True, text=True)
    if r.returncode: raise SystemExit("build_lib.py failed for %s:\n%s" % (target or "native", (r.stdout + r.stderr)[-2000:]))
    d = os.path.join(HERE, "mlcodec", "_lib")
    return {n: open(os.path.join(d, n), "rb").read() for n in os.listdir(d)}


def main(argv):
    if not argv or argv[0].startswith("-"): raise SystemExit(__doc__)
    outdir = os.path.abspath(argv[0]); names = list(TARGETS)
    if "--targets" in argv:
        v = argv[argv.index("--targets") + 1]
        if v != "all": names = v.split(",")
    bad = [n for n in names if n not in TARGETS]
    if bad: raise SystemExit("unknown targets %s; known: %s" % (bad, ", ".join(TARGETS)))
    os.makedirs(outdir, exist_ok=True); made = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "-w", tmp], cwd=HERE, capture_output=True, text=True)
            if r.returncode: raise SystemExit("base wheel failed:\n" + (r.stdout + r.stderr)[-2000:])
            base = glob.glob(os.path.join(tmp, "mlcodec-*.whl"))[0]
            with zipfile.ZipFile(base) as z: base_files = {n: z.read(n) for n in z.namelist()}
            stem = re.match(r"(mlcodec-[^-]+)-", os.path.basename(base)).group(1)
            for name in names:
                target, tag, system, check = TARGETS[name]
                files = make_wheel(base_files, build_libs(target), tag)
                err = check_wheel(files, system, check)
                if err: raise SystemExit("%s: %s" % (name, err))
                path = os.path.join(outdir, "%s-py3-none-%s.whl" % (stem, tag))
                rn = [n for n in files if n.endswith(".dist-info/RECORD")][0]
                with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                    for n in sorted(files, key=lambda n: (n == rn, n)): z.writestr(n, files[n])   # RECORD last
                made.append(path)
    finally:
        build_libs(None)                                             # the checkout's own libraries again
    for p in made:
        print("%-60s %8d bytes  sha256 %s" % (os.path.basename(p), os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest()))


if __name__ == "__main__":
    main(sys.argv[1:])
