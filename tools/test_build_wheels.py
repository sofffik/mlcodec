"""Tests of tools/build_wheels.py: the pieces on fake inputs, then one real run for two targets."""
import os, struct, subprocess, sys, tempfile, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_wheels as B


def fake_header(kind, cpu):
    if kind == "elf":
        h = bytearray(64); h[:4] = b"\x7fELF"; h[4] = 2; h[5] = 1; struct.pack_into("<H", h, 18, cpu); return bytes(h)
    if kind == "macho":
        return b"\xcf\xfa\xed\xfe" + struct.pack("<I", cpu) + bytes(24)
    h = bytearray(0x100); h[:2] = b"MZ"; struct.pack_into("<I", h, 0x3C, 0x80); h[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<H", h, 0x84, cpu); return bytes(h)


def main():
    for name, (_t, _tag, _sys, (kind, cpu)) in B.TARGETS.items():
        assert B.header_ok(fake_header(kind, cpu), (kind, cpu)), name
        assert not B.header_ok(fake_header(kind, cpu ^ 1), (kind, cpu)), name + " wrong cpu accepted"
        other = "macho" if kind != "macho" else "elf"
        assert not B.header_ok(fake_header(other, cpu & 0xFFFF), (kind, cpu)), name + " wrong format accepted"
    base = {"mlcodec/__init__.py": b"x = 1\n", "mlcodec/_lib/ggufq.dll": b"old", "m-0.1.dist-info/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-win_amd64\n",
            "m-0.1.dist-info/METADATA": b"Name: m\n", "m-0.1.dist-info/RECORD": b""}
    libs = {B.libname(b, "linux"): fake_header("elf", 62) for b in B.LIBS}; libs["ggufq_gpu.cu"] = b"k_full"
    w = B.make_wheel(base, libs, "manylinux2014_x86_64")
    assert "mlcodec/_lib/ggufq.dll" not in w and "mlcodec/_lib/libggufq.so" in w
    assert b"Tag: py3-none-manylinux2014_x86_64" in w["m-0.1.dist-info/WHEEL"] and b"win_amd64" not in w["m-0.1.dist-info/WHEEL"]
    assert B.check_wheel(w, "linux", ("elf", 62)) is None
    assert B.check_wheel(w, "linux", ("elf", 183)) is not None                       # wrong CPU caught
    w2 = dict(w); w2["mlcodec/__init__.py"] = b"x = 2\n"; assert B.verify_record(w2) is not None   # changed file caught
    w3 = dict(w); w3["mlcodec/_lib/stray.pdb"] = b"?"; assert B.check_wheel(w3, "linux", ("elf", 62)) is not None
    with tempfile.TemporaryDirectory() as tmp:                                     # one real run
        r = subprocess.run([sys.executable, os.path.join(B.HERE, "tools", "build_wheels.py"), tmp, "--targets", "linux-x86_64,macos-arm64"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        got = sorted(os.listdir(tmp)); assert len(got) == 2 and got[0].endswith("macosx_11_0_arm64.whl") and got[1].endswith("manylinux2014_x86_64.whl"), got
        for g, (system, check) in zip(got, (("darwin", ("macho", 0x0100000C)), ("linux", ("elf", 62)))):
            with zipfile.ZipFile(os.path.join(tmp, g)) as z: files = {n: z.read(n) for n in z.namelist()}
            assert B.check_wheel(files, system, check) is None, g
    lib = sorted(os.listdir(os.path.join(B.HERE, "mlcodec", "_lib")))
    if sys.platform == "win32": assert "ggufq.dll" in lib and not any(n.endswith((".so", ".dylib")) for n in lib), lib
    print("OK")


if __name__ == "__main__":
    main()
