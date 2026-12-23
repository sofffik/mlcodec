"""Checks run against an installed mlcodec wheel (CIBW_TEST_COMMAND), from a folder outside the checkout.

Set WHEEL_CHECK_SKIP_SITE=1 (with PYTHONPATH pointing at the checkout) to run it locally against a build
in the source tree instead of an installed wheel.
"""
import os
import sys


def check_import():
    import mlcodec
    path = getattr(mlcodec, "__file__", None)
    assert path, "mlcodec has no __file__: " + repr(path)
    if os.environ.get("WHEEL_CHECK_SKIP_SITE") != "1":
        assert "site-packages" in path, "imported the checkout, not the installed package: " + path
    print("imported mlcodec from", path)
    return mlcodec


def check_roundtrip(mlcodec):
    import numpy as np
    rng = np.random.default_rng(0)
    base = rng.standard_normal(200000).astype(np.float32)
    fine = base + rng.standard_normal(200000).astype(np.float32) * 0.01
    blob = mlcodec.compress(fine, ref=base)
    back = mlcodec.decompress(blob, fine.dtype, fine.shape, ref=base)
    assert back.tobytes() == fine.tobytes(), "round trip not bit-exact"
    print("round trip bit-exact:", mlcodec.__version__, "(%d bytes coded)" % len(blob))


def check_native_files(mlcodec):
    pkg = os.path.dirname(os.path.abspath(mlcodec.__file__))
    libdir = os.path.join(pkg, "_lib")
    files = sorted(os.listdir(libdir))
    print("mlcodec/_lib:", ", ".join(files))
    assert "ggufq_gpu.cu" in files, "missing _lib/ggufq_gpu.cu in: " + ", ".join(files)
    if sys.platform == "win32":
        prefix, ext = "", ".dll"
    elif sys.platform == "darwin":
        prefix, ext = "lib", ".dylib"
    else:
        prefix, ext = "lib", ".so"
    for base in ("ggufq", "fdl4", "fdli", "fdlr", "mlreplay"):
        name = prefix + base + ext
        assert name in files, "missing native library _lib/%s in: %s" % (name, ", ".join(files))
        assert os.path.getsize(os.path.join(libdir, name)) > 0, "empty native library: " + name
    print("native libraries and ggufq_gpu.cu present")


def check_gguf():
    import numpy as np
    from mlcodec import _ggufq as GQ
    GQ.lib()
    bs, wpb, nc = GQ.info("Q4_K")
    assert wpb == 256 and bs > 0 and nc > 0, "unexpected Q4_K info: %r" % ((bs, wpb, nc),)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 256)).astype(np.float32)
    blocks = np.zeros((1, bs), np.uint8)
    law = GQ.lawpred("Q4_K", x, 8)
    GQ.lawput("Q4_K", blocks, law)
    GQ.decode("Q4_K", blocks, x, np.zeros((1, nc), np.int16), 8)
    out = GQ.dequant("Q4_K", blocks)
    assert out.shape == (1, 256), "unexpected Q4_K dequant shape: %r" % (out.shape,)
    assert np.isfinite(out).all(), "Q4_K dequant gave non-finite values"
    print("ggufq loaded; tiny Q4_K lawpred/lawput/decode/dequant finite")


def check_gpu_source():
    from mlcodec._gpu_source import gpu_source
    src = gpu_source()
    assert "k_full" in src, "gpu_source() does not contain k_full"
    print("gpu_source() carries k_full (%d chars)" % len(src))


def main():
    mlcodec = check_import()
    check_roundtrip(mlcodec)
    check_native_files(mlcodec)
    check_gguf()
    check_gpu_source()
    print("wheel_check: OK")


if __name__ == "__main__":
    main()
