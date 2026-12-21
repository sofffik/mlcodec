"""Validate an installed MLCodec against the exact files in its source archive.

Run with Python 3.12 from the repository root after installing the sdist or
a wheel built from it: python -I tools/check_distribution.py dist/*.tar.gz
"""
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import mlcodec
import numpy as np


def copy_tests(archive, target):
    """Copy only the archive's tests and fixtures, never its importable package."""
    prefix = f"mlcodec-{mlcodec.__version__}/"
    with tarfile.open(archive, "r:gz") as source:
        files = {entry.name.removeprefix(prefix): entry for entry in source
                 if entry.isfile() and entry.name.startswith(prefix)}
        required = {"build_lib.py", "src_c/fdl4.c", "src_c/fdli.c", "src_c/replay.c",
                    "src_c/ggufq.c", "src_c/fdlr.c", "tests/format_v1_cases.py",
                    "tests/test_format_frozen.py", "tests/data/format_v1/manifest.json"}
        missing = required.difference(files)
        if missing:
            raise RuntimeError(f"Missing from source archive: {sorted(missing)}")
        for name, entry in files.items():
            if name.endswith((".so", ".dylib", ".dll", ".lib", ".pdb")):
                raise RuntimeError(f"Native binary found in source archive: {name}")
            if name.startswith("tests/"):
                source.extract(entry, target, filter="data")
    return Path(target, prefix)


def check(archive):
    package = Path(mlcodec.__file__).resolve()
    if "site-packages" not in package.parts:
        raise RuntimeError(f"Expected installed mlcodec, imported {package}")
    print(f"Checking {package} against {archive}", flush=True)
    rng = np.random.default_rng(0)
    base = rng.standard_normal(200000).astype(np.float32)
    fine = base + rng.standard_normal(200000).astype(np.float32) * 0.01
    blob = mlcodec.compress(fine, ref=base)
    back = mlcodec.decompress(blob, fine.dtype, fine.shape, ref=base)
    if back.tobytes() != fine.tobytes():
        raise RuntimeError("Tensor round trip failed")
    with tempfile.TemporaryDirectory() as directory:
        root = copy_tests(archive, directory)
        for args in (["-m", "mlcodec", "--help"], ["tests/test_format_frozen.py"]):
            subprocess.run([sys.executable, "-I", *args], cwd=root, check=True)


if __name__ == "__main__":
    check(sys.argv[1])
