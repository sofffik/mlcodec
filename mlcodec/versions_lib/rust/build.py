"""Build the optional native reader without downloading crates or changing site-packages."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    output = args.out_dir / ("_mlcv_loader" + suffix)
    src = Path(__file__).resolve().parent / "src" / "lib.rs"
    subprocess.run(["rustc", "--crate-type=cdylib", "--edition=2021", "-O", str(src),
                    "-o", str(output)], check=True)
    print(output.resolve())


if __name__ == "__main__":
    main()
