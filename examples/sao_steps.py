"""Recover angular steps in two columns of the Silesia SAO star catalogue.

With mlcodec installed, download the input once and run this example locally.

    curl -fLO https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2
    python examples/sao_steps.py sao.bz2

The script also accepts the unpacked sao file. Sizes cover only the two
coordinate columns, each encoded independently in catalogue order.
"""
import argparse
import bz2
import hashlib
from pathlib import Path

import numpy as np

from mlcodec import rules


SAO_SHA256 = "c2d0ea2cc59d4c21b7fe43a71499342a00cbe530a1d5548770e91ecd6214adcc"
# A 28-byte header precedes 28-byte records. The first two fields are radians.
RECORD = np.dtype([("RA", "<f8"), ("Dec", "<f8"), ("other", "V12")])


def checked_size(x, **options):
    blob = rules.encode(x, threads=1, **options)
    y = rules.decode(blob, threads=1)
    if y.shape != x.shape or y.dtype != x.dtype or y.tobytes() != x.tobytes():
        raise RuntimeError("MLCodec round trip failed")
    return len(blob)


def compare_pcodec(x, step):
    """Change just the mode hint, keeping pcodec's compression level fixed."""
    from pcodec import ChunkConfig, ModeSpec, standalone

    sizes = []
    for config in (ChunkConfig(compression_level=8),
                   ChunkConfig(compression_level=8, mode_spec=ModeSpec.try_float_mult(step))):
        blob = standalone.simple_compress(x, config)
        y = standalone.simple_decompress(blob)
        if y.shape != x.shape or y.dtype != x.dtype or y.tobytes() != x.tobytes():
            raise RuntimeError("pcodec round trip failed")
        sizes.append(len(blob))
    return sizes


def compare_samples(x, reference, trials):
    """Check scale identifiability against the full-column fit, separately from compression."""
    for size in (1024, 6484, 16384, 32768):
        counts = {"match": 0, "half": 0, "other": 0, "no_fit": 0}
        for seed in range(trials):
            sample = np.random.default_rng(seed).choice(x, size, replace=False)
            fit = rules.detect(sample)
            if fit is None:
                label = "no_fit"
            elif abs(fit["step"] / reference - 1) < 1e-12:
                label = "match"
            elif abs(fit["step"] / reference - 0.5) < 1e-12:
                # Equivalent grids can survive a bitwise reconstruction test.
                ticks = fit["n"]
                step = fit["step"]
                pred = fit["ref"] + ticks * step
                coarser = fit["ref"] + (ticks // 2) * (step * 2)
                if np.all(ticks % 2 == 0) and pred.tobytes() == coarser.tobytes():
                    label = "half"
                else:
                    label = "other"
            else:
                label = "other"
            counts[label] += 1
        print(f"sample size {size}: {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="local sao.bz2 or sao file")
    parser.add_argument("--pcodec", action="store_true",
                        help="compare pcodec 1.1.0 level 8 with and without the inferred step")
    parser.add_argument("--samples", action="store_true",
                        help="compare inferred steps across random samples at each size")
    parser.add_argument("--trials", type=int, default=20, help="samples per size with --samples")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    data = args.path.read_bytes()
    if data.startswith(b"BZh"):
        data = bz2.decompress(data)
    if hashlib.sha256(data).hexdigest() != SAO_SHA256:
        parser.error("unexpected SHA-256 for unpacked sao, see --help for the source URL")
    records = np.frombuffer(data, dtype=RECORD, offset=28)

    print("column rows distinct step_rad step_arcsec raw_bytes default_bytes ranks_bytes plain_bytes")
    for name in ("RA", "Dec"):
        x = records[name].copy()
        fit = rules.detect(x)
        if fit is None:
            raise RuntimeError(f"No step detected for {name}")
        step = fit["step"]
        sizes = checked_size(x), checked_size(x, forms=("ranks",)), checked_size(x, forms=())
        print(name, x.size, np.unique(x).size, f"{step:.17g}", f"{np.degrees(step) * 3600:.8g}", x.nbytes, *sizes)
        if rules.ranks(x) is None:
            print(f"{name} has too many distinct values for ranks, so the ranks run uses plain coding.")
        if args.samples:
            compare_samples(x, step, args.trials)
        if args.pcodec:
            auto, hinted = compare_pcodec(x, float(step))
            print(f"{name} pcodec level 8: auto={auto} bytes, inferred step={hinted} bytes")
    print("All round trips were bit-exact.")


if __name__ == "__main__":
    main()
