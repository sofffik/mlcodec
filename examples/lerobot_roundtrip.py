"""Compare bit-exact compression of LeRobot action and state arrays with Zstd-19.

Run on one local Parquet shard. See docs/robotics.md for the pinned ALOHA example.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zstandard as zs

from mlcodec import rules


COFFEE_SHA256 = "ed62be90cd794f6672b26485be2b01af47409ba4cd31042fe261ddc79090bcc1"
FIELDS = ("action", "observation.state")


def matrix(column, name):
    """Accept fixed-width float32 vectors without casting or dropping nulls."""
    a = column.combine_chunks()
    if not (pa.types.is_list(a.type) or pa.types.is_fixed_size_list(a.type)):
        raise ValueError(f"{name} must be a list of float32 values")
    if a.type.value_type != pa.float32() or a.null_count or a.values.null_count:
        raise ValueError(f"{name} must contain float32 values without nulls")
    widths = pc.list_value_length(a).to_numpy()
    if widths[0] == 0 or np.any(widths != widths[0]):
        raise ValueError(f"{name} must have a constant, nonzero vector length")
    return a.values.to_numpy().reshape(len(a), int(widths[0]))


def checked_size(x, **options):
    """Return the complete MLCodec payload size after a bit-exact round trip."""
    blob = rules.encode_each(x, threads=1, **options)
    decoded = rules.decode_each(blob, threads=1)
    if decoded.shape != x.shape or decoded.dtype != x.dtype or decoded.tobytes() != x.tobytes():
        raise RuntimeError("MLCodec round trip failed")
    return len(blob)


def measure(rows):
    """Encode identical channel-major data for both codecs and verify each decode."""
    x = np.ascontiguousarray(rows.T)
    raw = x.tobytes()
    size = checked_size(x)
    compressed = zs.ZstdCompressor(level=19).compress(raw)
    if zs.ZstdDecompressor().decompress(compressed) != raw:
        raise RuntimeError("Zstd round trip failed")
    return len(raw), size, len(compressed)


def read_arrays(table):
    if not len(table):
        raise ValueError("empty input")
    return [matrix(table[name], name) for name in FIELDS]


def ablation(table):
    """Hold the recording layout and encoder fixed while varying allowed forms."""
    target = 2 * np.pi / 4096
    totals = np.zeros(3, dtype=np.int64)
    matches = channels = 0
    print("field  all_bytes  ranks_bytes  plain_bytes  matching_steps")
    for name, rows in zip(FIELDS, read_arrays(table)):
        x = np.ascontiguousarray(rows.T)
        sizes = (checked_size(x), checked_size(x, forms=("ranks",)), checked_size(x, forms=()))
        # Compare the fitted steps after encoding. The encoder never receives the target.
        hits = 0
        for channel in x:
            fit = rules.detect(channel)
            if fit is not None and abs(fit["step"] / target - 1) < 1e-6:
                hits += 1
        print(name, *sizes, f"{hits}/{len(x)}")
        totals += sizes
        matches += hits
        channels += len(x)
    print("total", *totals, f"{matches}/{channels}")
    print("Step target: 2*pi/4096, relative error < 1e-6. All decodes bit-exact.")


def compare(table):
    arrays = read_arrays(table)
    ids = table["episode_index"]
    if not pa.types.is_integer(ids.type) or ids.null_count:
        raise ValueError("episode_index must contain integers without nulls")
    ids = ids.to_numpy()
    archive = [measure(a) for a in arrays]
    both = np.concatenate(arrays, axis=1)
    episodes = [measure(both[ids == i]) for i in np.unique(ids)]
    return archive, episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="local LeRobot Parquet shard")
    parser.add_argument("--verify-coffee", action="store_true",
                        help="require the exact ALOHA Coffee input in docs/robotics.md")
    parser.add_argument("--ablation", action="store_true",
                        help="compare MLCodec forms on whole fields instead of measuring episodes and Zstd")
    args = parser.parse_args()
    if args.verify_coffee and hashlib.sha256(args.parquet.read_bytes()).hexdigest() != COFFEE_SHA256:
        parser.error("unexpected input digest, see docs/robotics.md for the dataset revision")
    columns = list(FIELDS) if args.ablation else [*FIELDS, "episode_index"]
    table = pq.ParquetFile(args.parquet).read(columns=columns)
    if args.ablation:
        ablation(table)
        return
    archive, episodes = compare(table)
    print(f"Verified {len(table)} rows in {len(episodes)} episodes, bit for bit.")
    print("layout    raw_bytes  mlcodec_bytes  zstd19_bytes")
    for name, results in (("archive", archive), ("episodes", episodes)):
        print(name, *np.sum(results, axis=0))
    wins = sum(m < z for _, m, z in episodes)
    print(f"MLCodec smaller in {wins}/{len(episodes)} episodes.")


if __name__ == "__main__":
    main()
