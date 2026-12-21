"""Optional CPU index check for sparse pairs with 1B, 3B and 7B logical weights.

Run after installing mlcodec-versions. Only a few blocks of anonymous virtual
memory are touched. This checks indexing, not full-size models, memory use or
bandwidth. It does not scan all weights to construct the run list.
"""
import json
import mmap
import platform
import sys
from unittest.mock import patch

import numpy as np

from mlcodec_sparse import apply_runs
import mlcodec_versions as v


def check(storage, n):
    # One reservation contains uint16 weights, uint8 codes and int32 offsets.
    # All arrays are views. Only initialize offsets for the selected boundaries.
    raw = np.ndarray(n, np.uint16, buffer=storage)
    codes = np.ndarray(n, np.uint8, buffer=storage, offset=2 * n)
    blocks, ragged = divmod(n, v.BLK)
    offsets = np.ndarray(blocks + bool(ragged), np.int32, buffer=storage, offset=3 * n)
    ranges = [(0, v.BLK)]
    for boundary in (1 << 29, 1 << 30, 1 << 31, 1 << 32):
        if boundary + v.BLK < n:
            ranges.append((boundary - v.BLK, boundary + v.BLK))
    ranges.append((blocks * v.BLK, n))
    runs = np.asarray(ranges, dtype=np.int64)

    # Encode direct signed bytes and two literal escapes on opposite sides
    # of each boundary. Expected values are computed on tiny local arrays.
    tail = []
    checks = []
    for i, j in ranges:
        mid = (j - i) // 2
        delta = np.zeros(j - i, dtype=np.int16)
        delta[[0, mid - 1, mid, -1]] = [1, -32768, 32767, -1]
        offsets[i // v.BLK] = len(tail)
        codes[i:j] = delta.astype(np.uint8)
        codes[i + mid - 1:i + mid + 1] = 128
        tail.extend([-32768, 32767])
        if j < n:
            offsets[j // v.BLK] = len(tail)
        base = np.arange(j - i, dtype=np.uint16) ^ np.uint16(0xFFFF)
        raw[i:j] = base
        target = v._ordn((v._ordn(base).astype(np.int32) + delta).astype(np.uint16))
        checks.append((i, j, base, target))

    rec = dict(levels=[(8, n, codes, offsets)], top=np.array(tail, np.int16), runs=runs)
    backends = [("numpy", None)]
    if hasattr(v._native, "apply_delta"):
        backends.append(("native", v._native))
    for name, native in backends:
        # Force the real NumPy decoder even if the extension is installed.
        with patch.object(v, "_native", native):
            for sign in (1, -1):
                apply_runs(raw, rec, sign, native, v._decode_chunk)
                for i, j, base, target in checks:
                    np.testing.assert_array_equal(raw[i:j], target if sign == 1 else base)
    return dict(logical_values=n, checked_values=sum(j - i for i, j in ranges),
                ranges=ranges, final_block=ragged, passed=[name for name, _ in backends])


def main():
    print(__doc__)
    if (sys.platform != "linux" or sys.maxsize <= 2**32
            or platform.machine() not in ("x86_64", "aarch64")):
        print("SKIP: requires 64-bit Linux on x86-64 or AArch64")
        return
    # Python does not always expose Linux MAP_NORESERVE on these architectures.
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0x4000)
    for n in (1_000_000_000, 3_000_000_000, 7_000_000_000):
        size = 3 * n + 4 * ((n + v.BLK - 1) // v.BLK)
        try:
            reservation = mmap.mmap(-1, size, flags=flags, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        except (OSError, MemoryError) as exc:
            print(f"SKIP: cannot reserve address space for {n} values ({exc})")
            continue
        with reservation:
            if hasattr(mmap, "MADV_NOHUGEPAGE"):
                try:
                    reservation.madvise(mmap.MADV_NOHUGEPAGE)
                except OSError as exc:
                    print(f"SKIP: cannot disable huge pages ({exc})")
                    return
            print(json.dumps(check(reservation, n)))


if __name__ == "__main__":
    main()
