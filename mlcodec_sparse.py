"""Skip unchanged blocks when switching a single-level pair on the CPU.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Any commercial use needs a written licence (LICENSE.md).
"""
import numpy as np

_BLOCK = 1024  # MLCVERS1 offset spacing
_CHUNK = 1 << 20  # Must be a multiple of _BLOCK.


def build_runs(d, block=_BLOCK):
    """Return half-open element ranges covering consecutive nonzero blocks."""
    if not isinstance(block, (int, np.integer)) or block <= 0:
        raise ValueError("block must be a positive integer")
    block = int(block)
    # OR detects nonzero values without cancellation or an element-sized mask.
    # The last reduction automatically covers the ragged final block.
    active = np.bitwise_or.reduceat(d, np.arange(0, d.size, block)) != 0
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    runs = edges.astype(np.int64, copy=False).reshape(-1, 2)
    runs *= block
    if runs.size:
        runs[-1, 1] = min(runs[-1, 1], d.size)
    return runs


def apply_runs(raw, rec, direction, native, decode_chunk):
    """Apply or undo a pair only inside its block-aligned changed runs."""
    if direction not in (-1, 1):
        raise ValueError("direction must be +1 or -1")
    (width, length, codes, offsets), = rec["levels"]
    tail = rec["top"]
    apply = getattr(native, "apply_delta", None)
    threads = rec.get("cpu_threads", 1)
    extra = (threads,) if threads > 1 and hasattr(native, "simd_backend") else ()
    if width == 16:
        whole = codes.view(np.uint16)
    else:
        per = 8 // width

    chunk = _CHUNK * threads if extra and apply is not None and width != 16 else _CHUNK
    for start, stop in rec["runs"]:
        stop = int(stop)
        for i in range(int(start), stop, chunk):
            j = min(i + chunk, stop)
            x = raw[i:j]
            if width == 16:
                delta = whole[i:j]
            else:
                packed = codes[i // per:(j + per - 1) // per]
                end = offsets[j // _BLOCK] if j < length else tail.size
                literals = tail[offsets[i // _BLOCK]:end]
                if apply is not None:
                    apply(x, packed, width, literals, direction, *extra)
                    continue
                delta = np.empty(j - i, np.int16)
                decode_chunk(packed, width, literals, delta)
            ordered = x ^ ((x >> 15) * 0x7FFF)
            if direction == 1:
                ordered += delta.view(np.uint16)
            else:
                ordered -= delta.view(np.uint16)
            x[:] = ordered ^ ((ordered >> 15) * 0x7FFF)
