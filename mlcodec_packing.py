"""Bounded-scratch packing of replayable streams into the MLCVERS1 layout.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
import numpy as np

if __package__:
    from . import mlcodec_versions as v
else:
    import mlcodec_versions as v


def choose_ladder(n, counts, single_level=False, cache_bytes=None):
    """Return the cheapest valid ladder under the same policy as VersionStore."""
    choices = [ws for ws in v.LADDERS if counts[ws[0]] < 2**31]
    cost = lambda ws: v._cost(n, counts, ws)
    if single_level:
        best = min((ws for ws in choices if len(ws) == 1), key=cost, default=(16,))
        if cache_bytes is not None and min(n * 2, cost(best)) > cache_bytes:
            best = min(choices, key=cost, default=(16,))
    else:
        best = min(choices, key=cost, default=(16,))
    return (16,) if cost(best) >= n * 2 else best


def _checked(chunks, n):
    seen = 0
    for x in chunks():
        if not isinstance(x, np.ndarray) or x.ndim != 1 or x.dtype != np.int16:
            raise v.VersionError("expected a stream of int16 vectors")
        seen += x.size
        if seen > n:
            raise v.VersionError("delta stream too long")
        for i in range(0, x.size, v.CH):
            yield np.ascontiguousarray(x[i:i + v.CH])
    if seen != n:
        raise v.VersionError("incomplete delta stream")


def pack_chunks(chunks, n, *, single_level=False, cache_bytes=None, counts=None):
    """Scan then pack. Each level retains at most one unfinished block between chunks."""
    if counts is None:
        counts = dict.fromkeys(v._LIM, 0)
        for x in _checked(chunks, n):
            mag = np.abs(x.astype(np.int32))
            for w, limit in v._LIM.items():
                counts[w] += int(np.count_nonzero(mag > limit))
    widths = choose_ladder(n, counts, single_level, cache_bytes)
    if cache_bytes is not None and v._cost(n, counts, widths) > cache_bytes:
        raise v.VersionError(f"delta needs {v._cost(n, counts, widths)} bytes, cache limit is {cache_bytes}")
    if widths == (16,):
        whole = np.empty(n, np.int16)
        pos = 0
        for x in _checked(chunks, n):
            whole[pos:pos + x.size] = x
            pos += x.size
        return dict(ladder=[16], levels=[(16, n, whole.view(np.uint8), np.empty(0, np.int32))],
                    top=np.empty(0, np.int16))

    levels = []
    length = n
    for w in widths:
        levels.append((w, length, np.empty((length * w + 7) // 8, np.uint8),
                       np.empty((length + v.BLK - 1) // v.BLK, np.int32)))
        length = counts[w]
    top = np.empty(length, np.int16)
    # Cursors count emitted values, including escapes queued in the next level.
    positions = [0] * (len(levels) + 1)
    pending = [np.empty(0, np.int16) for _ in levels]

    def emit(index, x):
        w, total, codes, offsets = levels[index]
        pos = positions[index]
        if pos + x.size > total:
            raise v.VersionError("delta source changed during packing")
        count = int(np.count_nonzero(v._far(x, w)))
        packed, local, tail = v._pack_level(x, w, count)
        start = pos * w // 8
        codes[start:start + packed.size] = packed
        base = positions[index + 1]
        if index + 1 < len(levels):
            base += pending[index + 1].size
        offsets[pos // v.BLK:pos // v.BLK + local.size] = local + base
        positions[index] += x.size
        if tail.size:
            feed(index + 1, tail)

    def feed(index, x):
        if index == len(levels):
            pos = positions[index]
            if pos + x.size > top.size:
                raise v.VersionError("delta source changed during packing")
            top[pos:pos + x.size] = x
            positions[index] += x.size
            return
        if pending[index].size:
            x = np.concatenate((pending[index], x))
        stop = x.size - x.size % v.BLK
        pending[index] = x[stop:].copy()
        if stop:
            emit(index, x[:stop])

    try:
        for x in _checked(chunks, n):
            feed(0, x)
        for i, (_, length, _, _) in enumerate(levels):
            if pending[i].size:
                emit(i, pending[i])
            if positions[i] != length:
                raise v.VersionError("delta source changed during packing")
        if positions[-1] != top.size:
            raise v.VersionError("delta source changed during packing")
        return dict(ladder=list(widths), levels=levels, top=top)
    finally:
        # The two closures call each other. Drop their references now so a
        # series of pack operations never waits for cyclic GC to free arrays.
        del emit, feed
