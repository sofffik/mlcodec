"""Triton kernels for the baselines, so that no baseline loses because of slow plumbing.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0."""
import triton
import triton.language as tl


@triton.jit
def _xor3(w, a, b, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(w + i, tl.load(w + i, mask=m) ^ tl.load(a + i, mask=m) ^ tl.load(b + i, mask=m), mask=m)


@triton.jit
def _xor_at(w, idx, val, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    j = tl.load(idx + i, mask=m, other=0).to(tl.int64)
    tl.store(w + j, tl.load(w + j, mask=m) ^ tl.load(val + i, mask=m), mask=m)


@triton.jit
def _planes(w, lo_a, hi_a, lo_b, hi_b, n, BLOCK: tl.constexpr):
    """Undo A and apply B. Each delta arrives as the low and high bytes of its zigzag code."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    a = tl.load(lo_a + i, mask=m, other=0).to(tl.int32) | (tl.load(hi_a + i, mask=m, other=0).to(tl.int32) << 8)
    b = tl.load(lo_b + i, mask=m, other=0).to(tl.int32) | (tl.load(hi_b + i, mask=m, other=0).to(tl.int32) << 8)
    a = (a >> 1) ^ (-(a & 1))
    b = (b >> 1) ^ (-(b & 1))
    x = tl.load(w + i, mask=m, other=0).to(tl.int32) & 0xFFFF
    x = x ^ ((x >> 15) * 0x7FFF)
    x = (x - a + b) & 0xFFFF
    tl.store(w + i, (x ^ ((x >> 15) * 0x7FFF)).to(tl.int16), mask=m)


B = 1024


def xor3(w, a, b):
    _xor3[(triton.cdiv(w.numel(), B),)](w, a, b, w.numel(), BLOCK=B)


def xor_at(w, idx, val):
    if idx.numel():
        _xor_at[(triton.cdiv(idx.numel(), B),)](w, idx, val, idx.numel(), BLOCK=B)


def planes(w, lo_a, hi_a, lo_b, hi_b):
    _planes[(triton.cdiv(w.numel(), B),)](w, lo_a, hi_a, lo_b, hi_b, w.numel(), BLOCK=B)
