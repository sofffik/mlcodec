"""Triton kernels for packed and whole 16-bit deltas. Imported only for CUDA switching.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Any commercial use needs a written licence (LICENSE.md).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _decode(codes, offsets, escapes, pid, i, valid, W: tl.constexpr):
    # W=0 represents the base. Whole deltas are already signed int16 values.
    if W == 0:
        return tl.zeros_like(i).to(tl.int32)
    elif W == 16:
        return tl.load(codes + i, mask=valid, other=0).to(tl.int32)
    else:
        PER: tl.constexpr = 8 // W
        byte = tl.load(codes + i // PER, mask=valid, other=0).to(tl.int32)
        code = (byte >> ((i % PER).to(tl.int32) * W)) & ((1 << W) - 1)
        if W == 1:
            esc = code == 1
            value = tl.zeros_like(code)
        elif W == 2:
            esc = code == 3
            value = tl.where(code == 1, 1, tl.where(code == 2, -1, 0))
        elif W == 4:
            esc = code == 15
            value = code - 7
        else:
            esc = code == 128
            value = tl.where(code >= 128, code - 256, code)
        esc = esc & valid
        rank = tl.cumsum(esc.to(tl.int32), axis=0) - 1
        start = tl.load(offsets + pid)
        extra = tl.load(escapes + start + rank, mask=esc, other=0).to(tl.int32)
        return tl.where(esc, extra, value)


@triton.jit
def _level(codes, offsets, escapes, out, n, W: tl.constexpr, BLOCK: tl.constexpr):
    # Keep the block address in 64 bits for models larger than 2**31 elements.
    pid = tl.program_id(0).to(tl.int64)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    value = _decode(codes, offsets, escapes, pid, i, i < n, W)
    tl.store(out + i, value.to(tl.int16), mask=i < n)


@triton.jit
def _apply_block(pid, old_c, old_o, old_e, new_c, new_o, new_e, weights, n,
                 OLD: tl.constexpr, NEW: tl.constexpr, BLOCK: tl.constexpr):
    i = pid * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    old = _decode(old_c, old_o, old_e, pid, i, valid, OLD)
    new = _decode(new_c, new_o, new_e, pid, i, valid, NEW)
    bits = tl.load(weights + i, mask=valid, other=0).to(tl.int32) & 0xFFFF
    ordered = bits ^ ((bits >> 15) * 0x7FFF)
    # Undo A and apply B in the same register, without writing the base.
    ordered = (ordered - old + new) & 0xFFFF
    result = ordered ^ ((ordered >> 15) * 0x7FFF)
    tl.store(weights + i, result.to(tl.int16), mask=valid)


@triton.jit
def _switch(old_c, old_o, old_e, new_c, new_o, new_e, weights, n,
            OLD: tl.constexpr, NEW: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    _apply_block(pid, old_c, old_o, old_e, new_c, new_o, new_e, weights, n, OLD, NEW, BLOCK)


@triton.jit
def _switch_sparse(block_ids, old_c, old_o, old_e, new_c, new_o, new_e, weights, n,
                   OLD: tl.constexpr, NEW: tl.constexpr, BLOCK: tl.constexpr):
    # Codes, escape offsets and weights all use the original block address.
    pid = tl.load(block_ids + tl.program_id(0)).to(tl.int64)
    _apply_block(pid, old_c, old_o, old_e, new_c, new_o, new_e, weights, n, OLD, NEW, BLOCK)


def _prepare(rec, block):
    """Decode only escape streams. The switch kernel reads the first level directly."""
    if rec is None:
        return 0, (None, None, None)
    levels, nxt = rec["dev"]
    width, _, first, offsets = levels[0]
    if width == 16:
        return width, (first.view(torch.int16), None, None)
    for w, n, codes, offs in reversed(levels[1:]):
        out = torch.empty(n, dtype=torch.int16, device=codes.device)
        if n:
            _level[(triton.cdiv(n, block),)](codes, offs, nxt, out, n, W=w, BLOCK=block)
        nxt = out
    return width, (first, offsets, nxt)


def switch(flat, before, after, block):
    old, src = _prepare(before, block)
    new, dst = _prepare(after, block)
    n = flat.numel()
    # A pair uses one delta in either direction. A two-record switch may
    # change blocks that are untouched by one of its inputs.
    single = after if before is None else before if after is None else None
    ids = single.get("block_ids") if single is not None else None
    if ids is not None and block == 1024 and len(single["dev"][0]) == 1:
        if ids.numel():
            _switch_sparse[(ids.numel(),)](ids, *src, *dst, flat, n, OLD=old, NEW=new, BLOCK=block)
        return
    _switch[(triton.cdiv(n, block),)](*src, *dst, flat, n, OLD=old, NEW=new, BLOCK=block)
