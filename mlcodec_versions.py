"""MLCodec Versions: many fine-tuned versions of ONE base model held on one GPU, switched in place, bit for bit.

A version is stored as its difference to the base, taken on the 16-bit patterns read as ordered integers (bfloat16 and
float16 parameters), packed into a LADDER of fixed-width streams (1, 2, 4, 8 bits, then 16): a value that does not fit a
stream takes the next entry of the next wider stream, in order, so no positions are stored. One int32 per block of 1024
values says where the block's escapes start in the next stream, so a GPU kernel decodes every block on its own.
The base's 16-bit parameters are moved into one flat buffer (each parameter becomes a view of it), so a switch is a few
kernel launches over one array, whatever the number of tensors.

Measured (2026-11; one table of every figure: research/finish/results/versions_sizes.txt): 15 real fine-tunes that are related to
their base in bits take 12.5-78.6% of a full copy, median 27.4% (light fine-tunes 15.6-27.4%, Instruct-type 58.2-58.7%);
fine-tunes that share nothing with the base in bits cost a full copy (19 fine-tunes of three bases: median 47.0%). The 12
versions held on a T4 took 0-100%, median 32.3%. Switching SmolLM2-360M
versions took 7.9-9.7 ms on an L4 against 58.7 ms to upload a full copy from pinned host memory.

    store = VersionStore(model)                         # model already on its device; 16-bit parameters
    store.add("instruct", "path/model.safetensors")     # a safetensors file, a directory of shards, or a state dict
    store.use("instruct")                               # in place, bit-exact
    store.use(None)                                     # back to the base, bit-exact
    store.save("versions.mlcv")
    other = VersionStore.load(fresh_base, "versions.mlcv")

Parameters that are not 16-bit (float32 norms, ...) are kept as full copies per version when they differ.
CUDA uses Triton when available. CPU uses C++ or NumPy. PyTorch is the CUDA fallback.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import copy, itertools, os
from collections import OrderedDict
import numpy as np
import torch

if __package__:
    from .mlcodec_sparse import apply_runs
    from . import mlcodec_packing as packing
else:
    from mlcodec_sparse import apply_runs
    import mlcodec_packing as packing

try:
    import _mlcodec_versions_native as _native
except ImportError:
    _native = None

__all__ = ["VersionStore", "VersionError"]

MAGIC = b"MLCVERS1"
FORMAT = 1
BLK = 1024                                   # values per block (one escape offset per block per stream)
CH = 1 << 20                                 # chunk aligned to blocks and packed bytes
LADDERS = [tuple(c) for r in range(1, 5) for c in itertools.combinations((1, 2, 4, 8), r)]
_ESC = {1: 1, 2: 3, 4: 15, 8: 128}
_LIM = {1: 0, 2: 1, 4: 7, 8: 127}            # largest |difference| a stream holds


class VersionError(ValueError):
    pass


# ---------------------------------------------------------------- host side: differences, ladder choice, packing
def _ordn(u):                                # uint16 bit pattern -> ordered integer (uint16)
    return u ^ ((u >> 15) * 0x7FFF)


def _bits_np(t):                             # a 16-bit tensor -> host uint16 copy of its bit patterns
    return t.detach().reshape(-1).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def _byte_view(flat):
    # PyTorch treats a singleton with stride > 1 as contiguous. Reinterpreting
    # as bytes nevertheless requires a unit stride, even for one element.
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def _same_bits(left, right):
    """Exact equality for stored extras, including signed zeroes and NaNs."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    left, right = left.detach(), right.detach()
    if left.is_contiguous() and right.is_contiguous() and left.device == right.device:
        return torch.equal(_byte_view(left.view(-1)), _byte_view(right.view(-1)))
    # Slice both inputs at identical boundaries even if their strides differ.
    if left.numel() <= CH:
        return torch.equal(_byte_view(left.reshape(-1)), _byte_view(right.to(left.device).reshape(-1)))
    step = max(1, CH // (left.numel() // left.size(0)))
    if step == 1:
        return all(_same_bits(left[i], right[i]) for i in range(left.size(0)))
    return all(_same_bits(left[i:i + step], right[i:i + step]) for i in range(0, left.size(0), step))


def _cost(n, counts, ws):
    """bytes of a ladder: counts[w] = number of values a w-bit stream cannot hold"""
    if ws == (16,):
        return n * 2
    left, tot = n, 0
    for w in ws:
        tot += (left * w + 7) // 8 + ((left + BLK - 1) // BLK) * 4
        left = counts[w]
    return tot + left * 2


def _far(x, w):
    return x != 0 if w == 1 else (x > _LIM[w]) | (x < -_LIM[w])


def _pack_level(d, w, escape_count=None):
    """Pack int16 differences into uint8 codes, int32 offsets, and remaining int16 values."""
    # Wider levels receive exactly the values the previous level could not encode.
    # The count for each width is therefore already known from the initial scan.
    if escape_count is None:
        escape_count = sum(np.count_nonzero(_far(d[i:i + CH], w)) for i in range(0, d.size, CH))
        native = False
    else:
        native = _native is not None
    if escape_count >= 2 ** 31:
        raise VersionError("too many escapes for 32-bit block offsets")
    codes = np.empty((d.size * w + 7) // 8, dtype=np.uint8)
    offsets = np.empty((d.size + BLK - 1) // BLK, dtype=np.int32)
    rest = np.empty(escape_count, dtype=np.int16)
    if native:
        _native.pack_level(d, w, codes, offsets, rest)
        return codes, offsets, rest

    per, carry = 8 // w, 0
    for i in range(0, d.size, CH):
        x = d[i:i + CH]
        far = _far(x, w)
        dst = codes[i // per:(i + x.size + per - 1) // per]
        if w == 8:
            dst[:] = x
            dst[far] = 128
        elif w == 1:
            dst[:] = np.packbits(far, bitorder="little")
        else:
            c = np.zeros(dst.size * per, dtype=np.uint8)
            valid = c[:x.size]
            if w == 2:
                valid[:] = (x == 1)
                valid[x == -1] = 2
            else:
                np.add(x, 7, out=valid, casting="unsafe")
            valid[far] = _ESC[w]
            dst[:] = c[::per]
            for j in range(1, per):
                dst |= c[j::per] << (j * w)
        counts = np.add.reduceat(far, np.arange(0, x.size, BLK), dtype=np.int64)
        end = carry + np.cumsum(counts)
        pos = i // BLK
        offsets[pos] = carry
        offsets[pos + 1:pos + counts.size] = end[:-1]
        if end[-1] > escape_count:
            raise VersionError("inconsistent escape count")
        rest[carry:end[-1]] = x[far]
        carry = int(end[-1])
    if carry != escape_count:
        raise VersionError("inconsistent escape count")
    return codes, offsets, rest


def _unpack_codes(codes, n, w):
    """Expand raw stream codes for validation and small host lookup tables."""
    per = 8 // w
    c = codes.astype(np.uint16)
    if per > 1:
        c = ((c[:, None] >> (np.arange(per, dtype=np.uint16) * w)) & ((1 << w) - 1)).reshape(-1)
    return c[:n].astype(np.int32)


_WEIGHTS = np.arange(1, 252, dtype=np.uint64)


def _checksum_np(u16, start):
    """Compute the two MLCVERS1 sums using just 251 column accumulators."""
    # Each column has a constant positional multiplier. Rotate the factors
    # for a tile that starts partway through the 251-element period.
    stop = u16.size // 251 * 251
    columns = u16[:stop].reshape(-1, 251).sum(axis=0, dtype=np.uint64)
    columns[:u16.size - stop] += u16[stop:]
    offset = start % 251
    weights = np.roll(_WEIGHTS, -offset) if offset else _WEIGHTS
    return int(columns.sum()), int(columns @ weights)


def _analyze(base, ver, out, start):
    """Write the ordered 16-bit difference and count escapes for each possible width."""
    if _native is not None:
        return _native.analyze(base, ver, out, start)
    counts = [0] * 4
    for i in range(0, out.size, CH):
        sl = slice(i, i + CH)
        np.subtract(_ordn(ver[sl]), _ordn(base[sl]), out=out[sl].view(np.uint16))
        magnitude = np.abs(out[sl].astype(np.int32))
        for j, limit in enumerate(_LIM.values()):
            counts[j] += int(np.count_nonzero(magnitude > limit))
    return tuple(counts) + _checksum_np(ver, start)


def _checksum_dev(flat):
    if flat.device.type == "cpu":
        return _checksum_np(_bits_np(flat), 0)
    # Bound verification scratch on CUDA and wait for both totals only once.
    totals = torch.zeros(2, device=flat.device, dtype=torch.int64)
    for i in range(0, flat.numel(), CH):
        x = flat[i:i + CH].to(torch.int64).bitwise_and_(0xFFFF)
        idx = torch.arange(i, i + x.numel(), device=flat.device, dtype=torch.int64)
        idx.remainder_(251).add_(1)
        totals[0].add_(x.sum())
        totals[1].add_(x.mul_(idx).sum())
    return tuple(totals.tolist())


# ---------------------------------------------------------------- device side: the switch
_kern = None


def _kernels():
    global _kern
    if _kern is None:
        try:
            if __package__:  # bundled with mlcodec
                from . import _mlcodec_versions_triton as kernels
            else:
                import _mlcodec_versions_triton as kernels
        except ImportError:
            _kern = False
        else:
            _kern = kernels
    return _kern


def _values_torch(codes, n, w, nxt, carry_from=0):
    """decoded stream values (int32) as torch ops; escapes take nxt entries in order"""
    per = 8 // w
    c = codes.to(torch.int32)
    if per > 1:
        sh = torch.arange(per, device=c.device, dtype=torch.int32) * w
        c = ((c.unsqueeze(1) >> sh) & ((1 << w) - 1)).reshape(-1)
    c = c[:n]
    if w == 1: esc = c == 1; v = torch.zeros_like(c)
    elif w == 2: esc = c == 3; v = torch.where(c == 1, 1, torch.where(c == 2, -1, 0)).to(torch.int32)
    elif w == 4: esc = c == 15; v = c - 7
    else: esc = c == 128; v = torch.where(c >= 128, c - 256, c)
    if nxt.numel():
        # The stored block offset is already on the device. Neither the count
        # nor the presence of escapes needs to synchronize with the host.
        idx = torch.cumsum(esc, 0, dtype=torch.int32).sub_(1).add_(carry_from)
        idx.clamp_(min=0, max=nxt.numel() - 1)
        v = torch.where(esc, torch.index_select(nxt, 0, idx).to(torch.int32), v)
    return v


def _torch_blocks(level, nxt):
    width, length, codes, offsets = level
    per = 8 // width
    for i in range(0, length, CH):
        j = min(length, i + CH)
        chunk = codes[i // per:(j + per - 1) // per]
        yield i, _values_torch(chunk, j - i, width, nxt, offsets[i // BLK])


def _deltas(rec, n):
    """Yield one signed delta per weight in bounded chunks, or scalar zero for the base."""
    if rec is None:
        for _ in range(0, n, CH):
            yield 0
        return
    levels, nxt = rec["dev"]
    if levels[0][0] == 16:
        whole = levels[0][2].view(torch.int16)
        for i in range(0, n, CH):
            yield whole[i:i + CH].to(torch.int32)
        return
    for level in reversed(levels[1:]):
        expanded = nxt.new_empty(level[1])
        for i, block in _torch_blocks(level, nxt):
            expanded[i:i + block.numel()].copy_(block)
        nxt = expanded
    for _, block in _torch_blocks(levels[0], nxt):
        yield block


def _streams(rec, device):
    levels = [(w, n, torch.from_numpy(c).to(device), torch.from_numpy(o).to(device))
              for w, n, c, o in rec["levels"]]
    return levels, torch.from_numpy(rec["top"]).to(device)


def _stage(rec, device):
    """Keep auxiliary sparse indices on the same device and LRU as their codes."""
    dev = _streams(rec, device)
    if "index" in rec:
        rec["block_ids"] = torch.from_numpy(rec["index"]).to(device)
    rec["dev"] = dev


def _decode_table(w):
    # Little-endian codes, with one sentinel for escapes at every width.
    c = _unpack_codes(np.arange(256, dtype=np.uint8), 256 * (8 // w), w)
    if w == 2:
        values = np.array([0, 1, -1, -128], dtype=np.int16)[c]
    else:
        values = np.where(c == 15, -128, c - 7).astype(np.int16)
    return values.reshape(256, -1)


_DECODE = {w: _decode_table(w) for w in (2, 4)}


def _decode_chunk(codes, width, tail, out):
    if hasattr(_native, "decode"):
        _native.decode(codes, width, tail, out)
        return
    if width == 8:
        out[:] = codes.view(np.int8)
    elif width == 1:
        out.fill(0)
    else:
        out[:] = _DECODE[width][codes].reshape(-1)[:out.size]
    if tail.size:
        mask = (np.unpackbits(codes, bitorder="little", count=out.size).view(np.bool_)
                if width == 1 else out == -128)
        out[mask] = tail


def _decode_span(rec, index, start, end):
    levels = rec['levels']
    if index == len(levels) or start == end:
        return rec["top"][start:end]
    w, size, codes, offsets = levels[index]
    if w == 16:
        return codes.view(np.int16)[start:end]
    # A slice of a deeper level can start inside a block. Round outwards
    # to use its validated offsets, then return only the requested span.
    i = start // BLK * BLK
    j = min(size, (end + BLK - 1) // BLK * BLK)
    total = levels[index + 1][1] if index + 1 < len(levels) else rec["top"].size
    left = int(offsets[i // BLK])
    right = int(offsets[j // BLK]) if j < size else total
    tail = _decode_span(rec, index + 1, left, right)
    per = 8 // w
    out = np.empty(j - i, dtype=np.int16)
    _decode_chunk(codes[i // per:(j + per - 1) // per], w, tail, out)
    return out[start - i:end - i]


def _host_chunks(rec, n):
    """Decode one bounded range at a time, including all its exception levels."""
    if rec is None:
        for _ in range(0, n, CH):
            yield None
        return
    for i in range(0, n, CH):
        yield _decode_span(rec, 0, i, min(i + CH, n))


def _sparse_mask(n):
    return np.empty((n + BLK - 1) // BLK, dtype=np.bool_)


def _mark_blocks(mask, start, part):
    flags = np.bitwise_or.reduceat(part, np.arange(0, part.size, BLK)) != 0
    pos = start // BLK
    mask[pos:pos + flags.size] = flags


def _select_blocks(rec, mask, n, sparse):
    """Derive runtime indices from decoded values, never from unchecked metadata."""
    active = int(np.count_nonzero(mask))
    rec["changed_blocks"] = active
    if sparse is True or 2 * active <= mask.size:
        edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
        if sparse is True or edges.size * 16 <= mask.size:
            runs = edges.astype(np.int64, copy=False).reshape(-1, 2)
            runs *= BLK
            if runs.size:
                runs[-1, 1] = min(runs[-1, 1], n)
            rec["runs"] = runs
    if sparse is True and active < mask.size and mask.size <= 2 ** 31:
        rec["index"] = np.flatnonzero(mask).astype(np.int32)


def _validate_sparse(sparse):
    if type(sparse) is not bool and not (isinstance(sparse, str) and sparse == "auto"):
        raise VersionError("sparse must be a boolean or 'auto'")


def _apply_nested(raw, rec, direction):
    """Decode only nested exceptions and update live weights in the native loop."""
    width, n, codes, offsets = rec["levels"][0]
    per = 8 // width
    for start in range(0, n, CH):
        end = min(n, start + CH)
        left = int(offsets[start // BLK])
        right = int(offsets[end // BLK]) if end < n else rec["levels"][1][1]
        tail = _decode_span(rec, 1, left, right)
        packed = codes[start // per:(end + per - 1) // per]
        _native.apply_delta(raw[start:end], packed, width, tail, direction)


def _is_unchanged(rec):
    # In a validated 1-bit stream only exceptions can encode nonzero values.
    if rec is None:
        return True
    levels = rec["levels"]
    return levels[0][0] == 1 and (levels[1][1] if len(levels) > 1 else rec["top"].size) == 0


def _switch_cpu(flat, before, after):
    if _is_unchanged(before):
        before = None
    if _is_unchanged(after):
        after = None
    if before is None and after is None:
        return
    n = flat.numel()
    raw = flat.numpy().view(np.uint16)
    if (before is None) != (after is None):
        rec = after if before is None else before
        levels = rec["levels"]
        if "runs" in rec:
            return apply_runs(raw, rec, 1 if before is None else -1, _native, _decode_chunk)
        if levels[0][0] != 16 and hasattr(_native, "apply_delta"):
            if len(levels) > 1:
                return _apply_nested(raw, rec, 1 if before is None else -1)
            width, _, codes, _ = levels[0]
            threads = rec.get("cpu_threads", 1)
            extra = (threads,) if threads > 1 and hasattr(_native, "simd_backend") else ()
            _native.apply_delta(raw, codes, width, rec["top"], 1 if before is None else -1, *extra)
            return
    for i, old, new in zip(range(0, n, CH), _host_chunks(before, n), _host_chunks(after, n)):
        x = raw[i:i + CH]
        ordered = x ^ ((x >> 15) * 0x7FFF)
        if old is not None:
            ordered -= old.view(np.uint16)
        if new is not None:
            ordered += new.view(np.uint16)
        x[:] = ordered ^ ((ordered >> 15) * 0x7FFF)


def _switch(flat, before, after):
    """A -> B in one pass over the weights. The base has delta zero."""
    if (flat.device.type == "cpu"
            and all(r is None or "levels" in r for r in (before, after))):
        return _switch_cpu(flat, before, after)
    kernels = _kernels() if flat.is_cuda else False
    if kernels:
        with torch.cuda.device(flat.device):
            kernels.switch(flat, before, after, BLK)
        return
    n = flat.numel()
    for chunk, old, new in zip(flat.split(CH), _deltas(before, n), _deltas(after, n)):
        bits = chunk.to(torch.int32) & 0xFFFF
        ordered = bits ^ ((bits >> 15) * 0x7FFF)
        ordered = (ordered - old + new) & 0xFFFF
        chunk.copy_((ordered ^ ((ordered >> 15) * 0x7FFF)).to(torch.int16))


# ---------------------------------------------------------------- the store
def _tensor_tiles(tensor, start=0):
    """Yield C-order tiles. Reshaping a strided source never copies more than CH values."""
    if tensor.numel() == 0:
        return
    if tensor.is_contiguous():
        flat = tensor.view(-1)
        for pos in range(0, flat.numel(), CH):
            yield start + pos, flat[pos:pos + CH]
        return
    if tensor.numel() <= CH:
        yield start, tensor.reshape(-1)
        return
    row = tensor.numel() // tensor.shape[0]
    if row > CH:
        for i in range(tensor.shape[0]):
            yield from _tensor_tiles(tensor[i], start + row * i)
    else:
        step = CH // row
        for i in range(0, tensor.shape[0], step):
            yield start + row * i, tensor[i:i + step].reshape(-1)


def _open_source(source):
    """name -> callable returning that tensor (CPU), from a state dict, a safetensors file, or a directory of shards"""
    if hasattr(source, "_mlcv_tensors"):
        return source._mlcv_tensors()
    if isinstance(source, dict):
        return {k: (lambda v=v: v) for k, v in source.items()}
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("Install safetensors to add a file or shard directory") from exc
    files = [source] if os.path.isfile(source) else sorted(
        os.path.join(source, f) for f in os.listdir(source) if f.endswith(".safetensors"))
    if not files: raise VersionError("no .safetensors file in %s" % source)
    out = {}
    for f in files:
        with safe_open(f, "pt") as h:
            for k in h.keys(): out[k] = (lambda f=f, k=k: _read_one(f, k))
    return out


def _read_one(f, k):
    from safetensors import safe_open
    with safe_open(f, "pt") as h: return h.get_tensor(k)


class VersionStore:
    """Versions of one base model, held as packed differences next to it, switched in place (see the module doc)."""

    def __init__(self, model, *, cache_bytes=None, cpu_threads=1):
        """A byte limit enables on-demand LRU residency of packed 16-bit deltas."""
        if cache_bytes is not None and (type(cache_bytes) is not int or cache_bytes <= 0):
            raise VersionError("cache_bytes must be a positive integer or None")
        if type(cpu_threads) is not int or not 1 <= cpu_threads <= 256:
            raise VersionError("cpu_threads must be an integer between 1 and 256")
        self.cpu_threads = cpu_threads
        self.cache_bytes = cache_bytes
        self.mapped = False
        self._resident = OrderedDict()
        self._used = 0
        self._pairs = {}
        self._active_pair = None
        self._stats = dict(hits=0, misses=0, evictions=0, via_base=0, pair_switches=0)
        self.model = model; self._layout = []; self._other = {}; off = 0; dev = None
        for name, p in model.named_parameters():
            if p.dtype in (torch.bfloat16, torch.float16):
                if dev is None: dev = p.device
                elif p.device != dev: raise VersionError("all 16-bit parameters must be on one device (%s, %s)" % (dev, p.device))
                self._layout.append((name, p, off, p.numel())); off += p.numel()
            else:
                self._other[name] = p
        if not off: raise VersionError("the model has no bfloat16 / float16 values")
        self.device = dev; self.n = off
        self._spec = {key: (p.shape, p.dtype) for key, p, _, _ in self._layout}
        flat = torch.empty(off, dtype=torch.int16, device=dev)
        for name, p, a, n in self._layout:                         # one flat buffer; each parameter becomes a view
            flat[a:a + n].copy_(p.detach().reshape(-1).view(torch.int16))
            p.data = flat[a:a + n].view(p.dtype).view(p.shape)
        self.flat = flat
        self._base_other = {k: p.detach().clone() for k, p in self._other.items()}
        self.base_check = _checksum_dev(flat)
        self.versions = {}; self.current = None
        self._invalid = False

    def _require_valid(self):
        if self._invalid:
            raise VersionError("invalid model state after a failed switch or verification, reload a clean base")

    def _copy_live(self, device):
        """Copy just the current inference model and its single 16-bit buffer."""
        self._require_valid()
        flat = self.flat.detach().to(device=device, copy=True)
        # Bind every parameter before deepcopy to avoid duplicate weight storage.
        memo = {}
        for _, p, start, n in self._layout:
            view = flat.narrow(0, start, n).view(p.dtype).view(p.shape)
            memo[id(p)] = torch.nn.Parameter(view, requires_grad=p.requires_grad)
        for p in self._other.values():
            tensor = p.detach().to(flat.device, copy=True)
            memo[id(p)] = torch.nn.Parameter(tensor, requires_grad=p.requires_grad)
        for buf in self.model.buffers():
            if id(buf) not in memo:
                memo[id(buf)] = buf.detach().to(flat.device, copy=True)
        expected = {k: memo[id(p)] for k, p in self.model.named_parameters()}
        buffers = {k: memo[id(t)] for k, t in self.model.named_buffers()}
        model = copy.deepcopy(self.model, memo)
        params = dict(model.named_parameters())
        copied = dict(model.named_buffers())
        if (model is self.model or params.keys() != expected.keys() or copied.keys() != buffers.keys()
                or any(params[k] is not p for k, p in expected.items())
                or any(copied[k] is not t for k, t in buffers.items())):
            raise VersionError("deepcopy did not preserve independent parameters and buffers")
        return model, flat

    @torch.inference_mode(False)
    @torch.no_grad()
    def copy_to(self, device):
        """Copy an inference store using one destination allocation for 16-bit weights.

        Prepare a pair on CPU first to upload only its live streams. The new
        model has independent weights, buffers and cache state. Packed host
        arrays are shared read-only. Requires a deepcopy-compatible module.
        """
        replica = copy.copy(self)
        replica.model, replica.flat = self._copy_live(device)
        target = replica.device = replica.flat.device
        params = dict(replica.model.named_parameters())
        replica._layout = [(k, params[k], start, n) for k, _, start, n in self._layout]
        replica._other = {k: params[k] for k in self._other}
        replica._base_other = {k: t.to(target, copy=True) for k, t in self._base_other.items()}

        records = {}

        def copy_record(rec):
            local = {k: v for k, v in rec.items() if k not in ("dev", "block_ids")}
            if "other" in rec:
                where = "cpu" if self.cache_bytes is not None else target
                local["other"] = {k: t.to(where, copy=True) for k, t in rec["other"].items()}
            if "dev" in rec:
                _stage(local, target)
            records[id(rec)] = local
            return local

        replica.versions = {k: copy_record(r) for k, r in self.versions.items()}
        replica._pairs = {k: copy_record(r) for k, r in self._pairs.items()}
        replica._active_pair = records.get(id(self._active_pair))
        replica._resident = OrderedDict((id(records[k]), records[k]) for k in self._resident)
        replica._stats = self._stats.copy()
        return replica

    # -- building
    def add(self, name, source, verify=True, *, streaming=False):
        """Pack a version (source: state dict, safetensors file, or directory of shards) and keep it on the device."""
        self._require_valid()
        if name is None:
            raise VersionError("None is reserved for the base")
        if not isinstance(name, (str, int, float)) or (isinstance(name, float) and not np.isfinite(name)):
            raise VersionError("use a string or a finite number for a version name")
        if name in self.versions: raise VersionError("version %r exists" % name)
        if type(streaming) is not bool:
            raise VersionError("streaming must be a boolean")
        get = _open_source(source)
        if self.current is not None: self.use(None)
        missing = [k for k, _, _, _ in self._layout if k not in get]
        counts = dict.fromkeys(_LIM, 0)
        checks = []

        def differences():
            s1 = s2 = 0
            for pname, p, a, n in self._layout:
                source = get[pname]().detach() if pname in get else None
                if source is not None and source.shape != p.shape:
                    raise VersionError("%s has shape %s, expected %s" % (pname, tuple(source.shape), tuple(p.shape)))
                tensor = self.flat[a:a + n] if source is None else source
                for start, tile in _tensor_tiles(tensor):
                    end = start + tile.numel()
                    base = _bits_np(self.flat[a + start:a + end])
                    ver = base if source is None else _bits_np(tile.to(p.dtype))
                    part = np.empty(end - start, np.int16)
                    stats = _analyze(base, ver, part, a + start)
                    if not checks:
                        for width, count in zip(_LIM, stats):
                            counts[width] += count
                    s1 += stats[4]
                    s2 += stats[5]
                    yield part
                    del ver, base, tile
                del tensor, source
            checks.append((s1, s2))

        if streaming:
            for _ in differences():
                pass
            rec = packing.pack_chunks(differences, self.n, counts=counts, cache_bytes=self.cache_bytes)
            if checks[0] != checks[1]:
                raise VersionError("checkpoint changed between streaming passes")
        else:
            d = np.empty(self.n, np.int16)
            pos = 0
            for part in differences():
                d[pos:pos + part.size] = part
                pos += part.size
            rec = self._pack(d, counts)
            del d
        other = {}
        for k, p in self._other.items():
            if k in get:
                t = get[k]().detach()
                if t.shape != p.shape:
                    raise VersionError("%s has shape %s, expected %s" % (k, tuple(t.shape), tuple(p.shape)))
                t = t.to(device=p.device, dtype=p.dtype)
                if not _same_bits(t, self._base_other[k]):
                    other[k] = t.clone()
        rec.update(check=checks[0], other=other, missing=missing)
        self._to_device(rec)
        self.versions[name] = rec
        if verify:
            try:
                self.use(name, verify=True)
                self.use(None, verify=True)
            except VersionError:
                del self.versions[name]
                if self._resident.pop(id(rec), None) is not None:
                    self._used -= rec["size"]
                raise
        return self.info(name)

    def _pack(self, d, counts, *, single_level=False):
        # A frequently used pair can feed literal exceptions straight into
        # the switch kernel. No expanded exception array or preparation kernel.
        ws = packing.choose_ladder(self.n, counts, single_level, self.cache_bytes)
        if ws == (16,):
            # d is an owned temporary. Keep it directly when packing cannot save space.
            levels = [(16, self.n, d.view(np.uint8), np.empty(0, np.int32))]
            cur = np.empty(0, np.int16)
        else:
            levels, cur = [], d
            for w in ws:
                codes, offs, rest = _pack_level(cur, w, counts[w])
                levels.append((w, cur.size, codes, offs))
                cur = rest
        return {"ladder": list(ws), "levels": levels, "top": cur}

    def _to_device(self, rec, *, defer=False):
        """Register host storage. A bounded store defers uploads until the first use."""
        rec["cpu_threads"] = self.cpu_threads
        rec["size"] = sum(c.nbytes + o.nbytes for _, _, c, o in rec["levels"]) + rec["top"].nbytes
        if "index" in rec:
            # A compact ladder may fit the cache even when its auxiliary index does not.
            if self.cache_bytes is not None and rec["size"] + rec["index"].nbytes > self.cache_bytes:
                del rec["index"]
            else:
                rec["size"] += rec["index"].nbytes
        if self.cache_bytes is None:
            if not defer:
                _stage(rec, self.device)
        elif rec["size"] > self.cache_bytes:
            raise VersionError(f"delta needs {rec['size']} bytes, cache limit is {self.cache_bytes}")
        else:
            # Changed FP32 extras are copied directly from host on activation.
            rec["other"] = {k: t.cpu() for k, t in rec.get("other", {}).items()}

    def _release(self, rec, *, eviction=True):
        """Drop device streams only. The host copy and live weights remain valid."""
        if rec.pop("dev", None) is None:
            return
        rec.pop("block_ids", None)
        if self._resident.pop(id(rec), None) is not None:
            self._used -= rec["size"]
        if eviction:
            self._stats["evictions"] += 1

    def _ensure(self, rec):
        if rec is None:
            return
        if self.cache_bytes is None:
            if "dev" not in rec:
                _stage(rec, self.device)
            return
        key = id(rec)
        if key in self._resident:
            self._resident.move_to_end(key)
            self._stats["hits"] += 1
            return
        self._stats["misses"] += 1
        while self._used + rec["size"] > self.cache_bytes:
            self._release(next(iter(self._resident.values())))
        _stage(rec, self.device)
        self._resident[key] = rec
        self._used += rec["size"]

    def cache_info(self):
        """Packed data only, excluding the working model, scratch buffers and FP32 copies."""
        streams = list(self.versions.values()) + list(self._pairs.values())
        total = sum(r["size"] for r in streams)
        used = sum(r["size"] for r in streams if "dev" in r)
        return dict(self._stats, limit_bytes=self.cache_bytes, resident_bytes=used,
                    packed_bytes=total, resident_versions=[k for k, v in self.versions.items() if "dev" in v],
                    resident_pairs=[p["path"] for p in self._pairs.values() if "dev" in p])

    def pair_info(self):
        """Describe registered shortcuts, including cold ones. No uploads occur."""
        return [dict(path=r["path"], bytes=r["size"], exclusive=r["exclusive"],
                     levels=len(r["levels"]), resident="dev" in r,
                     sparse_cpu="runs" in r, indexed_cuda="index" in r,
                     changed_blocks=r.get("changed_blocks"))
                for r in self._pairs.values()]

    def add_pair(self, a, b, *, exclusive=True, sparse="auto", streaming=False):
        """Pack B minus A for both directions. By default only the shortcut
        stays on device for this pair. Set exclusive=False to keep ordinary
        deltas available for frequent transitions outside the pair.
        sparse="auto" skips large unchanged CPU ranges when worthwhile.
        True also builds an experimental Triton block index. False disables both.
        """
        self._require_valid()
        _validate_sparse(sparse)
        if type(streaming) is not bool:
            raise VersionError("streaming must be a boolean")
        if type(exclusive) is not bool:
            raise VersionError("exclusive must be a boolean")
        if a == b or a not in self.versions or b not in self.versions:
            raise VersionError("a pair needs two different registered versions")
        key = frozenset((a, b))
        if key in self._pairs:
            raise VersionError("pair already registered")
        mask = _sparse_mask(self.n) if sparse is not False else None
        counts = dict.fromkeys(_LIM, 0)

        def differences(scan=False):
            src = _host_chunks(self.versions[a], self.n)
            dst = _host_chunks(self.versions[b], self.n)
            for start, old, new in zip(range(0, self.n, CH), src, dst):
                part = np.subtract(new, old, dtype=np.int16)
                if scan:
                    magnitude = np.abs(part.astype(np.int32))
                    for width, limit in _LIM.items():
                        counts[width] += int(np.count_nonzero(magnitude > limit))
                    if mask is not None:
                        _mark_blocks(mask, start, part)
                yield part

        if streaming:
            for _ in differences(scan=True):
                pass
            rec = packing.pack_chunks(differences, self.n, counts=counts,
                                      single_level=exclusive, cache_bytes=self.cache_bytes)
        else:
            d = np.empty(self.n, np.int16)
            for start, part in zip(range(0, self.n, CH), differences(scan=True)):
                d[start:start + part.size] = part
            rec = self._pack(d, counts, single_level=exclusive)
        rec["path"] = (a, b)
        rec["exclusive"] = exclusive
        if mask is not None and len(rec["levels"]) == 1:
            _select_blocks(rec, mask, self.n, sparse)
        self._to_device(rec, defer=exclusive)
        self._pairs[key] = rec
        return {"path": (a, b), "bytes": rec["size"], "share_of_copy": rec["size"] / (2 * self.n),
                "exclusive": exclusive, "levels": len(rec["levels"])}

    def remove_pair(self, a, b):
        """Drop a shortcut without touching either version or the active weights."""
        rec = self._pairs.pop(frozenset((a, b)), None)
        if rec is None:
            raise VersionError("unknown pair")
        if self._active_pair is rec:
            self._active_pair = None
        self._release(rec, eviction=False)

    def _leave_pair(self):
        if self._active_pair is not None:
            self._release(self._active_pair)
            self._active_pair = None

    def _activate_pair(self, pair):
        if self._active_pair is not pair:
            self._leave_pair()
            if pair["exclusive"]:
                # Release endpoints before uploading the shortcut.
                for name in pair["path"]:
                    self._release(self.versions[name])
        self._ensure(pair)
        if pair["exclusive"]:
            self._active_pair = pair

    def prepare_pair(self, a, b, *, verify=True):
        """Select A and stage the A/B shortcut before serving the first request."""
        self._require_valid()
        pair = self._pairs.get(frozenset((a, b)))
        if pair is None:
            raise VersionError("unknown pair")
        if self.current is None and pair["exclusive"]:
            self._release(self.versions[b])
        self.use(a, verify=verify)
        self._activate_pair(pair)

    # -- switching
    def _matches(self, name, model, flat):
        """Check the live parameter bindings, both 16-bit sums and every extra."""
        rec = self.versions.get(name)
        expected = self.base_check if rec is None else tuple(rec["check"])
        if _checksum_dev(flat) != expected:
            return False
        params = dict(model.named_parameters())
        if len(params) != len(self._layout) + len(self._other):
            return False
        for key, original, start, n in self._layout:
            param = params.get(key)
            if (param is None or param.device != flat.device or (param.shape, param.dtype) != self._spec[key]
                    or (model is self.model and param is not original) or not param.is_contiguous()
                    or (n and param.data_ptr() != flat.data_ptr() + 2 * start)):
                return False
        extras = {} if rec is None else rec["other"]
        return all(k in params and (model is not self.model or params[k] is self._other[k])
                   and _same_bits(params[k], extras.get(k, base)) for k, base in self._base_other.items())

    def _recover_base(self, after):
        """Leave the store blocked unless rollback can prove it recovered the base."""
        self._leave_pair()
        if after is not None:
            self._ensure(after)
            _switch(self.flat, after, None)
        for key, original in self._base_other.items():
            self._other[key].data.copy_(original)
        if self._matches(None, self.model, self.flat):
            self.current = None
            self._invalid = False

    def use(self, name, verify=False):
        """Switch in place. Explicit verification also checks an already live version."""
        self._require_valid()
        if name == self.current:
            if verify and not self._matches(name, self.model, self.flat):
                self._invalid = True
                raise VersionError(f"active version {name!r} checksum mismatch, reload a clean base")
            return
        if name is not None and name not in self.versions:
            raise VersionError("no version %r" % (name,))
        before = self.versions.get(self.current)
        after = self.versions.get(name)
        pair = self._pairs.get(frozenset((self.current, name))) if self._pairs else None
        if pair is not None:
            self._activate_pair(pair)
            src, dst = (None, pair) if self.current == pair["path"][0] else (pair, None)
        else:
            self._leave_pair()
            if (self.cache_bytes is not None and before is not None and after is not None
                    and before["size"] + after["size"] > self.cache_bytes):
                # Only one delta fits. Undo the current version before evicting it.
                self._stats["via_base"] += 1
                self.use(None, verify=verify)
                return self.use(name, verify=verify)
            self._ensure(before)
            self._ensure(after)
            src, dst = before, after

        # A failed kernel or an interrupted copy may have modified some weights.
        # Do not let the next request reuse them under the old version name.
        self._invalid = True
        _switch(self.flat, src, dst)
        if pair is not None:
            self._stats["pair_switches"] += 1
        old_other = before["other"] if before is not None else {}
        new_other = after["other"] if after is not None else {}
        for k in old_other.keys() - new_other.keys():
            self._other[k].data.copy_(self._base_other[k])
        for k, t in new_other.items():
            self._other[k].data.copy_(t)
        if verify and not self._matches(name, self.model, self.flat):
            self._recover_base(after)
            detail = ", reload a clean base" if self._invalid else ""
            raise VersionError(f"version {name!r} did not rebuild bit for bit (checksum mismatch){detail}")
        self.current = name
        self._invalid = False

    # -- reporting
    def info(self, name):
        rec = self.versions[name]
        nb = rec["size"]
        lad = "whole" if list(rec["ladder"]) == [16] else "-".join(map(str, list(rec["ladder"]) + [16]))
        return {"name": name, "ladder": lad, "bytes": nb,
                "share_of_copy": nb / (self.n * 2), "other_tensors": len(rec["other"]), "missing": len(rec["missing"])}

    def memory_bytes(self):
        return sum(rec["size"] for rec in self.versions.values())

    # -- files
    def save(self, path, *, include_pairs=False, sparse_file=False, legacy=False):
        """Stream a base-state archive. Use legacy=True for the original header."""
        self._require_valid()
        if __package__:
            from .mlcodec_writer import save_versions
        else:
            from mlcodec_writer import save_versions
        save_versions(self, path, include_pairs=include_pairs, sparse_file=sparse_file, legacy=legacy)

    @classmethod
    def load(cls, model, path, verify=True, *, loader="auto", cache_bytes=None, mapped=False, names=None,
             sparse="auto", cpu_threads=1, strict_base=False):
        """Attach an archive to its base. Keep mapped source files immutable.

        With names specified, read only selected payloads and pairs whose two
        endpoints were selected. Other payloads are skipped without verification.
        strict_base=True requires the additional shape and base checks in 0.5 archives.
        """
        if __package__:
            from .mlcodec_loader import load_versions
        else:
            from mlcodec_loader import load_versions
        _validate_sparse(sparse)
        return load_versions(cls, model, path, verify, loader=loader, cache_bytes=cache_bytes,
                             mapped=mapped, names=names, sparse=sparse, cpu_threads=cpu_threads,
                             strict_base=strict_base)

    def _restore_pair(self, rec, verify, sparse):
        """Rebuild shortcuts and their indices during the same bounded scan."""
        a, b = rec["path"]
        mask = _sparse_mask(self.n) if sparse is not False and len(rec["levels"]) == 1 else None
        if verify or mask is not None:
            if verify:
                left = _host_chunks(self.versions[a], self.n)
                right = _host_chunks(self.versions[b], self.n)
            for start, direct in zip(range(0, self.n, CH), _host_chunks(rec, self.n)):
                if verify and not np.array_equal(np.subtract(next(right), next(left), dtype=np.int16), direct):
                    raise VersionError("pair delta does not match its endpoints")
                if mask is not None:
                    _mark_blocks(mask, start, direct)
            if mask is not None:
                _select_blocks(rec, mask, self.n, sparse)
        self._to_device(rec, defer=rec["exclusive"])

    def _parse(self, v, payload, validate_level=None, *, mapped=False, pair=False):
        """Validate the complete structure before exposing any streams to kernels."""
        def array(dtype, size, offset):
            view = np.frombuffer(payload, dtype, size, offset)
            return view if mapped else view.copy()

        levels, p, expect_n = [], 0, self.n
        ladder = v.get("ladder")
        if ladder == [16]:                                               # a version kept whole (not a fine-tune of the base)
            if len(v["levels"]) != 1 or v["levels"][0] != [16, self.n, 2 * self.n, 0] or v["top"] != 0:
                raise VersionError("whole-version sizes inconsistent")
            c = array(np.uint8, 2 * self.n, p); p += 2 * self.n
            levels.append((16, self.n, c, np.zeros(0, np.int32))); expect_n = 0
        elif not (isinstance(ladder, list) and ladder and all(w in (1, 2, 4, 8) for w in ladder) and ladder == sorted(set(ladder))):
            raise VersionError("bad ladder %r" % (ladder,))
        if len(v["levels"]) != len(ladder): raise VersionError("ladder and levels disagree")
        for (w, n, nc, no), lw in ([] if ladder == [16] else zip(v["levels"], ladder)):
            if w != lw or n != expect_n: raise VersionError("level sizes inconsistent")
            if nc != (n + 8 // w - 1) // (8 // w) or no != (n + BLK - 1) // BLK: raise VersionError("level byte counts inconsistent")
            c = array(np.uint8, nc, p); p += nc
            o = array(np.int32, no, p); p += no * 4
            if validate_level is not None:
                expect_n = validate_level(c, np.require(o, requirements=["A"]), n, w)
                levels.append((w, n, c, o))
                continue
            per = 8 // w
            expect_n = 0
            for i in range(0, n, CH):
                j = min(n, i + CH)
                e = _unpack_codes(c[i // per:(j + per - 1) // per], j - i, w) == _ESC[w]
                cnt = np.add.reduceat(e, np.arange(0, j - i, BLK), dtype=np.int64)
                ends = np.cumsum(cnt) + expect_n
                if not np.array_equal(o[i // BLK:i // BLK + cnt.size], ends - cnt):
                    raise VersionError("block offsets do not match the codes")
                expect_n = int(ends[-1])
            levels.append((w, n, c, o))
        if v["top"] != expect_n: raise VersionError("top stream size does not match the escapes")
        top = array(np.int16, v["top"], p); p += v["top"] * 2
        other = {}
        for k, dt, shape, nb in v["other"]:
            if k not in self._other or dt != str(self._other[k].dtype).split(".")[-1]:
                raise VersionError("unknown extra tensor %r" % k)
            if not nb:
                t = torch.empty_like(self._other[k], device="cpu")
            else:
                t = torch.frombuffer(bytearray(payload[p:p + nb]), dtype=torch.uint8).view(self._other[k].dtype).reshape(shape)
            p += nb
            if t.shape != self._other[k].shape: raise VersionError("extra tensor %r has the wrong shape" % k)
            other[k] = t if self.cache_bytes is not None else t.to(self._other[k].device)
        if p != len(payload):
            raise VersionError("payload size mismatch")
        if pair:
            rec = dict(ladder=ladder, levels=levels, top=top, exclusive=v["exclusive"], path=tuple(v["path"]))
            return rec
        rec = {"ladder": ladder, "levels": levels, "top": top, "check": tuple(v["check"]), "other": other, "missing": v.get("missing", [])}
        self._to_device(rec); return rec
