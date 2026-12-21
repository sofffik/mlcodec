"""mlcodec.versions: many fine-tuned versions of ONE base model held on one GPU, switched in place, bit for bit.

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
    store.save("versions.mlcv"); other = VersionStore.load(model, "versions.mlcv")

Parameters that are not 16-bit (float32 norms, ...) are kept as full copies per version when they differ.
Without Triton (CPU, or a GPU without it) the same switch runs as torch operations: correct, slower.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import hashlib, itertools, json, os, struct
import numpy as np
import torch

MAGIC = b"MLCVERS1"
FORMAT = 1
BLK = 1024                                   # values per block (one escape offset per block per stream)
CH = 1 << 24                                 # host chunk (multiple of BLK and of 8)
LADDERS = [tuple(c) for r in range(1, 5) for c in itertools.combinations((1, 2, 4, 8), r)]
_ESC = {1: 1, 2: 3, 4: 15, 8: 128}
_LIM = {1: 0, 2: 1, 4: 7, 8: 127}            # largest |difference| a stream holds
_DT = {"bfloat16": torch.bfloat16, "float16": torch.float16}


class VersionError(ValueError):
    pass


# ---------------------------------------------------------------- host side: differences, ladder choice, packing
def _ordn(u):                                # uint16 bit pattern -> ordered integer (uint16)
    return (u ^ np.where(u >> 15, 0x7FFF, 0).astype(np.uint16)).astype(np.uint16)


def _bits_np(t):                             # a 16-bit tensor -> host uint16 copy of its bit patterns
    return t.detach().reshape(-1).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def _cost(n, counts, ws):
    """bytes of a ladder: counts[w] = number of values a w-bit stream cannot hold"""
    left, tot = n, 0.0
    for w in ws:
        tot += left * w / 8 + ((left + BLK - 1) // BLK) * 4
        left = counts[w]
    return tot + left * 2


def _far(x, w):
    return x != 0 if w == 1 else (x > _LIM[w]) | (x < -_LIM[w])


def _pack_level(d, w):
    """d: int16 host array -> (codes uint8, block offsets int32, values that did not fit int16), chunk by chunk"""
    per = 8 // w; codes, offs, rest, carry = [], [], [], 0
    for i in range(0, d.size, CH):
        x = d[i:i + CH]; far = _far(x, w)
        if w == 1: c = far.astype(np.uint8)
        elif w == 2:
            c = np.zeros(x.size, np.uint8); c[x == 1] = 1; c[x == -1] = 2; c[far] = 3
        elif w == 4:
            c = (np.clip(x, -7, 7) + 7).astype(np.uint8); c[far] = 15
        else:
            c = x.astype(np.int8).view(np.uint8).copy(); c[far] = 128
        pad = (-c.size) % per
        if pad: c = np.append(c, np.zeros(pad, np.uint8))
        if per > 1:
            c = c.reshape(-1, per).astype(np.uint16); p = np.zeros(c.shape[0], np.uint16)
            for j in range(per): p |= c[:, j] << (j * w)
            c = p.astype(np.uint8)
        codes.append(c)
        cnt = np.add.reduceat(far.astype(np.int64), np.arange(0, x.size, BLK))
        offs.append((carry + np.concatenate(([0], np.cumsum(cnt)[:-1]))).astype(np.int64))
        carry += int(far.sum()); rest.append(x[far])
    o = np.concatenate(offs) if offs else np.zeros(0, np.int64)
    if carry >= 2 ** 31: raise VersionError("too many escapes for 32-bit block offsets")
    return (np.concatenate(codes) if codes else np.zeros(0, np.uint8)), o.astype(np.int32), \
           (np.concatenate(rest) if rest else np.zeros(0, np.int16)).astype(np.int16)


def _unpack_codes(codes, n, w):
    """host decode of a stream's codes -> (escape mask, value) for validation and the torch fallback"""
    per = 8 // w
    c = codes.astype(np.uint16)
    if per > 1:
        c = ((c[:, None] >> (np.arange(per, dtype=np.uint16) * w)) & ((1 << w) - 1)).reshape(-1)
    return c[:n].astype(np.int32)


def _checksum_np(u16, start):
    """(sum of values, sum of value * (index mod 251 + 1)) over a uint16 run that starts at global index `start`"""
    s1 = s2 = 0
    for i in range(0, u16.size, CH):
        x = u16[i:i + CH].astype(np.int64); idx = (np.arange(start + i, start + i + x.size, dtype=np.int64) % 251) + 1
        s1 += int(x.sum()); s2 += int((x * idx).sum())
    return s1, s2


def _checksum_dev(flat):
    s1 = s2 = 0
    for i in range(0, flat.numel(), CH):
        x = flat[i:i + CH].to(torch.int64) & 0xFFFF
        idx = (torch.arange(i, i + x.numel(), device=flat.device, dtype=torch.int64) % 251) + 1
        s1 += int(x.sum()); s2 += int((x * idx).sum())
    return s1, s2


# ---------------------------------------------------------------- device side: the switch
_kern = None
def _kernels():
    global _kern
    if _kern is None:
        try:
            import triton, triton.language as tl
        except Exception:
            _kern = False; return _kern

        @triton.jit
        def level_kernel(codes, offs, nxt, out, n, W: tl.constexpr, BLOCK: tl.constexpr):
            pid = tl.program_id(0).to(tl.int64); i = pid * BLOCK + tl.arange(0, BLOCK); m = i < n          # 64-bit: models above 2^31 values (Qwen2.5-3B has 3.09 G) overflowed
            PER: tl.constexpr = 8 // W
            byte = tl.load(codes + i // PER, mask=m, other=0).to(tl.int32)
            c = (byte >> ((i % PER) * W)) & ((1 << W) - 1)
            if W == 1:
                esc = c == 1; v = tl.zeros_like(c)
            elif W == 2:
                esc = c == 3; v = tl.where(c == 1, 1, tl.where(c == 2, -1, 0))
            elif W == 4:
                esc = c == 15; v = c - 7
            else:
                esc = c == 128; v = tl.where(c >= 128, c - 256, c)
            esc = esc & m
            rank = tl.cumsum(esc.to(tl.int32), axis=0) - 1
            base = tl.load(offs + pid)
            w = tl.load(nxt + base + rank, mask=esc, other=0).to(tl.int32)
            v = tl.where(esc, w, v)
            tl.store(out + i, v.to(tl.int16), mask=m)

        @triton.jit
        def apply_kernel(codes, offs, nxt, basebits, n, sign, W: tl.constexpr, BLOCK: tl.constexpr):
            pid = tl.program_id(0).to(tl.int64); i = pid * BLOCK + tl.arange(0, BLOCK); m = i < n          # 64-bit: models above 2^31 values (Qwen2.5-3B has 3.09 G) overflowed
            PER: tl.constexpr = 8 // W
            byte = tl.load(codes + i // PER, mask=m, other=0).to(tl.int32)
            c = (byte >> ((i % PER) * W)) & ((1 << W) - 1)
            if W == 1:
                esc = c == 1; v = tl.zeros_like(c)
            elif W == 2:
                esc = c == 3; v = tl.where(c == 1, 1, tl.where(c == 2, -1, 0))
            elif W == 4:
                esc = c == 15; v = c - 7
            else:
                esc = c == 128; v = tl.where(c >= 128, c - 256, c)
            esc = esc & m
            rank = tl.cumsum(esc.to(tl.int32), axis=0) - 1
            base = tl.load(offs + pid)
            w = tl.load(nxt + base + rank, mask=esc, other=0).to(tl.int32)
            v = tl.where(esc, w, v)
            u = tl.load(basebits + i, mask=m, other=0).to(tl.int32) & 0xFFFF
            o = u ^ (((u >> 15) & 1) * 0x7FFF)
            o = (o + sign * v) & 0xFFFF
            u2 = o ^ (((o >> 15) & 1) * 0x7FFF)
            tl.store(basebits + i, u2.to(tl.int16), mask=m)
        @triton.jit
        def whole_kernel(d16, basebits, n, sign, BLOCK: tl.constexpr):
            # a version stored whole (its plain 16-bit difference): one pass instead of eight torch passes in int32,
            # which on a T4 made a 3 GB whole version switch in 1.03 s against 0.25 s for a full copy (2026-11-30)
            pid = tl.program_id(0).to(tl.int64); i = pid * BLOCK + tl.arange(0, BLOCK); m = i < n
            v = tl.load(d16 + i, mask=m, other=0).to(tl.int32)
            u = tl.load(basebits + i, mask=m, other=0).to(tl.int32) & 0xFFFF
            o = u ^ (((u >> 15) & 1) * 0x7FFF)
            o = (o + sign * v) & 0xFFFF
            u2 = o ^ (((o >> 15) & 1) * 0x7FFF)
            tl.store(basebits + i, u2.to(tl.int16), mask=m)
        _kern = (triton, level_kernel, apply_kernel, whole_kernel)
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
    if bool(esc.any()):
        idx = torch.cumsum(esc.to(torch.int64), 0) - 1 + carry_from
        v = torch.where(esc, nxt[idx.clamp(min=0, max=max(nxt.numel() - 1, 0))].to(torch.int32), v)
    return v, int(esc.sum())


def _apply_whole(flat, d16, sign):
    """a version that is NOT a fine-tune of the base, stored whole as its plain 16-bit difference: add it in chunks"""
    for i in range(0, flat.numel(), CH):
        j = min(flat.numel(), i + CH); v = d16[i:j].to(torch.int32)
        u = flat[i:j].to(torch.int32) & 0xFFFF
        o = u ^ (((u >> 15) & 1) * 0x7FFF)
        o = (o + sign * v) & 0xFFFF
        u2 = o ^ (((o >> 15) & 1) * 0x7FFF)
        flat[i:j] = torch.where(u2 >= 32768, u2 - 65536, u2).to(torch.int16)


def _switch(flat, rec, sign):
    levels, top = rec["dev"]
    if levels[0][0] == 16:
        k = _kernels() if flat.is_cuda else False
        if k: k[3][(k[0].cdiv(flat.numel(), BLK),)](levels[0][2].view(torch.int16), flat, flat.numel(), sign, BLOCK=BLK)
        else: _apply_whole(flat, levels[0][2].view(torch.int16), sign)
        return
    k = _kernels() if flat.is_cuda else False
    if k:
        triton, level_kernel, apply_kernel, _ = k
        nxt = top
        for w, n, codes, offs in reversed(levels[1:]):
            out = torch.empty(n, dtype=torch.int16, device=flat.device)
            level_kernel[(triton.cdiv(n, BLK),)](codes, offs, nxt, out, n, W=w, BLOCK=BLK); nxt = out
        w, n, codes, offs = levels[0]
        apply_kernel[(triton.cdiv(n, BLK),)](codes, offs, nxt, flat, n, sign, W=w, BLOCK=BLK)
        return
    nxt = top                                                     # torch fallback: whole streams, then the add in chunks
    for w, n, codes, offs in reversed(levels[1:]):
        nxt = _values_torch(codes, n, w, nxt)[0].to(torch.int16)
    w, n, codes, offs = levels[0]; per = 8 // w; carry = 0
    for i in range(0, n, CH):
        j = min(n, i + CH)
        v, ne = _values_torch(codes[i // per:(j + per - 1) // per], j - i, w, nxt, carry); carry += ne
        u = flat[i:j].to(torch.int32) & 0xFFFF
        o = u ^ (((u >> 15) & 1) * 0x7FFF)
        o = (o + sign * v) & 0xFFFF
        u2 = o ^ (((o >> 15) & 1) * 0x7FFF)
        flat[i:j] = torch.where(u2 >= 32768, u2 - 65536, u2).to(torch.int16)


# ---------------------------------------------------------------- the store
def _open_source(source):
    """name -> callable returning that tensor (CPU), from a state dict, a safetensors file, or a directory of shards"""
    if isinstance(source, dict):
        return {k: (lambda v=v: v) for k, v in source.items()}
    from safetensors import safe_open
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

    def __init__(self, model):
        self.model = model; self._layout = []; self._other = {}; off = 0; dev = None
        for name, p in model.named_parameters():
            if p.dtype in (torch.bfloat16, torch.float16):
                if dev is None: dev = p.device
                elif p.device != dev: raise VersionError("all 16-bit parameters must be on one device (%s, %s)" % (dev, p.device))
                self._layout.append((name, p, off, p.numel())); off += p.numel()
            else:
                self._other[name] = p
        if not self._layout: raise VersionError("the model has no bfloat16 / float16 parameters")
        self.device = dev; self.n = off
        flat = torch.empty(off, dtype=torch.int16, device=dev)
        for name, p, a, n in self._layout:                         # one flat buffer; each parameter becomes a view
            flat[a:a + n].copy_(p.detach().reshape(-1).view(torch.int16))
            p.data = flat[a:a + n].view(p.dtype).view(p.shape)
        self.flat = flat
        self._base_other = {k: p.detach().clone() for k, p in self._other.items()}
        self.base_check = _checksum_dev(flat)
        self.versions = {}; self.current = None

    # -- building
    def add(self, name, source, verify=True):
        """Pack a version (source: state dict, safetensors file, or directory of shards) and keep it on the device."""
        if name in self.versions: raise VersionError("version %r exists" % name)
        if self.current is not None: self.use(None)
        get = _open_source(source)
        d = np.empty(self.n, np.int16); counts = {1: 0, 2: 0, 4: 0, 8: 0}; s1 = s2 = 0; missing = []
        for pname, p, a, n in self._layout:
            base = _bits_np(self.flat[a:a + n])
            if pname in get:
                t = get[pname]()
                if t.numel() != n: raise VersionError("%s has %d values, the base %d" % (pname, t.numel(), n))
                ver = _bits_np(t.to(p.dtype))                     # cast to the base's type as a server holds it
            else:
                missing.append(pname); ver = base
            x = (_ordn(ver).astype(np.int32) - _ordn(base).astype(np.int32)).astype(np.int16)
            d[a:a + n] = x
            ax = np.abs(x.astype(np.int32))
            counts[1] += int((ax > 0).sum()); counts[2] += int((ax > 1).sum()); counts[4] += int((ax > 7).sum()); counts[8] += int((ax > 127).sum())
            c1, c2 = _checksum_np(ver, a); s1 += c1; s2 += c2
        other = {}
        for k, p in self._other.items():
            if k in get:
                t = get[k]().to(p.dtype)
                if not torch.equal(t.to(p.device), self._base_other[k]): other[k] = t.to(p.device)
        ws = min(LADDERS, key=lambda w: _cost(self.n, counts, w))
        if _cost(self.n, counts, ws) >= self.n * 2:
            # not a fine-tune of this base (e.g. independently trained weights): any ladder costs more than a copy, so the
            # version is kept whole - 100% of a copy, never more (Qwen2.5-Math vs Qwen2.5 came out at 106% before this)
            ws = (16,); levels = [(16, self.n, d.view(np.uint8).copy(), np.zeros(0, np.int32))]; cur = np.zeros(0, np.int16)
        else:
            levels, cur = [], d
            for w in ws:
                codes, offs, rest = _pack_level(cur, w); levels.append((w, cur.size, codes, offs)); cur = rest
        rec = {"ladder": list(ws), "levels": levels, "top": cur, "check": (s1, s2), "other": other, "missing": missing}
        self._to_device(rec)
        self.versions[name] = rec
        if verify:
            self.use(name, verify=True); self.use(None, verify=True)
        return self.info(name)

    def _to_device(self, rec):
        rec["dev"] = ([(w, n, torch.from_numpy(c).to(self.device), torch.from_numpy(o).to(self.device))
                       for w, n, c, o in rec["levels"]], torch.from_numpy(rec["top"]).to(self.device))

    # -- switching
    def use(self, name, verify=False):
        """Switch the model's weights to version `name` (None = the base), in place and bit for bit."""
        if name == self.current: return
        if name is not None and name not in self.versions: raise VersionError("no version %r" % (name,))
        if self.current is not None:
            _switch(self.flat, self.versions[self.current], -1)
            for k in self.versions[self.current]["other"]: self._other[k].data.copy_(self._base_other[k])
            self.current = None
            if verify and _checksum_dev(self.flat) != self.base_check: raise VersionError("base not restored bit for bit")
        if name is not None:
            rec = self.versions[name]; _switch(self.flat, rec, +1)
            for k, t in rec["other"].items(): self._other[k].data.copy_(t)
            self.current = name
            if verify and _checksum_dev(self.flat) != tuple(rec["check"]):
                _switch(self.flat, rec, -1); self.current = None
                raise VersionError("version %r did not rebuild bit for bit (checksum mismatch)" % (name,))

    # -- reporting
    def info(self, name):
        rec = self.versions[name]
        nb = sum(c.size + o.size * 4 for _, _, c, o in rec["levels"]) + rec["top"].size * 2
        lad = "whole" if list(rec["ladder"]) == [16] else "-".join(map(str, list(rec["ladder"]) + [16]))
        return {"name": name, "ladder": lad, "bytes": nb,
                "share_of_copy": nb / (self.n * 2), "other_tensors": len(rec["other"]), "missing": len(rec["missing"])}

    def memory_bytes(self):
        return sum(self.info(k)["bytes"] for k in self.versions)

    # -- files
    def save(self, path):
        if self.current is not None: raise VersionError("switch back to the base (use(None)) before saving")
        layout = [[nm, n, str(p.dtype).replace("torch.", "")] for nm, p, a, n in self._layout]
        head = {"format": FORMAT, "n": self.n, "layout": layout, "base_check": list(self.base_check), "versions": []}
        blobs = []
        for name, rec in self.versions.items():
            parts = []
            for w, n, c, o in rec["levels"]: parts += [c.tobytes(), o.tobytes()]
            parts.append(rec["top"].tobytes())
            ot = []
            for k, t in rec["other"].items():
                b = t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes(); parts.append(b)
                ot.append([k, str(t.dtype).replace("torch.", ""), list(t.shape), len(b)])
            payload = b"".join(parts)
            head["versions"].append({"name": name, "ladder": rec["ladder"], "check": list(rec["check"]),
                                     "levels": [[w, n, c.size, o.size] for w, n, c, o in rec["levels"]], "top": int(rec["top"].size),
                                     "other": ot, "bytes": len(payload), "digest": hashlib.blake2b(payload, digest_size=16).hexdigest()})
            blobs.append(payload)
        hb = json.dumps(head, separators=(",", ":")).encode()
        with open(path, "wb") as f:
            f.write(MAGIC + struct.pack("<I", len(hb)) + hb + hashlib.blake2b(hb, digest_size=8).digest())
            for b in blobs: f.write(b)

    @classmethod
    def load(cls, model, path, verify=True):
        """Attach the versions in `path` to `model`, which must hold the SAME base (checked) as when they were saved."""
        with open(path, "rb") as f: buf = f.read()
        if len(buf) < 20 or buf[:8] != MAGIC: raise VersionError("not an mlcodec versions file")
        hl = struct.unpack("<I", buf[8:12])[0]
        if 12 + hl + 8 > len(buf): raise VersionError("header length out of range")
        hb = buf[12:12 + hl]
        if hashlib.blake2b(hb, digest_size=8).digest() != buf[12 + hl:20 + hl]: raise VersionError("header checksum mismatch")
        try: head = json.loads(hb)
        except ValueError as e: raise VersionError("header is not valid JSON") from e
        if not isinstance(head, dict) or head.get("format") != FORMAT: raise VersionError("unsupported versions format")
        store = cls(model)
        lay = [[nm, n, str(p.dtype).replace("torch.", "")] for nm, p, a, n in store._layout]
        if head.get("layout") != lay or head.get("n") != store.n: raise VersionError("the model's parameters differ from the saved base (names, sizes or types)")
        if tuple(head.get("base_check", ())) != store.base_check: raise VersionError("the model holds a DIFFERENT base than the one these versions were made against")
        pos = 20 + hl
        for v in head["versions"]:
            nb = v["bytes"]
            if not isinstance(nb, int) or nb < 0 or pos + nb > len(buf): raise VersionError("version %r runs past the end of the file" % v.get("name"))
            payload = buf[pos:pos + nb]; pos += nb
            if hashlib.blake2b(payload, digest_size=16).hexdigest() != v["digest"]: raise VersionError("version %r: data checksum mismatch" % v["name"])
            store.versions[v["name"]] = store._parse(v, payload)
        if pos != len(buf): raise VersionError("trailing bytes after the last version")
        if verify:
            for name in store.versions: store.use(name, verify=True); store.use(None, verify=True)
        return store

    def _parse(self, v, payload):
        """rebuild one version from its bytes and VALIDATE its structure, so the kernel can never read out of range"""
        levels, p, expect_n = [], 0, self.n
        ladder = v.get("ladder")
        if ladder == [16]:                                               # a version kept whole (not a fine-tune of the base)
            if len(v["levels"]) != 1 or v["levels"][0] != [16, self.n, 2 * self.n, 0] or v["top"] != 0:
                raise VersionError("whole-version sizes inconsistent")
            c = np.frombuffer(payload, np.uint8, 2 * self.n, p).copy(); p += 2 * self.n
            levels.append((16, self.n, c, np.zeros(0, np.int32))); expect_n = 0
        elif not (isinstance(ladder, list) and ladder and all(w in (1, 2, 4, 8) for w in ladder) and ladder == sorted(set(ladder))):
            raise VersionError("bad ladder %r" % (ladder,))
        if len(v["levels"]) != len(ladder): raise VersionError("ladder and levels disagree")
        for (w, n, nc, no), lw in ([] if ladder == [16] else zip(v["levels"], ladder)):
            if w != lw or n != expect_n: raise VersionError("level sizes inconsistent")
            if nc != (n + 8 // w - 1) // (8 // w) or no != (n + BLK - 1) // BLK: raise VersionError("level byte counts inconsistent")
            c = np.frombuffer(payload, np.uint8, nc, p); p += nc
            o = np.frombuffer(payload, np.int32, no, p).copy(); p += no * 4
            per = 8 // w; cnts = []                                   # the true escape counts, block by block, in chunks
            for i in range(0, n, CH):
                j = min(n, i + CH)
                e = _unpack_codes(c[i // per:(j + per - 1) // per], j - i, w) == _ESC[w]
                cnts.append(np.add.reduceat(e.astype(np.int64), np.arange(0, j - i, BLK)))
            cnt = np.concatenate(cnts) if cnts else np.zeros(0, np.int64)
            want = np.concatenate(([0], np.cumsum(cnt)[:-1])) if n else np.zeros(0, np.int64)
            if not np.array_equal(o.astype(np.int64), want): raise VersionError("block offsets do not match the codes")
            levels.append((w, n, c.copy(), o)); expect_n = int(cnt.sum())
        if v["top"] != expect_n: raise VersionError("top stream size does not match the escapes")
        top = np.frombuffer(payload, np.int16, v["top"], p).copy(); p += v["top"] * 2
        other = {}
        for k, dt, shape, nb in v["other"]:
            if k not in self._other or dt not in ("float32", "float64", "bfloat16", "float16"): raise VersionError("unknown extra tensor %r" % k)
            t = torch.frombuffer(bytearray(payload[p:p + nb]), dtype=torch.uint8).view(getattr(torch, dt)).reshape(shape); p += nb
            if t.shape != self._other[k].shape: raise VersionError("extra tensor %r has the wrong shape" % k)
            other[k] = t.to(self._other[k].device)
        if p != len(payload): raise VersionError("version %r: payload size mismatch" % v["name"])
        rec = {"ladder": ladder, "levels": levels, "top": top, "check": tuple(v["check"]), "other": other, "missing": []}
        self._to_device(rec); return rec
