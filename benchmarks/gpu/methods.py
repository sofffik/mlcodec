"""Ways to keep several fine-tunes of one model behind a single set of live weights.

Every method works on the same VersionStore buffer (int16 view of all 16-bit parameters) and the
same pinned host copies. A method has setup(), hint(next) and switch(name). hint() may start work
for the following request; only the prefetching methods use it.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0."""
import random

import numpy as np
import torch

import kernels as K
import mlcodec_versions as mv

BLK = mv.BLK


class Method:
    name, uses_hint = "", False

    def __init__(self, ctx):
        self.c = ctx                       # store, refs (name -> pinned int16), names

    def setup(self): pass
    def hint(self, name): pass
    def switch(self, name): raise NotImplementedError
    def close(self): pass
    def live(self): return self.c.store.flat
    credit = 0                             # bytes this method would not need next to the live buffer

    def exact(self, name):
        live, ref = self.live(), self.c.refs[name]
        return all(torch.equal(live[i:i + (1 << 27)], ref[i:i + (1 << 27)].cuda())
                   for i in range(0, live.numel(), 1 << 27))


class Upload(Method):
    """One set of weights on the card. The whole next version is copied from pinned RAM."""
    name = "upload_pinned"

    def switch(self, name):
        self.c.store.flat.copy_(self.c.refs[name], non_blocking=True)


class _Views(Method):
    """Several full buffers. A switch only rebinds the parameters."""

    def bind(self, flat):
        views = self.views.get(flat.data_ptr())
        if views is None:
            views = self.views[flat.data_ptr()] = [
                (p, flat[a:a + n].view(p.dtype).view(p.shape)) for _, p, a, n in self.c.store._layout]
        for p, v in views:
            p.data = v
        self._live = flat

    def live(self): return self._live

    def close(self):
        self.bind(self.c.store.flat)
        self.views = {}


class Resident(_Views):
    """Every version is a full copy on the card (the live buffer is reused for the first one)."""
    name = "resident_copies"

    def setup(self):
        self.views, self.buf = {}, {}
        for i, n in enumerate(self.c.names):
            self.buf[n] = self.c.store.flat if i == 0 else torch.empty_like(self.c.store.flat)
            self.buf[n].copy_(self.c.refs[n])
        self.bind(self.buf[self.c.names[0]])

    def switch(self, name): self.bind(self.buf[name])


class ResidentLRU(_Views):
    """As many full copies as fit in the VRAM that Versions uses; a miss is a pinned upload."""
    name = "resident_lru"

    def setup(self):
        self.views, self.misses, self.slots = {}, 0, [[None, self.c.store.flat]]
        self.slots += [[None, torch.empty_like(self.c.store.flat)] for _ in range(self.c.lru_slots - 1)]

    def switch(self, name):
        hit = next((s for s in self.slots if s[0] == name), None)
        if hit is None:
            self.misses += 1
            hit = self.slots[0]
            hit[1].copy_(self.c.refs[name], non_blocking=True)
            hit[0] = name
        self.slots.remove(hit)
        self.slots.append(hit)
        self.bind(hit[1])


class Prefetch(_Views):
    """Two buffers. The next version is uploaded on its own stream while the current one computes."""
    name, uses_hint = "prefetch_2_buffers", True

    def setup(self):
        self.views, self.i, self.ready = {}, 0, None
        self.buf = [self.c.store.flat, torch.empty_like(self.c.store.flat)]
        self.side = torch.cuda.Stream()
        self.bind(self.buf[0])

    def hint(self, name):
        if self.ready == name: return
        # The other buffer may still be read by work queued before the last switch.
        self.side.wait_event(torch.cuda.current_stream().record_event())
        with torch.cuda.stream(self.side):
            self.buf[1 - self.i].copy_(self.c.refs[name], non_blocking=True)
        self.event, self.ready = self.side.record_event(), name

    def switch(self, name):
        if self.ready != name: self.hint(name)
        torch.cuda.current_stream().wait_event(self.event)
        self.i, self.ready = 1 - self.i, None
        self.bind(self.buf[self.i])


class XorFull(Method):
    """Uncompressed XOR difference of every version on the card, one pass."""
    name = "xor_delta_raw"

    def setup(self):
        s = self.c.store
        s.use(None)
        self.d = {n: s.flat ^ self.c.refs[n].to(s.flat.device) for n in self.c.names}
        self.cur = None

    def switch(self, name):
        f = self.c.store.flat
        if self.cur is None: f.bitwise_xor_(self.d[name])
        else: K.xor3(f, self.d[self.cur], self.d[name])
        self.cur = name


class XorSparse(Method):
    """Positions (int32) and XOR values (int16) of the changed weights only."""
    name = "xor_delta_sparse"

    def setup(self):
        s = self.c.store
        s.use(None)
        self.d, self.cur = {}, None
        for n in self.c.names:
            idx, val = [], []
            ref = self.c.refs[n]
            for i in range(0, s.n, 1 << 26):
                x = s.flat[i:i + (1 << 26)] ^ ref[i:i + (1 << 26)].to(s.flat.device)
                at = x.nonzero().squeeze(1)
                val.append(x[at]); idx.append((at + i).to(torch.int32))
            self.d[n] = (torch.cat(idx), torch.cat(val))

    def switch(self, name):
        f = self.c.store.flat
        if self.cur is not None: K.xor_at(f, *self.d[self.cur])
        K.xor_at(f, *self.d[name])
        self.cur = name


class Versions(Method):
    """The library as shipped: all packed deltas on the card."""
    name = "versions_on_card"

    def setup(self):
        s = self.c.store
        for n in self.c.names: mv._stage(s.versions[n], s.device)

    def switch(self, name): self.c.store.use(name)

    def close(self):
        s = self.c.store
        s.use(None)
        for r in s.versions.values(): r.pop("dev", None)


class Bitmap(Versions):
    """Same kernel, but a one-level ladder: a bit per weight plus the changed values."""
    name = "bitmap_delta"

    def setup(self):
        s = self.c.store
        self.saved = dict(s.versions)
        for n in self.c.names:
            old = s.versions[n]
            d = np.concatenate(list(mv._host_chunks(old, s.n)))
            codes, offs, rest = mv._pack_level(d, 1, int(np.count_nonzero(d)))
            rec = dict(old, ladder=[1], levels=[(1, s.n, codes, offs)], top=rest)
            rec["size"] = codes.nbytes + offs.nbytes + rest.nbytes
            s.versions[n] = rec
        super().setup()

    def close(self):
        super().close()
        self.c.store.versions = self.saved


class VersionsCache(Versions):
    """The library's own cache_bytes mode. The budget holds the two largest deltas."""
    name = "versions_cache_bytes"

    def setup(self):
        s = self.c.store
        s.cache_bytes = 2 * max(s.versions[n]["size"] for n in self.c.names)

    def close(self):
        s = self.c.store
        s.use(None)
        for r in s.versions.values(): s._release(r)
        s.cache_bytes = None


class VersionsHost(Method):
    """Packed deltas wait in pinned RAM. Only the live one stays on the card."""
    name = "versions_pinned_host"

    def setup(self):
        s = self.c.store
        s.use(None)
        pin = lambda x: torch.from_numpy(x).pin_memory() if x.size else torch.from_numpy(x)
        self.h = {}
        for n in self.c.names:
            r = s.versions[n]
            self.h[n] = ([(w, k, pin(c), pin(o)) for w, k, c, o in r["levels"]], pin(r["top"]))
        self.cur, self.next = None, {}

    def stage(self, name):
        dev = self.c.store.device
        up = lambda t: t.to(dev, non_blocking=True)
        levels, top = self.h[name]
        return {"dev": ([(w, k, up(c), up(o)) for w, k, c, o in levels], up(top))}

    def switch(self, name):
        rec = self.next.pop(name, None) or self.stage(name)
        self.next = {}
        mv._kernels().switch(self.c.store.flat, self.cur, rec, BLK)
        self.cur = rec


class VersionsHostPrefetch(VersionsHost):
    """The packed delta of the next version is uploaded while the current one computes."""
    name, uses_hint = "versions_pinned_prefetch", True

    def setup(self):
        super().setup()
        self.side = torch.cuda.Stream()

    def hint(self, name):
        if name in self.next: return
        with torch.cuda.stream(self.side): rec = self.stage(name)
        for t in [rec["dev"][1]] + [x for l in rec["dev"][0] for x in l[2:]]:
            t.record_stream(torch.cuda.current_stream())
        self.event, self.next = self.side.record_event(), {name: rec}

    def switch(self, name):
        if name in self.next: torch.cuda.current_stream().wait_event(self.event)
        super().switch(name)


class Cmx(Method):
    """cmx (github.com/scaleapi/cmx, MIT): rANS archives given the base, decoded by its own CUDA kernels.

    The base must stay on the card untouched, so the running version needs a second buffer."""
    name, on_card = "cmx_on_card", True

    def setup(self):
        import os, subprocess, sys, time
        from safetensors.torch import save_file
        root = os.environ["CMX_DIR"]
        sys.path.insert(0, os.path.join(root, "python"))
        import cmx_torch
        s, work = self.c.store, os.path.join(self.c.work, "cmx")
        os.makedirs(work, exist_ok=True)

        def write(name, flat):
            path = os.path.join(work, name + ".safetensors")
            if not os.path.exists(path):
                save_file({k: flat[a:a + n].view(p.dtype).view(p.shape).contiguous() for k, p, a, n in s._layout}, path)
            return path

        base = write("base", self.c.base.clone())
        self.ref = cmx_torch.upload_file(base)
        self.groups, self.sizes, self.pack_s = {}, {}, {}
        for n in self.c.names:
            arc = os.path.join(work, n + ".cmx")
            if not os.path.exists(arc):
                src = write(n, self.c.refs[n].clone())
                t = time.perf_counter()
                subprocess.run([os.path.join(root, "cmx"), "c", src, arc, "--ref", base, "-t", str(os.cpu_count())],
                               check=True, stdout=subprocess.DEVNULL)
                self.pack_s[n] = time.perf_counter() - t
                os.remove(src)
            self.sizes[n] = os.path.getsize(arc)
            a = cmx_torch.Archive(arc, ref=self.ref)
            g = self.groups[n] = cmx_torch.Group([(a, k) for k, _, _, _ in s._layout], device="cuda")
            if not self.on_card: g.offload()
        size = max(g.size for g in self.groups.values())
        self.buf = torch.empty(size, dtype=torch.uint8, device="cuda")
        self.credit = 2 * s.n                   # the store's own live buffer is idle here
        views = g.views(self.buf)
        self.own = [(p, p.data) for _, p, _, _ in s._layout]
        for k, p, _, _ in s._layout: p.data = views[k]

    def switch(self, name):
        g = self.groups[name]
        if not self.on_card: g.activate()
        g.decode(self.buf)
        if not self.on_card: g.packed = None    # torch keeps the block until queued work on this stream is done

    def exact(self, name):
        if self.groups[name].errors(): return False
        views = self.groups[name].views(self.buf)
        return all(torch.equal(views[k].reshape(-1).view(torch.int16), self.c.refs[name][a:a + n].cuda())
                   for k, _, a, n in self.c.store._layout)

    def close(self):
        for p, d in self.own: p.data = d
        for g in self.groups.values(): g.release()


class CmxHost(Cmx):
    name, on_card = "cmx_pinned_host", False


class _Cai:
    """Give nvCOMP a torch tensor through the CUDA array interface."""

    def __init__(self, t):
        self.t = t
        self.__cuda_array_interface__ = dict(shape=(t.numel(),), typestr="|u1", data=(t.data_ptr(), False),
                                             version=3, strides=None, stream=1)


class NvComp(Method):
    """nvCOMP on the low and high bytes of the zigzag difference, decoded in 64 M value pieces."""
    algo, PIECE = "ANS", 1 << 26

    def setup(self):
        from nvidia import nvcomp
        s = self.c.store
        s.use(None)
        self.nv, self.codec = nvcomp, nvcomp.Codec(algorithm=self.algo)
        self.d, self.sizes, self.cur = {}, {}, None
        order = lambda x: (lambda u: u ^ ((u >> 15) * 0x7FFF))(x.to(torch.int32) & 0xFFFF)
        for n in self.c.names:
            pieces, size = [], 0
            for i in range(0, s.n, self.PIECE):
                a, b = s.flat[i:i + self.PIECE], self.c.refs[n][i:i + self.PIECE].to(s.device)
                d = (order(b) - order(a)).to(torch.int16).to(torch.int32)       # wraps like the store
                z = (d << 1) ^ (d >> 31)
                del a, b, d
                planes = []
                for t in ((z & 255).to(torch.uint8), ((z >> 8) & 255).to(torch.uint8)):
                    torch.cuda.synchronize()
                    e = self.codec.encode(nvcomp.as_array(_Cai(t)))
                    torch.cuda.synchronize()
                    size += int(e.buffer_size)
                    planes.append(e)
                pieces.append(planes)
            self.d[n], self.sizes[n] = pieces, size
        self.zero = torch.zeros(min(s.n, self.PIECE), dtype=torch.uint8, device=s.device)

    def _get(self, name, k):
        if name is None: return self.zero, self.zero
        return tuple(torch.as_tensor(self.codec.decode(e, "|u1"), device="cuda").view(torch.uint8)
                     for e in self.d[name][k])

    def switch(self, name):
        f = self.c.store.flat
        for k, i in enumerate(range(0, f.numel(), self.PIECE)):
            old, new = self._get(self.cur, k), self._get(name, k)
            K.planes(f[i:i + self.PIECE], *old, *new)
            torch.cuda.synchronize()               # decoded arrays are freed outside torch's allocator
        self.cur = name


def nvcomp_method(algo):
    return type("NvComp" + algo, (NvComp,), {"algo": algo, "name": "nvcomp_" + algo.lower()})


MEMORY = [Resident, Upload, Prefetch, ResidentLRU, Versions, VersionsHost, VersionsHostPrefetch, VersionsCache,
          Bitmap, XorFull, XorSparse] + [nvcomp_method(a) for a in ("ANS", "Bitcomp", "Cascaded", "LZ4", "GDeflate")] + [Cmx, CmxHost]
SERVING = [Resident, Upload, Prefetch, ResidentLRU, Versions, VersionsHost, VersionsHostPrefetch, Cmx, CmxHost]


def walk(names, n, seed, last=None):
    """A random order in which a version never follows itself (nor "last" at the start)."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        x = rng.choice(names)
        if x != (out[-1] if out else last): out.append(x)
    return out
