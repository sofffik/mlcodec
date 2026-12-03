"""Print an OpenZL trace (CBOR, written by `zli compress --trace`) as readable lines, with no package needed: every map with its scalar
fields on one line, nested lists and maps indented; stream preview bytes are shortened. usage: trace_dump.py <file>"""
import struct, sys


class _R:
    """a minimal CBOR reader (RFC 8949): integers, byte and text strings, arrays, maps, tags, simple values, floats"""
    def __init__(self, b): self.b = b; self.p = 0

    def arg(self, ai):
        if ai < 24: return ai
        if ai == 31: return None
        n = {24: 1, 25: 2, 26: 4, 27: 8}[ai]; v = int.from_bytes(self.b[self.p:self.p + n], "big"); self.p += n; return v

    def item(self):
        ib = self.b[self.p]; self.p += 1; mt, ai = ib >> 5, ib & 31
        if mt == 7:
            if ai in (25, 26, 27):
                n = {25: 2, 26: 4, 27: 8}[ai]; v = struct.unpack(">" + {2: "e", 4: "f", 8: "d"}[n], self.b[self.p:self.p + n])[0]; self.p += n; return v
            if ai == 31: return StopIteration
            return {20: False, 21: True, 22: None, 23: None}.get(ai, "simple(%d)" % ai)
        n = self.arg(ai)
        if mt == 0: return n
        if mt == 1: return -1 - n
        if mt == 6: return self.item()
        if mt in (2, 3):
            if n is None:
                parts = []
                while self.b[self.p] != 0xFF: parts.append(self.item())
                self.p += 1; return (b"" if mt == 2 else "").join(parts)
            v = self.b[self.p:self.p + n]; self.p += n; return bytes(v) if mt == 2 else v.decode("utf-8", "replace")
        if mt == 4:
            out = []
            while (n is None and self.b[self.p] != 0xFF) or (n is not None and len(out) < n): out.append(self.item())
            if n is None: self.p += 1
            return out
        out = {}
        while (n is None and self.b[self.p] != 0xFF) or (n is not None and len(out) < n):
            k = self.item(); out[k if not isinstance(k, (list, dict)) else str(k)] = self.item()
        if n is None: self.p += 1
        return out


def show(x, ind=0, key="", out=None):
    pad = "  " * ind
    if isinstance(x, dict):
        sc = {k: v for k, v in x.items() if not isinstance(v, (dict, list))}
        line = ", ".join("%s=%s" % (k, (v[:12].hex() + "..(%d bytes)" % len(v)) if isinstance(v, (bytes, bytearray)) else v) for k, v in sc.items())
        print("%s%s{%s}" % (pad, key + ": " if key else "", line))
        for k, v in x.items():
            if isinstance(v, (dict, list)):
                show(v, ind + 1, str(k))
    elif isinstance(x, list):
        print("%s%s[%d items]" % (pad, key + ": " if key else "", len(x)))
        for i, v in enumerate(x):
            show(v, ind + 1, "%s[%d]" % (key, i))
    else:
        print("%s%s%s" % (pad, key + ": " if key else "", x))


show(_R(open(sys.argv[1], "rb").read()).item())
