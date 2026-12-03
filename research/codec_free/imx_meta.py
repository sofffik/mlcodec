"""Header keys of quant files and of the matrix file of one repository: did the quantiser use the matrix that is shipped?
usage: imx_meta.py <repo> <matrix file> <quant file> [quant file ...]   (headers only, by range requests)"""
import mmap, os, struct, sys
import census_job as J, xscore_job as X
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def keys(path, limit):
    out = {}
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        nkv = struct.unpack_from("<Q", mm, 16)[0]; o = 24
        def s(o):
            n = struct.unpack_from("<Q", mm, o)[0]; return o + 8 + n, bytes(mm[o + 8:o + 8 + n]).decode("utf-8", "replace")
        for _ in range(nkv):
            o, k = s(o); vt = struct.unpack_from("<I", mm, o)[0]; o += 4
            if vt == 8: o, v = s(o)
            elif vt == 9:
                et, cnt = struct.unpack_from("<IQ", mm, o); o += 12
                if et == 8:
                    v = []
                    for _i in range(cnt):
                        o, x = s(o); v.append(x) if len(v) < 4 else None
                    v = "[%d strings: %s ...]" % (cnt, v)
                else: v = "[%d of type %d]" % (cnt, et); o += SZ[et] * cnt
            else: v = struct.unpack_from("<" + FMT[vt], mm, o)[0]; o += SZ[vt]
            out[k] = v
            if o > limit: break
        mm.close()
    return out


repo = sys.argv[1]; info = X.api.model_info(repo, files_metadata=True); size = {s.rfilename: s.size for s in info.siblings}
for fn in sys.argv[2:]:
    F = X.Remote(repo, fn, size[fn])
    try:
        k = keys(F.path, F.got)
        print("IM %s: %s" % (fn, {a: (b if not isinstance(b, str) or len(b) < 120 else b[:120] + "...") for a, b in k.items() if "imatrix" in a or "quantiz" in a or a.startswith("general.") and a in ("general.quantized_by", "general.file_type", "general.name")}))
    finally: F.close()
