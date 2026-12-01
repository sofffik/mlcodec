"""Profile 'auto': for every block both profiles are coded and the one with the smaller estimated load time is kept,
load time = stored bytes / storage speed + decode work / decode threads. Decoder and format unchanged."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)

rep("    const uint8_t *in; size_t inlen; volatile long next; long commit; int idx, solo;                /* solo: one thread codes this tensor */",
    "    const uint8_t *in; size_t inlen; volatile long next; long commit; int idx, solo;                /* solo: one thread codes this tensor */\n"
    "    double kb;                                                                                      /* profile 'auto': decode-thread nanoseconds that cost as much as storing one byte; 0 = off */")
rep("typedef struct Res { struct Res *next; Scratch *S; uint8_t *buf, *pad; size_t B; int enc; } Res;",
    "typedef struct Res { struct Res *next; Scratch *S; uint8_t *buf, *pad, *alt; size_t B; int enc; } Res;")
rep("    free(r->buf); free(r->pad); free(r);", "    free(r->buf); free(r->pad); free(r->alt); free(r);")

rep('''/* a block never takes more than its raw size plus one byte: if coding does not pay, the values are stored as they are (first byte 6) */
static size_t enc_job(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    size_t wb = (size_t)C->W / 8, raw = n * wb, len = enc_coded(C, S, off, n, out);
    if (len > raw) { out[0] = 6; memcpy(out + 1, C->tg + off * wb, raw); memset(out + 1 + raw, 0, 8); return raw + 1; }
    return len;
}''', '''/* a block never takes more than its raw size plus one byte: if coding does not pay, the values are stored as they are (first byte 6) */
static size_t enc_one(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    size_t wb = (size_t)C->W / 8, raw = n * wb, len = enc_coded(C, S, off, n, out);
    if (len > raw) { out[0] = 6; memcpy(out + 1, C->tg + off * wb, raw); memset(out + 1 + raw, 0, 8); return raw + 1; }
    return len;
}
/* Estimated decode work of a coded block, in nanoseconds of one decoding thread: a fixed cost per value for each block form.
   The constants are rounded single-thread figures of the Linux x86-64 runners (rounds 43-46); they only rank the two profiles
   against each other, and they are fixed numbers, so the bytes written do not depend on the machine that writes them. */
static double dec_ns(const uint8_t *b, size_t len, size_t n, int W)
{
    unsigned m = len ? b[0] : 6u;
    if (m & 0x80u) m = len > 1 ? b[1] : 6u;                     /* narrowed to 16 bits: the inner block's form */
    switch (m) {
    case 6: return 0.15 * (double)n;                             /* stored */
    case 7: case 8: return 0.8 * (double)n;                      /* 16-bit planes */
    case 2: case 3: return (W == 32 ? 2.0 : 1.2) * (double)n;    /* prefix codes */
    case 12: return 1.4 * (double)n;                             /* small steps as bytes */
    case 13: return 5.0 * (double)n;                             /* compact delta, wide symbol */
    case 0: case 1: return 6.0 * (double)n;                      /* rANS */
    case 11: { uint32_t n1 = 0; if (len >= 5) memcpy(&n1, b + 1, 4); return 0.3 * (double)n + 4.0 * (double)n1; }   /* unchanged values marked */
    default: return 3.0 * (double)n;                             /* zero and mixed-width wrappers: depends on the inner block */
    }
}
static size_t enc_job(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out, uint8_t *alt)
{
    size_t lf, lc; double tf, tc;
    if (!(C->kb > 0) || !alt) return enc_one(C, S, off, n, out);
    S->level = 0; lf = enc_one(C, S, off, n, out);
    S->level = 1; lc = enc_one(C, S, off, n, alt);
    S->level = C->level;
    tf = (double)lf * C->kb + dec_ns(out, lf, n, C->W); tc = (double)lc * C->kb + dec_ns(alt, lc, n, C->W);
    if (tc < tf) { memcpy(out, alt, lc + 8); return lc; }
    return lf;
}''')
rep('''    S = r->S; buf = r->buf; S->level = C->level;''',
    '''    S = r->S; buf = r->buf; S->level = C->level;
    if (C->kb > 0 && !C->decoding && !r->alt) r->alt = (uint8_t *)malloc(blk_bound(32, r->B) + 16);
    if (C->kb > 0 && !C->decoding && !r->alt) { res_give(r); ERR_SET(C, 1); return NULL; }''')
rep("at = C->pos; len = enc_job(C, S, off, n, C->out + at);", "at = C->pos; len = enc_job(C, S, off, n, C->out + at, r->alt);")
rep("            len = enc_job(C, S, off, n, buf); l32 = (uint32_t)len;", "            len = enc_job(C, S, off, n, buf, r->alt); l32 = (uint32_t)len;")
rep('''/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere), 2 = same as 0 (kept for callers) */
FDL4_API size_t fdl4_encode2(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads, int level)
{
    Ctx C; uint8_t *o = (uint8_t *)out; uint64_t n64 = n; size_t B = n < BLK ? (n ? n : 1) : BLK;
    if ((W != 16 && W != 32) || !o) return 0;
    memset(&C, 0, sizeof(C)); C.W = W; C.N = n; C.B = B; C.nblocks = (n + B - 1) / B; C.tg = (const uint8_t *)target; C.rf = (const uint8_t *)ref; C.level = level;''',
'''/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere), 2 = same as 0 (kept for callers).
   fdl4_encode3 adds the profile 'auto': with kb > 0 every block is coded by both profiles and the one with the smaller estimated
   load time is kept; kb = decode-thread nanoseconds that cost as much as reading one stored byte
   (= decode threads x 1e9 / storage bytes per second). Any reader decodes the result; the bytes depend only on the input and kb. */
FDL4_API size_t fdl4_encode3(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads, int level, double kb)
{
    Ctx C; uint8_t *o = (uint8_t *)out; uint64_t n64 = n; size_t B = n < BLK ? (n ? n : 1) : BLK;
    if ((W != 16 && W != 32) || !o || kb != kb || kb < 0) return 0;
    memset(&C, 0, sizeof(C)); C.W = W; C.N = n; C.B = B; C.nblocks = (n + B - 1) / B; C.tg = (const uint8_t *)target; C.rf = (const uint8_t *)ref; C.level = level; C.kb = kb;''')
rep('''FDL4_API size_t fdl4_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads) { return fdl4_encode2(W, target, ref, n, out, cap, threads, 0); }''',
'''FDL4_API size_t fdl4_encode2(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads, int level) { return fdl4_encode3(W, target, ref, n, out, cap, threads, level, 0.0); }
FDL4_API size_t fdl4_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads) { return fdl4_encode3(W, target, ref, n, out, cap, threads, 0, 0.0); }''')
open(p, "w", encoding="utf-8", newline="\n").write(s)

h = "C:/tmp/mlcodec-pkg/src_c/fdl4.h"
import os
if os.path.exists(h):
    t = open(h, encoding="utf-8").read()
    if "fdl4_encode3" not in t and "fdl4_encode2" in t:
        i = t.index("fdl4_encode2"); j = t.index(";", i) + 1; line_start = t.rfind("\n", 0, i) + 1
        decl = t[line_start:j]
        t = t[:j] + "\n" + decl.replace("fdl4_encode2", "fdl4_encode3").replace("int level)", "int level, double kb)") + t[j:]
        open(h, "w", encoding="utf-8", newline="\n").write(t)

p = "C:/tmp/mlcodec-pkg/mlcodec/__init__.py"; s = open(p, encoding="utf-8").read()
rep("_lib.fdl4_trim.restype = None; _lib.fdl4_trim.argtypes = []",
    "_lib.fdl4_trim.restype = None; _lib.fdl4_trim.argtypes = []\n"
    "_lib.fdl4_encode3.restype = ctypes.c_size_t; _lib.fdl4_encode3.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_double]")
rep('''def _encode_into(a, w, ref, threads, level):
    n = a.size; cap = _lib.fdl4_bound(w, n); out = _scratch(cap)
    ln = _lib.fdl4_encode2(w, a.ctypes.data, ref.ctypes.data if ref is not None else None, n, out.ctypes.data, cap, threads, level)''',
'''def _auto_kb(level):
    """level -> (C level, kb). 0 fast, 1 compact; "auto" or "auto:<storage MB/s>" or "auto:<storage MB/s>:<decode threads>":
    every block takes the profile with the smaller estimated load time (stored bytes / storage speed + decode work / threads).
    Defaults: 200 MB/s and this machine's thread count."""
    if isinstance(level, str):
        parts = level.split(":")
        if parts[0] != "auto" or len(parts) > 3: raise ValueError("level must be 0, 1, 'auto', 'auto:<MB/s>' or 'auto:<MB/s>:<threads>'")
        mbps = float(parts[1]) if len(parts) > 1 and parts[1] else 200.0; th = float(parts[2]) if len(parts) > 2 else float(THREADS)
        if not (mbps > 0) or not (th >= 1): raise ValueError("auto: storage speed and threads must be positive")
        return 0, th * 1e9 / (mbps * 1e6)
    if level not in (0, 1, 2): raise ValueError("level must be 0, 1, 'auto', 'auto:<MB/s>' or 'auto:<MB/s>:<threads>'")
    return level, 0.0
def _encode_into(a, w, ref, threads, level):
    n = a.size; cap = _lib.fdl4_bound(w, n); out = _scratch(cap); lv, kb = _auto_kb(level)
    ln = _lib.fdl4_encode3(w, a.ctypes.data, ref.ctypes.data if ref is not None else None, n, out.ctypes.data, cap, threads, lv, kb)''')
rep('''level=0 (default) is the fast profile, level=1 the compact profile (about 0.3-0.9% smaller, slower to decode).''',
    '''level=0 (default) is the fast profile, level=1 the compact profile (smaller, slower to decode), level="auto:<MB/s>" picks per
block of 2^20 values whichever loads faster from storage of that speed (default 200 MB/s, this machine's thread count).''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
