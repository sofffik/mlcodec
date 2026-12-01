"""Coders on one (reference, target) pair. Every method is decoded and compared (bit-exact) before its size is reported."""
import sys, os, time, subprocess as sp, lzma, json, numpy as np, zstandard as zstd
sys.path.insert(0, r'C:\tmp\industry\checkpoints\src'); sys.path.insert(0, r'C:\tmp\industry\checkpoints\out\zipnn_pkg')
from ckio import *
from zipnn import ZipNN
TMP = r'C:\tmp\industry\checkpoints\out\tmp'; os.makedirs(TMP, exist_ok=True)
CKC = r'C:\tmp\industry\checkpoints\src\ckc.exe'
def _t(f, *a):
    t = time.perf_counter(); r = f(*a); return r, time.perf_counter() - t
def zstd19(b):
    c, te = _t(zstd.ZstdCompressor(level=19, threads=0).compress, b); d, td = _t(zstd.ZstdDecompressor().decompress, c)
    assert d == b; return len(c), len(b) / 1e6 / te, len(b) / 1e6 / td
def xz6(b):
    c, te = _t(lzma.compress, b, lzma.FORMAT_XZ, -1, 6); d, td = _t(lzma.decompress, c)
    assert d == b; return len(c), len(b) / 1e6 / te, len(b) / 1e6 / td
def shuffle(b, w):
    a = np.frombuffer(b, np.uint8).reshape(-1, w); return np.ascontiguousarray(a.T).tobytes()
def unshuffle(b, w):
    a = np.frombuffer(b, np.uint8).reshape(w, -1); return np.ascontiguousarray(a.T).tobytes()
def shuf_zstd(b, w, level=19):
    def enc(b): return zstd.ZstdCompressor(level=level, threads=0).compress(shuffle(b, w))
    def dec(c): return unshuffle(zstd.ZstdDecompressor().decompress(c), w)
    c, te = _t(enc, b); d, td = _t(dec, c); assert d == b; return len(c), len(b) / 1e6 / te, len(b) / 1e6 / td
def zipnn_single(b, dt):
    z = ZipNN(bytearray_dtype=dt, threads=1); b2 = bytearray(b)        # ZipNN rewrites its input buffer in place: give it a copy
    c, te = _t(z.compress, b2); d, td = _t(z.decompress, c); assert bytes(d) == b; return len(c), len(b) / 1e6 / te, len(b) / 1e6 / td
def zipnn_xor(b, r, dt):
    """ZipNN's own delta mode (XOR with the other file, then ZipNN)"""
    z = ZipNN(bytearray_dtype=dt, threads=1, delta_compressed_type='byte')
    b2 = bytearray(b); r2 = bytearray(r); r3 = bytearray(r)
    c, te = _t(lambda: z.compress(b2, delta_second_data=r2)); d, td = _t(lambda: z.decompress(c, delta_second_data=r3))
    assert bytes(d) == b; return len(c), len(b) / 1e6 / te, len(b) / 1e6 / td
def xor_zstd(b, r, w):
    def enc(): return zstd.ZstdCompressor(level=19, threads=0).compress(np.bitwise_xor(np.frombuffer(b, np.uint8), np.frombuffer(r, np.uint8)).tobytes())
    def dec(c): return np.bitwise_xor(np.frombuffer(zstd.ZstdDecompressor().decompress(c), np.uint8), np.frombuffer(r, np.uint8)).tobytes()
    c, te = _t(enc); d, td = _t(dec, c); assert d == b; return len(c), len(b) / 1e6 / te, len(b) / 1e6 / td
def _zz(tgt, ref):
    d = ordi(tgt) - ordi(ref); return ((d << 1) ^ (d >> 63)).astype(np.uint64)       # zigzag, up to W+1 bits
def intdelta_zipnn(tgt, ref):
    """ordered-integer delta, zigzag, low W bits to ZipNN (byte groups + Huffman); overflow bit (rare) kept as an exception list"""
    W = tgt.dtype.itemsize * 8; ut = np.uint32 if W == 32 else np.uint16
    def enc():
        z = _zz(tgt, ref); hi = np.flatnonzero(z >> W).astype(np.uint32)
        return ZipNN(bytearray_dtype='float32' if W == 32 else 'float16', threads=1).compress(bytearray(z.astype(ut).tobytes())), hi.tobytes()
    def dec(c, hi):
        z = np.frombuffer(bytes(ZipNN(bytearray_dtype='float32' if W == 32 else 'float16', threads=1).decompress(c)), ut).astype(np.uint64)
        z[np.frombuffer(hi, np.uint32)] |= np.uint64(1) << np.uint64(W)
        d = (z >> np.uint64(1)).astype(np.int64) ^ -(z & np.uint64(1)).astype(np.int64)
        return unordi(ordi(ref) + d, tgt.dtype.type)
    (c, hi), te = _t(enc); d, td = _t(dec, c, hi); assert d.tobytes() == tgt.tobytes()
    return len(c) + len(hi), tgt.nbytes / 1e6 / te, tgt.nbytes / 1e6 / td
def dedup64k(b, r, chunk=65536):
    n = len(b) // chunk; a = np.frombuffer(b, np.uint8)[:n * chunk].reshape(n, chunk); c = np.frombuffer(r, np.uint8)[:n * chunk].reshape(n, chunk)
    return float((a == c).all(1).mean()) if n else 0.0
_k = [0]
def ckc(tgt, pred, tensors, mode, X=None, S=None):
    """tensors: list of (count, rowlen). returns (bytes, enc MB/s, dec MB/s)"""
    _k[0] += 1; tag = f'{os.getpid()}_{_k[0]}'; W = tgt.dtype.itemsize * 8
    ft, fp, fo, fn = f'{TMP}/t{tag}.bin', f'{TMP}/p{tag}.bin', f'{TMP}/o{tag}.ckc', f'{TMP}/n{tag}.txt'
    tgt.tofile(ft); files = [ft, fo, fn]
    if pred is not None: pred.tofile(fp); files.append(fp)
    open(fn, 'w').write(''.join(f'{c} {r}\n' for c, r in tensors))
    args = [CKC, str(W), ft, fp if pred is not None else '-', fn, str(mode), fo]
    for A, nm in ((X, 'x'), (S, 's')):
        if A is not None:
            fx = f'{TMP}/{nm}{tag}.u8'; A.astype(np.uint8).tofile(fx); files.append(fx); args.append(fx)
        else: args.append('-')
    r = sp.run(args, capture_output=True, text=True)
    for f in files:
        try: os.remove(f)
        except OSError: pass
    if 'BIT-EXACT' not in r.stdout: raise RuntimeError(f'ckc failed: {r.stdout} {r.stderr}')
    kv = dict(x.split('=') for x in r.stdout.split()[:-1])
    return int(kv['bytes']), float(kv['enc_MBps']), float(kv['dec_MBps'])
def tens_flat(T):
    return [(int(np.prod(s)), int(s[-1]) if len(s) > 1 else int(np.prod(s))) for _, _, s in T]
def run_pair(tgt, ref, tensors, name, single=True, slow=True, extra=None):
    """all baselines + own modes. returns dict method -> (bytes, encMB/s, decMB/s)"""
    b = tgt.tobytes(); r = ref.tobytes(); w = tgt.dtype.itemsize; dt = 'float32' if w == 4 else 'float16'
    res = {}
    def add(k, f, *a):
        t = time.perf_counter(); res[k] = f(*a); print(f'  {name:28s} {k:26s} {res[k][0]:11d} B  {8*res[k][0]/tgt.size:6.3f} b/w  enc {res[k][1]:7.1f} dec {res[k][2]:7.1f} MB/s', flush=True)
    if single:
        if slow: add('zstd-19', zstd19, b); add('xz-6', xz6, b); add('shuffle+zstd-19', shuf_zstd, b, w)
        add('ZipNN single', zipnn_single, b, dt)
        add('ckc single (F, no ref)', ckc, tgt, None, tensors, 'F')
    if slow: add('XOR + zstd-19', xor_zstd, b, r, w)
    add('XOR + ZipNN (its delta mode)', zipnn_xor, b, r, dt)
    add('int delta + ZipNN', intdelta_zipnn, tgt, ref)
    add('FM-Delta style (ckc F)', ckc, tgt, ref, tensors, 'F')
    add('ULPack style (ckc U)', ckc, tgt, ref, tensors, 'U')
    add('own: exponent ctx (1)', ckc, tgt, ref, tensors, 1)
    add('own: + row/col scale (3)', ckc, tgt, ref, tensors, 3)
    add('own: + sign flip (11)', ckc, tgt, ref, tensors, 11)
    res['dedup64k'] = dedup64k(b, r)
    return res
if __name__ == '__main__':
    s0, s1 = sys.argv[1], sys.argv[2]
    ref = py_load(s0); tgt = py_load(s1); T = py_tensors()
    res = run_pair(tgt, ref, tens_flat(T), f'{s0}->{s1}', slow=len(sys.argv) > 3)
    print('identical 64 KB chunks:', res['dedup64k'])
    json.dump(res, open(rf'C:\tmp\industry\checkpoints\out\bench_{s0}_{s1}.json', 'w'))
