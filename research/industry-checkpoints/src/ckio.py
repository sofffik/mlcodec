"""Shared helpers: loading, ordered-integer view of floats, tensor tables."""
import numpy as np, json, os
D = r'C:\tmp\industry\checkpoints\data'
def py_path(step, kind='w', g=0): return f'{D}/pythia14m/step{step}_g{g}_{kind}.f32'
def py_load(step, kind='w', g=0):
    p = py_path(step, kind, g)
    assert os.path.exists(p), f'MISSING INPUT {p}'
    return np.fromfile(p, dtype='<f4')
def py_tensors(step=143000):
    """[(name, offset, shape)] of the flat fp32 group 0, in storage order"""
    m = json.load(open(f'{D}/pythia14m/step{step}_meta.json'))
    t = [(k, v[2], tuple(v[3])) for k, v in m['tensors'].items() if v[0] == '0']
    t.sort(key=lambda x: x[1]); return t
def group_of(name):
    if 'word_embeddings' in name: return 'embed_in'
    if 'final_linear' in name or 'embed_out' in name: return 'embed_out'
    return 'blocks'
def ordi(x):
    """monotone bijection float bit pattern -> signed integer (int64). works for float32 and float16 arrays"""
    if x.dtype == np.float32:
        u = x.view(np.uint32).astype(np.int64); return np.where(u >> 31, -(u & 0x7FFFFFFF) - 1, u)
    u = x.view(np.uint16).astype(np.int64); return np.where(u >> 15, -(u & 0x7FFF) - 1, u)
def unordi(o, dt=np.float32):
    if dt == np.float32:
        return np.where(o < 0, (-(o + 1)) | 0x80000000, o).astype(np.uint32).view(np.float32)
    return np.where(o < 0, (-(o + 1)) | 0x8000, o).astype(np.uint16).view(np.float16)
def bitlen(a):
    """bit length of non-negative int64 array"""
    a = a.astype(np.uint64); out = np.zeros(a.shape, np.int8)
    nz = a > 0
    out[nz] = np.floor(np.log2(a[nz].astype(np.float64))).astype(np.int8) + 1
    # guard float rounding at powers of two
    big = nz & ((a >> out.astype(np.uint64).clip(0, 63)) > 0); out[big] += 1
    return out
def expfield(x):
    if x.dtype == np.float32: return ((x.view(np.uint32) >> 23) & 0xFF).astype(np.int16)
    return ((x.view(np.uint16) >> 10) & 0x1F).astype(np.int16)
def ent(counts):
    c = np.asarray(counts, np.float64).ravel(); c = c[c > 0]; n = c.sum()
    return float(-(c * np.log2(c / n)).sum() / n) if n else 0.0
def cond_ent(ctx, sym, nsym=64):
    """H(sym | ctx) in bits per sample, empirical (static). ctx, sym non-negative ints"""
    key = ctx.astype(np.int64) * nsym + sym
    c = np.bincount(key); c = c[c > 0]
    cc = np.bincount(ctx.astype(np.int64)); cc = cc[cc > 0]
    n = len(sym)
    return float((-(c * np.log2(c)).sum() + (cc * np.log2(cc)).sum()) / n)
