"""Read data.pkl of a torch zip checkpoint with a restricted unpickler: no code from the file is executed.
Tensors become ('T', storage_key, dtype, offset, shape) records."""
import sys, pickle, io, struct, collections
sys.path.insert(0, r'C:\tmp\industry\checkpoints\src')
import fetch
class St:
    def __init__(s, name): s.name = name
    def __repr__(s): return s.name
def rebuild(storage, offset, size, stride, *a): return ('T', storage[0], storage[1], offset, tuple(size))
def rebuild_param(data, requires_grad, hooks): return data
class Stub:
    def __init__(s, *a, **k): s.a = a; s.k = k; s.state = None
    def __setstate__(s, st): s.state = st
    def __repr__(s): return f'Stub({s.a},{s.state})'
class U(pickle.Unpickler):
    def find_class(s, mod, name):
        if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
        if mod == 'torch._utils' and name == '_rebuild_tensor_v2': return rebuild
        if mod == 'torch._utils' and name == '_rebuild_parameter': return rebuild_param
        if mod == 'torch' and name.endswith('Storage'): return St(name)
        print('UNKNOWN CLASS (stubbed):', mod, name)
        return type(name, (Stub,), {})
    def persistent_load(s, pid):  # ('storage', type, key, location, numel)
        return (pid[2], repr(pid[1]), pid[4])
def layout(rev):
    u = fetch.url('EleutherAI/pythia-14m', rev, 'mp_rank_00_model_states.pt')
    head = fetch.get_range(u, 0, 26000)
    fl, el = struct.unpack('<HH', head[26:30]); csz = struct.unpack('<I', head[18:22])[0]
    s = 30 + fl + el
    return U(io.BytesIO(head[s:s + 24061])).load()
def show(o, d=0, key=''):
    pad = '  ' * d
    if isinstance(o, dict):
        print(f'{pad}{key}: dict[{len(o)}]')
        for i, (k, v) in enumerate(o.items()):
            if i < 12 or d < 1: show(v, d + 1, str(k))
            elif i == 12: print(pad + '   ...')
    elif isinstance(o, (list, tuple)) and not (len(o) and o[0] == 'T'):
        print(f'{pad}{key}: {type(o).__name__}[{len(o)}]')
        for i, v in enumerate(o[:6]): show(v, d + 1, str(i))
    else: print(f'{pad}{key}: {str(o)[:150]}')
if __name__ == '__main__':
    o = layout(sys.argv[1]); show(o)
    pickle.dump(o, open(r'C:\tmp\industry\checkpoints\data\layout_%s.pkl' % sys.argv[1], 'wb'))
