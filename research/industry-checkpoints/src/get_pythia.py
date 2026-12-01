"""Download only the needed tensors of EleutherAI/pythia-14m training-state files (Apache-2.0) by HTTP range.
usage: get_pythia.py <step> <what: w|wmv|w16>..."""
import sys, struct, json, os
sys.path.insert(0, r'C:\tmp\industry\checkpoints\src')
import fetch, pt_layout
D = r'C:\tmp\industry\checkpoints\data\pythia14m'; os.makedirs(D, exist_ok=True)
def entries(u):
    n = fetch.size(u); tail = fetch.get_range(u, n - 4096, n - 1)
    eocd = tail.rfind(b'PK\x05\x06'); cd_off = struct.unpack('<I', tail[eocd + 16:eocd + 20])[0]
    cd = tail[len(tail) - (n - cd_off):]; p = 0; ents = {}
    while cd[p:p + 4] == b'PK\x01\x02':
        comp = struct.unpack('<H', cd[p + 10:p + 12])[0]; csz = struct.unpack('<I', cd[p + 20:p + 24])[0]
        fl, el, cl = struct.unpack('<HHH', cd[p + 28:p + 34]); lho = struct.unpack('<I', cd[p + 42:p + 46])[0]
        assert comp == 0
        ents[cd[p + 46:p + 46 + fl].decode().split('/', 1)[1]] = (csz, lho); p += 46 + fl + el + cl
    return ents
def grab(u, ents, key, out, nbytes):
    if os.path.exists(out) and os.path.getsize(out) == nbytes: return
    csz, lho = ents[f'data/{key}']; assert csz == nbytes, (csz, nbytes)
    h = fetch.get_range(u, lho, lho + 29); fl, el = struct.unpack('<HH', h[26:30])
    a = lho + 30 + fl + el
    fetch.get_big(u, a, a + csz - 1, out)
    assert os.path.getsize(out) == nbytes
step = sys.argv[1]; what = sys.argv[2]
rev = f'step{step}'; u = fetch.url('EleutherAI/pythia-14m', rev, 'mp_rank_00_model_states.pt')
ents = entries(u); L = pt_layout.layout(rev)
o = L['optimizer']; st = o['optimizer_state_dict']['state']
meta = {'step': int(step), 'param_groups': [{k: v for k, v in g.items() if k != 'params'} for g in o['optimizer_state_dict']['param_groups']],
        'cur_scale': o['cur_scale'], 'tensors': {k: v[1:] for k, v in L['module'].items()}}
json.dump(meta, open(f'{D}/step{step}_meta.json', 'w'), indent=0)
jobs = []
for gi in (0, 1):
    t = o['fp32_groups_flat'][gi]; n = t[4][0]
    if 'w' in what and what != 'w16': jobs.append((t[1], f'{D}/step{step}_g{gi}_w.f32', n * 4))
    if 'm' in what: jobs.append((st[gi]['exp_avg'][1], f'{D}/step{step}_g{gi}_m.f32', n * 4))
    if 'v' in what: jobs.append((st[gi]['exp_avg_sq'][1], f'{D}/step{step}_g{gi}_v.f32', n * 4))
if what == 'w16':
    for key in ('0', '1'):
        jobs.append((key, f'{D}/step{step}_s{key}_w.f16', ents[f'data/{key}'][0]))
for key, out, nb in jobs:
    grab(u, ents, key, out, nb); print('ok', out, nb, flush=True)
print(f'total downloaded {fetch.total()/1e6:.1f} MB', flush=True)
