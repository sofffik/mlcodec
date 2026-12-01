import sys, struct, zipfile, io
sys.path.insert(0, r'C:\tmp\industry\checkpoints\src')
import fetch
u = fetch.url('EleutherAI/pythia-14m', sys.argv[1], 'mp_rank_00_model_states.pt')
n = fetch.size(u); print('size', n)
tail = fetch.get_range(u, n - 400000, n - 1)
# parse zip central directory from the tail
eocd = tail.rfind(b'PK\x05\x06')
cd_size, cd_off = struct.unpack('<II', tail[eocd + 12:eocd + 20]); nent = struct.unpack('<H', tail[eocd + 10:eocd + 12])[0]
print('entries', nent, 'cd_off', cd_off, 'cd_size', cd_size)
if cd_off == 0xFFFFFFFF: print('zip64'); 
cd = tail[len(tail) - (n - cd_off):] if n - cd_off <= len(tail) else fetch.get_range(u, cd_off, n - 1)
p = 0; ents = []
while cd[p:p + 4] == b'PK\x01\x02':
    comp, csz, usz = struct.unpack('<HxxxxxxxxII', cd[p + 10:p + 28]) if False else (struct.unpack('<H', cd[p+10:p+12])[0], *struct.unpack('<II', cd[p+20:p+28]))
    fl, el, cl = struct.unpack('<HHH', cd[p + 28:p + 34]); lho = struct.unpack('<I', cd[p + 42:p + 46])[0]
    name = cd[p + 46:p + 46 + fl].decode(); ents.append((name, comp, csz, lho)); p += 46 + fl + el + cl
print(len(ents)); 
for e in ents[:6] + ents[-6:]: print(e)
big = sorted(ents, key=lambda e: -e[2])[:12]
for e in big: print('BIG', e)
import pickle
open(r'C:\tmp\industry\checkpoints\data\pt_entries_%s.pkl' % sys.argv[1], 'wb').write(pickle.dumps((n, ents)))
