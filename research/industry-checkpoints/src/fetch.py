"""Plain-HTTPS range fetches from huggingface.co (public files, no login). Logs every byte downloaded."""
import urllib.request, os, time, sys
LOG = r'C:\tmp\industry\checkpoints\data\download_log.csv'
UA = {'User-Agent': 'python-urllib'}
def url(repo, rev, path): return f'https://huggingface.co/{repo}/resolve/{rev}/{path}'
def _log(u, n):
    with open(LOG, 'a') as f: f.write(f'{time.strftime("%H:%M:%S")},{u},{n}\n')
def get_range(u, a, b, tries=4):
    """bytes a..b inclusive"""
    for k in range(tries):
        try:
            rq = urllib.request.Request(u, headers={**UA, 'Range': f'bytes={a}-{b}'})
            with urllib.request.urlopen(rq, timeout=120) as r:
                d = r.read()
            if len(d) != b - a + 1: raise IOError(f'short read {len(d)} vs {b-a+1} status {r.status}')
            _log(u, len(d)); return d
        except Exception as e:
            err = e; time.sleep(2 + 3 * k)
    raise err
def size(u):
    rq = urllib.request.Request(u, headers={**UA, 'Range': 'bytes=0-0'})
    with urllib.request.urlopen(rq, timeout=60) as r:
        _log(u, 1); return int(r.headers['Content-Range'].split('/')[1])
def get_big(u, a, b, out, chunk=8 << 20):
    """stream bytes a..b into file `out` (resumable)"""
    have = os.path.getsize(out) if os.path.exists(out) else 0
    with open(out, 'ab') as f:
        while a + have <= b:
            e = min(b, a + have + chunk - 1)
            d = get_range(u, a + have, e); f.write(d); have += len(d)
    return have
def total():
    t = 0
    if os.path.exists(LOG):
        for l in open(LOG): t += int(l.rsplit(',', 1)[1])
    return t
if __name__ == '__main__': print(f'{total()/1e6:.1f} MB downloaded so far')
