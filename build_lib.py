"""Build the fdl4 C library (src_c/fdl4.c) as a shared library into mlcodec/_lib/, for the Python package.

Compilers tried, in order: clang (it produces the fastest decoder for this code), then cc / gcc, then zig (pip install ziglang).
On Windows only zig is tried (the code uses GCC/Clang builtins, not MSVC). All arithmetic is whole-number, so every compiler
writes and reads the same bytes.
Copyright (c) 2026 Sofia Budman.
"""
import os
import shlex
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, 'src_c', 'fdl4.c')
outdir = os.path.join(here, 'mlcodec', '_lib')
os.makedirs(outdir, exist_ok=True)
for old in os.listdir(outdir):                      # keep only the library itself in the package
    os.remove(os.path.join(outdir, old))
name = {'win32': 'fdl4.dll', 'darwin': 'libfdl4.dylib'}.get(sys.platform, 'libfdl4.so')
out = os.path.join(outdir, name)
flags = ['-shared', '-O3', '-fvisibility=hidden', '-o', out, src]
if sys.platform != 'win32':
    flags = ['-fPIC', '-pthread'] + flags
zig = [sys.executable, '-m', 'ziglang', 'cc']
if sys.platform == 'darwin':
    arch = shlex.split(os.environ.get('ARCHFLAGS', ''))
    compilers = [['clang'] + arch, ['cc'] + arch, zig]
elif sys.platform == 'win32':
    compilers = [zig]
else:
    compilers = [['clang'], ['cc'], ['gcc'], zig]
for cc in compilers:
    try:
        r = subprocess.run(cc + flags, capture_output=True, text=True)
    except OSError:
        continue
    if r.returncode == 0 and os.path.exists(out):
        for extra in os.listdir(outdir):            # zig on Windows also writes .lib / .pdb
            if extra != name:
                os.remove(os.path.join(outdir, extra))
        print('built', out, 'with', ' '.join(cc))
        break
    print('compiler', ' '.join(cc), 'failed:', (r.stderr or '')[:300])
else:
    sys.exit('no working C compiler found (try: pip install ziglang)')
