"""How many blocks does the exact re-quantiser compute while tests/test_gguf_repo.py runs - the packer before the
"lead" change (HEAD~ source of gguf_repo.py loaded into the module) against the packer now. Same inputs, same outputs.
usage: packcount.py old|new [git revision of the old source]     (run from the package root)"""
import os, runpy, subprocess, sys, time
sys.path.insert(0, os.getcwd())
import mlcodec._ggufq as C
import mlcodec.gguf_repo as G
if sys.argv[1] == "old":
    src = subprocess.run(["git", "show", (sys.argv[2] if len(sys.argv) > 2 else "HEAD") + ":mlcodec/gguf_repo.py"], capture_output=True, text=True, encoding="utf-8").stdout
    exec(compile(src, G.__file__, "exec"), G.__dict__)
cnt = [0, 0, 0.0]; real = C.requant
def counted(ty, ref, qw=None, threads=None, fz=0, gz=0):
    t = time.perf_counter(); out = real(ty, ref, qw, threads, fz, gz); cnt[0] += 1; cnt[1] += len(out); cnt[2] += time.perf_counter() - t; return out
C.requant = counted
t0 = time.perf_counter()
try: runpy.run_path("tests/test_gguf_repo.py", run_name="__main__")
except SystemExit: pass
print("PC %s: %d calls of the re-quantiser, %d blocks, %.1f s in it, test run %.1f s" % (sys.argv[1], cnt[0], cnt[1], cnt[2], time.perf_counter() - t0))
