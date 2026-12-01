import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg", ignore_errors=True); os.makedirs("/content/pkg")
subprocess.run(["tar", "-xzf", "/content/mlcodec_src.tar.gz", "-C", "/content/pkg"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "/content/pkg"], capture_output=True, text=True); print(r.stderr[-200:])
env = dict(os.environ, SMOKE="1")
for s, extra in (("colab_replay.py", [""]), ("colab_optims.py", [])):
    r = subprocess.run([sys.executable, "/content/" + s, "/content/smoke_" + s[:-3]] + extra, capture_output=True, text=True, env=env, timeout=1500)
    out = [l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l and "warn(" not in l]
    print("#### %s exit %d" % (s, r.returncode)); print("\n".join(out[-14:]))
