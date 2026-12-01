p = "runner4.py"; s = open(p, encoding="utf-8").read()
old = '''def colab(*args, timeout=300):
    try:
        r = subprocess.run([EXE, *args], capture_output=True, text=True, timeout=timeout, env=ENV, encoding="utf-8", errors="replace"); return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired: return -1, "timeout"
'''
new = '''def colab(*args, timeout=300):
    # colab.exe is a launcher with its own child: on Windows a plain timeout kills only the launcher and the read of the
    # child's output then waits forever (it hung for 43 h on 2026-11-27 while the laptop slept). Kill the whole tree.
    pr = subprocess.Popen([EXE, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV, encoding="utf-8", errors="replace")
    try:
        out, _ = pr.communicate(timeout=timeout); return pr.returncode, out or ""
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(pr.pid), "/T", "/F"], capture_output=True)
        try: pr.communicate(timeout=30)
        except Exception: pass
        return -1, "timeout"
'''
assert s.count(old) == 1, "colab() not found"
s = s.replace(old, new); open(p, "w", encoding="utf-8").write(s); print("patched")
