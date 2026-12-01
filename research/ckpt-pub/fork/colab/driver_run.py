import subprocess, sys, time
runs = [("writer", 666, "cpu"), ("lightning", 666, "cpu"), ("fromfile", 666, "cpu")] + [(sc, 500, "cuda") for sc in ("plain", "single", "writer", "lightning", "fromfile")]
for sc, M, dev in runs:
    t0 = time.time(); r = subprocess.run([sys.executable, "/content/memtest.py", sc, str(M), "/content/w", dev], capture_output=True, text=True)
    text = r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "%s on %s: FAILED rc=%d %s" % (sc, dev, r.returncode, r.stderr[-500:])
    print(text, "\n   (%.0f s)" % (time.time() - t0), flush=True); open("/content/results_new.txt", "a").write(text + "\n")
print("ALL DONE")
