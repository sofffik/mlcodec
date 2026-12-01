"""Best and median single-encode speed per source variant, variants interleaved so that machine drift hits all alike."""
import subprocess as sp, sys, statistics
V = sys.argv[1].split(","); ROUNDS = 7
CASES = [("16-bit-valued float32 (IEEE halves in float32), single", "32", "x_t32.bin"), ("bfloat16 kept in float32, single", "32", "bf32.bin"),
         ("float16 directly, single", "16", "x_t16.bin"), ("true float32, single", "32", "f32.bin")]
for level, lname in ((0, "fast"), (1, "compact")):
    print("\n--- %s profile, 1 thread; encode MB/s best / median of %d, decode MB/s best; size %% ---" % (lname, ROUNDS), flush=True)
    for title, w, f in CASES:
        enc = {v: [] for v in V}; dec = {v: [] for v in V}; pct = {}
        for _ in range(ROUNDS):
            for v in V:
                o = sp.run(["./x_" + v, w, f, "-", "1", "3", str(level)], capture_output=True, text=True).stdout
                if "BIT-EXACT" not in o: continue
                d = dict(x.split("=") for x in o.split() if "=" in x); enc[v].append(float(d["enc_MBps"])); dec[v].append(float(d["dec_MBps"])); pct[v] = d["pct"]
        print(title, flush=True); base = max(enc[V[0]]) if enc[V[0]] else 1.0
        for v in V:
            if not enc[v]: print("    %-20s FAILED" % v); continue
            print("    %-20s %5.0f / %5.0f   (x%.2f of %s)   decode %5.0f   %s%%" % (v, max(enc[v]), statistics.median(enc[v]), max(enc[v]) / base, V[0], max(dec[v]), pct[v]), flush=True)
