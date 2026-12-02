"""Where her DSC subgraph merging would apply: a batch made of VERSIONS of one source file (real git history).
A node (sequence, position, layer) of a sliding-window-attention model depends only on the R_l = 1 + l (w - 1) tokens
ending at that position, so two nodes with the same window are one computation. Counted exactly (rolling hash over
the real versions): nodes without sharing, with prefix sharing only (what a prefix cache gives), and with her sharing
of any identical window. Tokens are approximated by 4 bytes; window w = 64 tokens a layer."""
import subprocess, sys
import numpy as np

REPO = sys.argv[1] if len(sys.argv) > 1 else "C:/tmp/mlcodec-pkg"
W_TOK, BPT, LAYERS = 64, 4, (1, 2, 4, 8, 12)
B = np.uint64(1099511628211)


def git(*a): return subprocess.run(["git", "-C", REPO] + list(a), capture_output=True).stdout


M64 = (1 << 64) - 1; BI = 1099511628211; NMAX = 60001
_pw = [1] * (NMAX + 1)
for _i in range(NMAX): _pw[_i + 1] = (_pw[_i] * BI) & M64
PW = np.array(_pw, np.uint64)


def prefix(x):
    """prefix hashes of the bytes, computed once per version"""
    h = 0; out = [0] * (len(x) + 1)
    for i, c in enumerate(x.tolist()): h = (h * BI + c + 1) & M64; out[i + 1] = h
    return np.array(out, np.uint64)


def hashes(H, R):
    """hash of the R bytes ending at every position (shorter at the start: the start is part of the window)"""
    n = len(H) - 1; t = np.arange(1, n + 1); a = np.maximum(t - R, 0)
    with np.errstate(over="ignore"):
        return H[t] - H[a] * PW[t - a] + (a == 0).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)


files = [l for l in git("ls-files", "mlcodec", "src_c").decode().split() if l.endswith((".py", ".c", ".h"))]
rank = sorted(((len(git("log", "--format=%H", "--", f).split()), f) for f in files), reverse=True)[:6]
print("batch = all versions of one file in the git history of %s; window %d tokens (~%d bytes) a layer" % (REPO.split("/")[-1], W_TOK, W_TOK * BPT))
tot = {l: [0, 0, 0] for l in LAYERS}
for nv, f in rank:
    vers = [np.frombuffer(git("show", "%s:%s" % (h.decode(), f)), np.uint8)[:60000] for h in git("log", "--format=%H", "--", f).split()][:40]
    vers = [v for v in vers if len(v) > 100]; total = sum(len(v) for v in vers); row = []; vers = [prefix(v) for v in vers]
    pre = len(np.unique(np.concatenate([hashes(v, 10 ** 9) for v in vers])))                       # distinct whole prefixes
    for l in LAYERS:
        R = BPT * (1 + l * (W_TOK - 1)); win = len(np.unique(np.concatenate([hashes(v, R) for v in vers])))
        row.append("layer %2d: %5.1fx" % (l, total / win)); tot[l][0] += total; tot[l][1] += pre; tot[l][2] += win
    print("  %-26s %2d versions, %7d bytes | prefix sharing %4.1fx | her window sharing %s" % (f, len(vers), total, total / pre, " ".join(row)), flush=True)
print("ALL six files: prefix sharing %.1fx | window sharing %s" % (tot[1][0] / tot[1][1], " ".join("layer %d: %.1fx" % (l, tot[l][0] / tot[l][2]) for l in LAYERS)))
L = max(LAYERS); print("whole model of %d layers (nodes summed over layers 1..%d, interpolated over the measured layers): see the per-layer figures; the deepest layer is the floor" % (L, L))
