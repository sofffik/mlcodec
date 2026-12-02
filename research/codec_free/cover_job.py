"""Why did a score of 0.99 give 43 % (Swift) and 0.91 give 79 % (Underdog)? The score is taken on tensors of types the
coder can predict. This job reads the HEADER of each target file (range requests) and reports what share of its bytes
is in types the coder predicts at all - the part the score says nothing about.  usage: cover_job.py"""
import collections, os, sys
import xscore_job as X
import xscore2_job as X2
from mlcodec import gguf_repo as G, _ggufq as GQ


def main():
    for repo in dict.fromkeys(X2.CASES):
        files, info = X.ggufs(repo)
        if not files: print("COVER %s | cannot be listed" % repo); continue
        main_files = sorted((f for f in files if "mmproj" not in f[0].lower()), key=lambda x: -x[1])
        tot_repo = sum(s for _, s in files); done = 0
        for fn, sz in main_files[:3]:
            r = X.Remote(repo, fn, sz)
            if r.tl is None: print("COVER %s | %s: header not readable" % (repo, fn)); r.close(); continue
            by = collections.Counter(); sup = 0; allb = 0
            for t in r.tl:
                by[t[1]] += t[4]; allb += t[4]
                if t[1] in G.FLOAT or (t[1] in G.BLOCK and GQ.supported(t[1])) or t[1] in G.INTERLEAVED: sup += t[4]
            print("COVER %s | %s %.1f GB (repository %.1f GB) | bytes in types the coder predicts: %.1f %% | by type: %s"
                  % (repo, fn[-60:], sz / 1e9, tot_repo / 1e9, 100.0 * sup / max(allb, 1), ", ".join("%s %.1f %%" % (k, 100.0 * v / allb) for k, v in by.most_common(6))), flush=True)
            r.close(); done += 1
    print("COVER DONE")


if __name__ == "__main__":
    main()
