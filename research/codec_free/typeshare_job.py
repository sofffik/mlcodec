"""Which quantisation types hold the bytes of the Hub's GGUF repositories? PREDICTION_typeshare.md.
The survey's 300 most-downloaded GGUF repositories (gguf_survey.json); for each, the HEADER of every GGUF file is read
by range requests and the tensor bytes are summed by type. Job k of 20 takes every 20th repository.
Output: one JSON line per repository. Nothing is downloaded beyond the headers."""
import collections, json, os, sys, time
import xscore_job as X
from mlcodec import gguf_repo as G, _ggufq as GQ

NJ = 20; CAP = int(os.environ.get("FILE_CAP", "40"))


def main(k):
    s = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_survey.json"), encoding="utf-8"))
    s = sorted(s, key=lambda r: -r["bytes"])[k::NJ]; t0 = time.time()
    for r in s:
        repo = r["id"]; files, info = X.ggufs(repo)
        if not files: print("TYPES " + json.dumps({"repo": repo, "group": r["group"], "error": "cannot be listed"})); continue
        files = sorted(files, key=lambda x: -x[1]); by = collections.Counter(); read = 0; bad = 0; fetched = 0
        for fn, sz in files[:CAP]:
            if not sz: continue
            try:
                rm = X.Remote(repo, fn, sz)
            except Exception:
                bad += sz; continue
            if rm.tl is None: bad += sz
            else:
                for t in rm.tl: by[t[1]] += t[4]
                read += sz
            fetched += rm.bytes; rm.close()
        print("TYPES " + json.dumps({"repo": repo, "group": r["group"], "repo_bytes": sum(z for _, z in files), "files": len(files), "read_bytes": read, "unread_bytes": bad + sum(z for _, z in files[CAP:]),
                                     "types": dict(by), "fetched_mb": round(fetched / 1e6)}), flush=True)
    sup = sorted(t for t in list(G.BLOCK) + list(G.INTERLEAVED) if t in G.INTERLEAVED or GQ.supported(t))
    print("SUPPORTED " + json.dumps(sorted(set(sup) | set(G.FLOAT))))
    print("TYPESHARE DONE %d repositories in %.0f s" % (len(s), time.time() - t0), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
