"""which format are the importance-matrix files that repositories ship today? reads the first 4 bytes of each (range request).
usage: imx_format_survey.py [repositories per uploader]"""
import json, sys, urllib.request

def get(url, headers=None):
    req = urllib.request.Request(url, headers=dict({"User-Agent": "survey"}, **(headers or {})))
    with urllib.request.urlopen(req, timeout=30) as r: return r.read()

n = int(sys.argv[1]) if len(sys.argv) > 1 else 12; rows = []
for author in ("bartowski", "mradermacher", "unsloth", "lmstudio-community"):
    try: models = json.loads(get("https://huggingface.co/api/models?author=%s&sort=lastModified&direction=-1&limit=%d&filter=gguf" % (author, 4 * n)))
    except Exception as e: print("SURVEY %s: listing failed (%s)" % (author, e)); continue
    seen = 0; kinds = {}
    for m in models:
        if seen >= n: break
        try: files = json.loads(get("https://huggingface.co/api/models/%s/tree/main" % m["id"]))
        except Exception: continue
        imx = [f for f in files if f["path"].lower().endswith((".imatrix", "imatrix.dat", "imatrix.gguf", ".imatrix.gguf")) or "imatrix" in f["path"].lower() and not f["path"].lower().endswith((".md", ".png", ".txt", ".json"))]
        imx = [f for f in imx if f.get("size", 0) < 400e6 and not any(t in f["path"] for t in ("Q2", "Q3", "Q4", "Q5", "Q6", "Q8", "IQ"))]
        if not imx: kinds["no matrix file"] = kinds.get("no matrix file", 0) + 1; seen += 1; continue
        f = imx[0]
        try: magic = get("https://huggingface.co/%s/resolve/main/%s" % (m["id"], f["path"]), {"Range": "bytes=0-3"})[:4]
        except Exception as e: kinds["unreadable"] = kinds.get("unreadable", 0) + 1; seen += 1; continue
        k = "GGUF format" if magic == b"GGUF" else "legacy format"
        kinds[k] = kinds.get(k, 0) + 1; seen += 1; rows.append((author, m["id"], f["path"], k, m.get("lastModified", "")[:10]))
    print("SURVEY %-20s %d most recently changed GGUF repositories: %s" % (author, seen, ", ".join("%s %d" % kv for kv in sorted(kinds.items()))), flush=True)
for r in rows[:60]: print("SURVEYROW %s | %s | %s | %s | %s" % r)
