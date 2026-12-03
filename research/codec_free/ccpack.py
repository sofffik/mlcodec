"""ccore with its own safetensors named: which tensors still cost bytes, and why? Pack on the runner, then read the
container's manifest: stored bytes by segment kind, tensor type and tensor name pattern, the largest segments."""
import collections, os, re, sys
from huggingface_hub import HfApi, hf_hub_download
from mlcodec import gguf_repo as G
W = os.environ.get("WORK", "/mnt/work"); R = "ccore/Qwen3.5-4B-3D-Coder"; api = HfApi()
files = [s.rfilename for s in api.model_info(R).siblings]
gg = [hf_hub_download(R, f, local_dir=os.path.join(W, "g")) for f in files if f.endswith(".gguf")]
st = [hf_hub_download(R, f, local_dir=os.path.join(W, "s")) for f in files if f.endswith(".safetensors")]
box = os.path.join(W, "cc.fdlg"); logs = []; G.pack(gg, box, log=logs.append, external=st)
for l in logs:
    if "paired" in l or "upstream" in l: print("CK", l[:300])
with open(box, "rb") as fh: man = G._manifest(fh)
tl = {os.path.basename(p): G._tensors(p) for p in gg}
agg = collections.Counter(); big = []
for x in man["files"]:
    if x.get("ext"): continue
    off = 0; tens = {t[3]: t for t in (tl.get(x["name"]) or [])}
    for sg in x["segs"]:
        t = tens.get(off); size = man["blobs"][sg["b"]][1] if "b" in sg else (man["blobs"][sg["res"]][1] if "res" in sg else 0)
        if "law" in sg: size += man["blobs"][sg["law"]][1]
        kind = sg["k"] + ("/cq" if "cq" in sg else ""); name = re.sub(r"\d+", "N", t[0]) if t else "(gap)"; ty = t[1] if t else "-"
        agg[(x["name"][-28:], kind, ty, name)] += size; big.append((size, x["name"][-28:], kind, ty, t[0] if t else "-", sg["len"]))
        off += sg["len"]
tot = sum(agg.values())
print("CK stored %.1f MB in %d groups" % (tot / 1e6, len(agg)))
for k, v in agg.most_common(25): print("CK %7.1f MB %5.1f %% | %-28s %-6s %-7s %s" % (v / 1e6, 100.0 * v / tot, k[0], k[1], k[2], k[3]))
for s_ in sorted(big, reverse=True)[:12]: print("CK big %7.1f MB of %7.1f MB | %s %s %s %s" % (s_[0] / 1e6, s_[5] / 1e6, s_[1], s_[2], s_[3], s_[4]))
