"""Fetch single tensors from three consecutive public OLMo-2 7B checkpoints with HTTP range requests (no full download)."""
import sys, json, struct, urllib.request, os
OUT = "C:/tmp/industry/checkpoints/data/olmo7b/"; REV = {246000: "stage1-step246000-tokens1032B", 247000: "stage1-step247000-tokens1036B", 248000: "stage1-step248000-tokens1041B"}
def rng(rev, a, b, shard):
    u = "https://huggingface.co/allenai/OLMo-2-1124-7B/resolve/%s/%s" % (rev, shard); rq = urllib.request.Request(u, headers={"Range": "bytes=%d-%d" % (a, b - 1)})
    return urllib.request.urlopen(rq, timeout=600).read()
shard = "model-00003-of-00006.safetensors"
n = struct.unpack("<Q", rng(REV[248000], 0, 8, shard))[0]; h = json.loads(rng(REV[248000], 8, 8 + n, shard)); base = 8 + n
big = sorted(((k, v["shape"], v["dtype"], v["data_offsets"]) for k, v in h.items() if k != "__metadata__"), key=lambda t: t[3][0])
for k, s, d, o in big[:14]: print(k, s, d, (o[1] - o[0]) // 1000000, "MB")
want = sys.argv[1:]
for k, s, d, o in big:
    if k in want:
        for step, rev in REV.items():
            p = OUT + "%s.%d.f32" % (k.replace(".", "_"), step)
            if not os.path.exists(p) or os.path.getsize(p) != o[1] - o[0]:
                n2 = struct.unpack("<Q", rng(rev, 0, 8, shard))[0]; assert n2 == n; open(p, "wb").write(rng(rev, base + o[0], base + o[1], shard))
            print("saved", p, os.path.getsize(p), s)
