"""Tokenises WikiText-103 with the Pythia tokenizer into /content/out/wt103_pythia_ids.npz if it is not there (a fresh machine)."""
import os, urllib.request, numpy as np
P = "/content/out/wt103_pythia_ids.npz"
if os.path.exists(P): print("already there"); raise SystemExit
import pyarrow.parquet as pq
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m"); base = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/"; os.makedirs("/content/out", exist_ok=True)
def get(name, limit):
    path = "/content/" + name
    if not os.path.exists(path): urllib.request.urlretrieve(base + name, path)
    texts = [t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t and t.strip()]; out = []; n = 0
    for i in range(0, len(texts), 20000):
        for x in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]: out.append(np.asarray(x, np.int32)); n += len(x)
        if n >= limit: break
    return np.concatenate(out)[:limit]
np.savez(P + ".tmp.npz", train=get("train-00000-of-00002.parquet", 60_000_000), val=get("validation-00000-of-00001.parquet", 2_000_000)); os.replace(P + ".tmp.npz", P)
print("WikiText-103 tokenised")
