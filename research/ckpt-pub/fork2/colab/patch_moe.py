m = open("C:/tmp/ckpt-pub/fork2/colab/moe_scratch.py", encoding="utf-8").read()
a = '    z = np.load("/content/out/wt103_pythia_ids.npz"); wiki = (z["train"], z["val"]); edu = edu_ids()'
b = '''    if not os.path.exists("/content/out/wt103_pythia_ids.npz"):            # a fresh machine: tokenise WikiText-103 once, as lossy_gpu*.py does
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
        np.savez("/content/out/wt103_pythia_ids.npz", train=get("train-00000-of-00002.parquet", 60_000_000), val=get("validation-00000-of-00001.parquet", 2_000_000))
        say("WikiText-103 tokenised on this machine")
    z = np.load("/content/out/wt103_pythia_ids.npz"); wiki = (z["train"], z["val"]); edu = edu_ids()'''
if "a fresh machine: tokenise" not in m:
    assert m.count(a) == 1; m = m.replace(a, b)
open("C:/tmp/ckpt-pub/fork2/colab/moe_scratch.py", "w", encoding="utf-8", newline="\n").write(m)
# the runner marks a job done when its shell finished, even if Python failed: make a failed job leave no done-marker
r = open("C:/tmp/ckpt-pub/fork2/colab/runner2.py", encoding="utf-8").read()
a = 'run_bg("(%s) > /content/jobs/%s.log 2>&1; echo %s >> /content/jobs/done.txt" % (cmd, name, name))'
b = 'run_bg("(%s) > /content/jobs/%s.log 2>&1 && echo %s >> /content/jobs/done.txt || echo %s >> /content/jobs/failed.txt" % (cmd, name, name, name))'
assert r.count(a) == 1; r = r.replace(a, b)
a2 = '            if fetch("/content/jobs/done.txt", d) and name in open(d, encoding="utf-8").read().split(): ok = True; break'
b2 = a2 + '\n            fl = os.path.join(TMP, "failed.txt")\n            if fetch("/content/jobs/failed.txt", fl) and name in open(fl, encoding="utf-8").read().split(): say("FAILED (python error)", name); collect(name); break'
assert r.count(a2) == 1; r = r.replace(a2, b2)
open("C:/tmp/ckpt-pub/fork2/colab/runner2.py", "w", encoding="utf-8", newline="\n").write(r)
r3 = open("C:/tmp/ckpt-pub/fork2/colab/runner3.py", encoding="utf-8").read()
assert r3.count(a) == 1 and r3.count(a2) == 1; r3 = r3.replace(a, b).replace(a2, b2)
open("C:/tmp/ckpt-pub/fork2/colab/runner3.py", "w", encoding="utf-8", newline="\n").write(r3)
print("patched moe_scratch.py, runner2.py, runner3.py")
