"""How many rows of the input embedding does a training batch touch? No model needed: a row gets a non-zero gradient
only if its token is in the batch. Counts distinct tokens for batch sizes from 128 to 4 M tokens on real text
(WikiText-103), with batches made of shuffled 512-token pieces as a data loader would make them.
Also saves the Pythia token ids for the training runs that follow."""
import sys, time, numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
N_MAX = 45_000_000
texts = [t for t in pq.read_table(sys.argv[1], columns=["text"]).column("text").to_pylist() if t and t.strip()]
print("text: %d lines, %.0f MB" % (len(texts), sum(map(len, texts)) / 1e6), flush=True)
def tokenise(name):
    tok = AutoTokenizer.from_pretrained(name); out = []; n = 0; t0 = time.time()
    for i in range(0, len(texts), 20000):
        for ids in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]: out.append(np.asarray(ids, np.int32)); n += len(ids)
        if n >= N_MAX: break
    ids = np.concatenate(out)[:N_MAX]
    print("%s: %.1f M tokens in %.0f s" % (name, ids.size / 1e6, time.time() - t0), flush=True)
    return ids
def table(name, rows, ids):
    r = np.random.default_rng(7); P = 512; pieces = ids[:ids.size // P * P].reshape(-1, P); pieces = pieces[r.permutation(len(pieces))]; flat = pieces.reshape(-1)
    cnt = np.bincount(ids, minlength=rows).astype(np.float64); p = cnt / cnt.sum()
    print("\n%s: %d embedding rows; %.1f%% of the rows never occur in these %.0f M tokens" % (name, rows, 100 * np.mean(cnt == 0), ids.size / 1e6))
    print("   share of embedding rows NOT touched      over 1 step      over 10 steps    over 100 steps     (direct count; 'est.' = from token frequencies, optimistic for rare tokens)")
    for B in (128, 1024, 8192, 65536, 524288, 4194304):
        cells = []
        for K in (1, 10, 100):
            need = B * K
            if need * 2 <= flat.size:
                reps = int(min(5, flat.size // need)); u = [np.unique(flat[j * need:(j + 1) * need]).size for j in range(reps)]
                cells.append("%6.2f%%        " % (100 * (1 - np.mean(u) / rows)))
            else:
                cells.append("%6.2f%% (est.) " % (100 * np.mean(np.exp(need * np.log1p(-np.minimum(p, 0.999999))))))
        print("   batch of %9d tokens:              %s  %s  %s" % (B, cells[0], cells[1], cells[2]), flush=True)
ids = tokenise("EleutherAI/pythia-70m"); np.save("train_ids_pythia.npy", ids); table("Pythia tokenizer (GPT-NeoX)", 50304, ids)
try:
    ids2 = tokenise("Qwen/Qwen2.5-0.5B"); table("Qwen2.5 tokenizer", 151936, ids2)
except Exception as e: print("Qwen tokenizer not run: %r" % (repr(e)[:120],))
print("\ninput embedding as a share of all parameters (models with separate input and output embeddings; with tied embeddings")
print("every row gets a gradient through the output layer, so nothing is untouched):")
for n, d, total in (("Pythia-70m", 512, 70.4e6), ("Pythia-160m", 768, 162.3e6), ("Pythia-410m", 1024, 405.3e6), ("Pythia-1.4b", 2048, 1.415e9), ("Pythia-2.8b", 2560, 2.775e9), ("Pythia-6.9b", 4096, 6.857e9), ("Pythia-12b", 5120, 11.846e9)):
    print("   %-12s %5.1f%%" % (n, 100 * 50304 * d / total))
