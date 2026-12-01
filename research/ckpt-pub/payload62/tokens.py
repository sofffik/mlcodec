"""Round 62: the honest cost of coding tokenised training data. Round 61b's order-1 figure (6.14 bits) was fitted on the
data it scored, so it ignores the model's own cost. Here every number is one a real coder actually pays:
  - SEQUENTIAL adaptive cost: code each token with the counts seen so far (Krichevsky-Trofimov / Laplace), so the model
    is learned as it goes and its cost is inside the number. Orders 0 and 1, and order 1 with the context hashed into a
    smaller table (what a real coder would do with a 151k vocabulary).
  - held-out: counts from the first half, cost measured on the second.
  - against zstd -19 / -9 and xz -9 on the same bytes, and against the fitted order-1 figure, to show the gap.
Also, since a dataset is a stream of documents, the ids are kept in their natural order, not shuffled.
usage: tokens.py <tokeniser> <MB of text>"""
import os, sys, time, lzma
import numpy as np, zstandard
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
MB = float(sys.argv[2]) if len(sys.argv) > 2 else 64
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(MODEL)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:6%]")["text"])
ids = np.asarray(tok(text[:int(MB * 1e6)])["input_ids"], np.int64); V = int(ids.max()) + 1
print("### %s: %.2f M ids, vocabulary seen %d, stored as uint32 = %.1f MB" % (MODEL, ids.size / 1e6, V, ids.size * 4 / 1e6), flush=True)
def H(sym, k):
    c = np.bincount(np.asarray(sym).reshape(-1), minlength=k).astype(np.float64); p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())
def seq_order0(s, V):
    """sequential cost with a Laplace estimator: sum -log2((count+1/2)/(i+V/2))"""
    cnt = np.zeros(V, np.int64); bits = 0.0
    # vectorised: the count of a symbol before position i is its running occurrence index
    order = np.argsort(s, kind="stable"); occ = np.empty(s.size, np.int64)
    srt = s[order]; start = np.r_[0, np.flatnonzero(srt[1:] != srt[:-1]) + 1, srt.size]
    for a, b in zip(start[:-1], start[1:]): occ[order[a:b]] = np.arange(b - a)
    i = np.arange(s.size, dtype=np.float64)
    bits = float(np.sum(-np.log2((occ + 0.5) / (i + V * 0.5))))
    return bits / s.size
def seq_order1_hashed(s, V, bits_ctx):
    """sequential cost, context = the previous token hashed into 2^bits_ctx buckets (a real coder's table)"""
    K = 1 << bits_ctx
    ctx = np.concatenate([[0], s[:-1]]) % K
    key = ctx * V + s                                   # (context, symbol) pair
    # running occurrence of each pair, and of each context
    o = np.argsort(key, kind="stable"); ks = key[o]; occ = np.empty(s.size, np.int64)
    st = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1, ks.size]
    for a, b in zip(st[:-1], st[1:]): occ[o[a:b]] = np.arange(b - a)
    oc = np.argsort(ctx, kind="stable"); cs = ctx[oc]; occc = np.empty(s.size, np.int64)
    st = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1, cs.size]
    for a, b in zip(st[:-1], st[1:]): occc[oc[a:b]] = np.arange(b - a)
    return float(np.sum(-np.log2((occ + 0.5) / (occc + V * 0.5)))) / s.size
def heldout_order1(s, V):
    h = s.size // 2; tr, te = s[:h], s[h:]
    ctx_tr = np.concatenate([[0], tr[:-1]]); ctx_te = np.concatenate([[tr[-1]], te[:-1]])
    # cost on the test half with Laplace-smoothed counts from the train half (sparse, by context groups)
    key = ctx_tr * V + tr; u, c = np.unique(key, return_counts=True)
    ctot = np.bincount(ctx_tr, minlength=V).astype(np.float64)
    kq = ctx_te * V + te; pos = np.searchsorted(u, kq); pos = np.clip(pos, 0, u.size - 1)
    cnt = np.where(u[pos] == kq, c[pos], 0).astype(np.float64)
    p = (cnt + 0.5) / (ctot[ctx_te] + V * 0.5)
    return float(np.sum(-np.log2(p))) / te.size
b = ids.astype(np.uint32).tobytes(); raw = len(b)
def tm(f):
    t0 = time.perf_counter(); r = f(); return r, time.perf_counter() - t0
z19, t19 = tm(lambda: zstandard.ZstdCompressor(level=19).compress(b))
z9, t9 = tm(lambda: zstandard.ZstdCompressor(level=9).compress(b))
xz, txz = tm(lambda: lzma.compress(b, preset=9))
print("   zstd -19 %6.2f%% (%.1f MB/s) | zstd -9 %6.2f%% (%.0f MB/s) | xz -9 %6.2f%% (%.1f MB/s)" % (
    100 * len(z19) / raw, raw / t19 / 1e6, 100 * len(z9) / raw, raw / t9 / 1e6, 100 * len(xz) / raw, raw / txz / 1e6), flush=True)
h0 = H(ids, V); h1f = None
print("   fitted on the same data (OPTIMISTIC, the model's own cost is not paid): order-0 %5.2f bits = %5.2f%%" % (h0, 100 * h0 / 32), flush=True)
s0 = seq_order0(ids, V)
print("   sequential adaptive, cost of the model included: order-0 %5.2f bits = %5.2f%%" % (s0, 100 * s0 / 32), flush=True)
for bc in (10, 12, 14, 16, 18):
    s1 = seq_order1_hashed(ids, V, bc)
    print("   sequential adaptive order-1, context hashed to %6d buckets: %5.2f bits = %5.2f%%" % (1 << bc, s1, 100 * s1 / 32), flush=True)
ho = heldout_order1(ids, V)
print("   held-out order-1 (counts from the first half, cost on the second): %5.2f bits = %5.2f%%" % (ho, 100 * ho / 32), flush=True)
print("   note: a 32-bit slot per id is how datasets store them; against a 17-bit packing of this vocabulary the shares are %.2fx larger" % (32 / 17.0), flush=True)
print("TOKENS DONE")
