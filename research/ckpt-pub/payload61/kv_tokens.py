"""Round 61, two cheap go/no-go measurements on the CPU.
(1) KV cache: run a real model over a long text, take the key/value cache as the server would hold it (fp16, and bf16),
    and compress it losslessly: ours (fast and compact) vs zstd -19 vs the order-0 floor of the exponent byte. Reported
    per layer group and overall, with encode/decode MB/s on one thread. This decides whether a lossless prefix-cache
    store is worth anything next to the lossy 4-bit KV everybody already uses.
(2) Tokenised training data: token ids of a real corpus as uint16/uint32, as a dataset is stored. ours vs zstd -19 vs
    the order-0 and order-1 entropy of the id stream (the floor for any coder that does not run the model itself).
usage: kv_tokens.py <model> <tokens for the KV test> <MB of ids>"""
import os, sys, time
import numpy as np, torch, zstandard
import mlcodec
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
NTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
IDMB = float(sys.argv[3]) if len(sys.argv) > 3 else 64
torch.set_num_threads(os.cpu_count() or 4)
def tm(f):
    t0 = time.perf_counter(); r = f(); return r, time.perf_counter() - t0
def zst(b, level=19):
    c, te = tm(lambda: zstandard.ZstdCompressor(level=level).compress(b))
    d, td = tm(lambda: zstandard.ZstdDecompressor().decompress(c))
    assert d == b; return len(c), len(b) / te / 1e6, len(b) / td / 1e6
def ours(a, dtype, level):
    c, te = tm(lambda: mlcodec.compress(a, level=level, threads=1))
    d, td = tm(lambda: mlcodec.decompress(c, dtype, a.shape, threads=1))
    d = d.view(torch.int16).numpy() if torch.is_tensor(d) else np.asarray(d)
    raw = a.view(np.int16) if isinstance(a, np.ndarray) else np.asarray(a).view(np.int16)
    assert np.array_equal(np.asarray(d).view(np.uint8).reshape(-1), raw.view(np.uint8).reshape(-1)), "round trip failed"
    n = raw.size * 2; return len(c), n / te / 1e6, n / td / 1e6
def H(sym, k):
    c = np.bincount(np.asarray(sym).reshape(-1), minlength=k).astype(np.float64); p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())
def H1(sym, k):
    s = np.asarray(sym).reshape(-1).astype(np.int64); prev = np.concatenate([[0], s[:-1]])
    # order-1 without a k x k table: group by the previous symbol in blocks
    o = np.argsort(prev, kind="stable"); ss = s[o]; pp = prev[o]
    tot = 0.0; n = s.size; i = 0
    while i < n:
        j = i
        while j < n and pp[j] == pp[i]: j += 1
        tot += (j - i) * H(ss[i:j], k); i = j
    return tot / n
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(MODEL)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4%]")["text"])
ids = np.asarray(tok(text[:int(IDMB * 1e6)])["input_ids"], np.int64)
print("### (1) KV cache of %s over %d tokens, as a server would hold it" % (MODEL, NTOK), flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32); model.eval()
x = torch.tensor(ids[:NTOK])[None]
with torch.no_grad():
    out = model(x, use_cache=True)
kv = out.past_key_values
layers = list(kv) if not hasattr(kv, "to_legacy_cache") else list(kv.to_legacy_cache())
nb = 0; rows = {}
for dt, name in ((torch.float16, "fp16"), (torch.bfloat16, "bf16")):
    tot = {"raw": 0, "ours_fast": 0, "ours_compact": 0, "zstd": 0}; sp = []
    for which in (0, 1):                                            # keys, then values
        parts = [l[which].to(dt).contiguous() for l in layers]
        a = torch.cat([p.reshape(-1) for p in parts])
        raw = a.numel() * 2; tot["raw"] += raw
        arr = mlcodec.as_bf16(a.view(torch.int16).numpy()) if dt == torch.bfloat16 else a.numpy()
        d0 = "bfloat16" if dt == torch.bfloat16 else "float16"
        f = ours(arr, d0, 0); c = ours(arr, d0, 1); z = zst(a.view(torch.int16).numpy().tobytes())
        tot["ours_fast"] += f[0]; tot["ours_compact"] += c[0]; tot["zstd"] += z[0]
        u = a.view(torch.int16).numpy().view(np.uint16); e = (u >> (7 if dt == torch.bfloat16 else 10)) & 0xFF
        print("   %s %-6s %7.1f MB | ours fast %6.2f%% (%4.0f/%4.0f MB/s) | ours compact %6.2f%% (%4.0f/%4.0f) | zstd -19 %6.2f%% (%4.1f/%4.0f) | exponent byte entropy %4.2f bits" % (
            name, "keys" if which == 0 else "values", raw / 1e6, 100 * f[0] / raw, f[1], f[2], 100 * c[0] / raw, c[1], c[2], 100 * z[0] / raw, z[1], z[2], H(e, 256)), flush=True)
    print("   %s TOTAL %7.1f MB | ours fast %.2f%% | ours compact %.2f%% | zstd -19 %.2f%%" % (
        name, tot["raw"] / 1e6, 100 * tot["ours_fast"] / tot["raw"], 100 * tot["ours_compact"] / tot["raw"], 100 * tot["zstd"] / tot["raw"]), flush=True)
del model, out, kv, layers
print("### (2) tokenised training data: %.1f M token ids of WikiText-103" % (ids.size / 1e6), flush=True)
print("   vocabulary %d, so a dataset stores them as uint%d" % (tok.vocab_size, 32 if tok.vocab_size > 65535 else 16), flush=True)
for w, nm in ((np.uint32, "uint32"), (np.uint16, "uint16")):
    if w is np.uint16 and ids.max() > 65535: print("   uint16 not possible for this vocabulary"); continue
    a = ids.astype(w); b = a.tobytes(); raw = len(b)
    z = zst(b); z9 = zst(b, 9)
    fl = ours(a.view(np.float32) if w is np.uint32 else a.view(np.float16), "float32" if w is np.uint32 else "float16", 1)
    h0 = H(ids % (1 << 16), 1 << 16) + (16 if w is np.uint32 else 0) * 0
    print("   %s %6.1f MB | zstd -19 %6.2f%% (%4.1f/%4.0f MB/s) | zstd -9 %6.2f%% | ours (ids read as floats) %6.2f%% | order-0 entropy of the ids %5.2f bits -> %6.2f%% | order-1 %5.2f bits -> %6.2f%%" % (
        nm, raw / 1e6, 100 * z[0] / raw, z[1], z[2], 100 * z9[0] / raw, 100 * fl[0] / raw,
        H(ids, int(ids.max()) + 1), 100 * H(ids, int(ids.max()) + 1) / (8 * a.itemsize),
        H1(ids, int(ids.max()) + 1), 100 * H1(ids, int(ids.max()) + 1) / (8 * a.itemsize)), flush=True)
print("KV TOKENS DONE")
