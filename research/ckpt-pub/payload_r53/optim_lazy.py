"""Part D of the Adam experiment: how much of the optimizer state does a training step leave untouched?
For an untouched value the second moment after K steps is exactly the stored one times beta2, K times, in float32 -
so it need not be stored again or even updated: value at the last change + the step of that change is enough.
Appended to test_optim2.py by exec."""
print("\nD. optimizer state that training did not touch (second moment equals the exact replay of K zero-gradient steps)")
names = [n for n, p in model.named_parameters() if p.requires_grad]
def group(n):
    if SMOKE: return "input embedding" if n.startswith("e.") else "other tensors"
    return "input embedding" if "embed_in" in n else "output embedding" if "embed_out" in n else "other tensors"
def replay(x, K):
    o = x.copy(); c = np.float32(B2)
    for _ in range(K): o *= c
    return o
sizes = {}
for i, n in enumerate(names): sizes[group(n)] = sizes.get(group(n), 0) + params[i].numel()
total = sum(sizes.values())
print("   parameters: " + ", ".join("%s %.1f M (%.0f%%)" % (k, s / 1e6, 100.0 * s / total) for k, s in sizes.items()))
for K in (1, 10, 100):
    a_st, b_st = S[base + K]["optimizer"]["state"], S[base]["optimizer"]["state"]
    cnt = {k: [0, 0, 0] for k in sizes}                                        # untouched, of which zero, total
    for i in sorted(a_st):
        cur = a_st[i]["exp_avg_sq"].numpy().ravel(); old = b_st[i]["exp_avg_sq"].numpy().ravel()
        same = replay(old, K).view(np.uint32) == cur.view(np.uint32)
        c = cnt[group(names[i])]; c[0] += int(same.sum()); c[1] += int((same & (cur.view(np.uint32) == 0)).sum()); c[2] += cur.size
    allu = sum(c[0] for c in cnt.values())
    print("   over %3d step(s): untouched %5.1f%% of the whole state   | " % (K, 100.0 * allu / total) +
          "   ".join("%s %.1f%% (never touched at all %.1f%%)" % (k, 100.0 * c[0] / c[2], 100.0 * c[1] / c[2]) for k, c in cnt.items()), flush=True)
print("   a value that is untouched needs no update and no storage beyond its value at the last change and the step number")
