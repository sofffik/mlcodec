p = "C:/tmp/ckpt-pub/colab/gpu_card2.py"; s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)
rep('''    t0 = time.time(); ver, kinds, paths = load(repo); n_all = sum(b.size for b in base.values())
    segs = []; dparts = []; pos = 0; same_vals = 0; target = []; c0b = c1b = 0; tdec = 0.0; okc = True
    for k, b in base.items():
        v = ver.get(k)
        if v is not None and v.size == b.size:
            target.append(v)
            if v.tobytes() == b.tobytes(): same_vals += b.size
            else:
                segs.append((pos, pos + b.size)); dparts.append((ordn(v).astype(np.int32) - ordn(b).astype(np.int32)).astype(np.int16))
''', '''    t0 = time.time(); ver, kinds, paths = load(repo); n_all = sum(b.size for b in base.values())
    segs = []; dparts = []; pos = 0; same_vals = 0; target = []; c0b = c1b = 0; tdec = 0.0; okc = True
    tot = np.zeros(5, np.int64); oncard = 0                    # counts over the WHOLE model; the card test uses the tensors that fit (ONCARD)
    for k, b in base.items():
        v = ver.get(k)
        if v is not None and v.size == b.size:
            if k in ONCARD: target.append(v)
            if v.tobytes() == b.tobytes(): same_vals += b.size
            else:
                dd = (ordn(v).astype(np.int32) - ordn(b).astype(np.int32)).astype(np.int16)
                tot += (dd.size, int((dd != 0).sum()), int(far_of(dd, 2).sum()), int(far_of(dd, 4).sum()), int(far_of(dd, 8).sum()))
                if k in ONCARD: segs.append((pos, pos + b.size)); dparts.append(dd); oncard += b.size
                del dd
''')
rep('''        else: target.append(b)
        pos += b.size
''', '''        elif k in ONCARD: target.append(b)
        if k in ONCARD: pos += b.size
''')
rep('''    if dparts:
        d = np.concatenate(dparts); del dparts; n = d.size
        counts = (n, int((d != 0).sum()), int(far_of(d, 2).sum()), int(far_of(d, 4).sum()), int(far_of(d, 8).sum()))
        cands = {ws: cost(counts, ws) for ws in LADDERS}; ws = min(cands, key=cands.get); full = (n_all + new_vals) * 2.0
''', '''    if tot[0]:
        counts = tuple(int(x) for x in tot); n = counts[0]
        cands = {ws: cost(counts, ws) for ws in LADDERS}; ws = min(cands, key=cands.get); full = (n_all + new_vals) * 2.0
''')
rep('''        lv = pack(d, ws); del d; nbytes = sum(s.nbytes for _, s, _ in lv); share = (nbytes + new_vals * 2.0) / full
''', '''        nbytes = cands[ws]; share = (nbytes + new_vals * 2.0) / full
        part = "" if len(ONCARD) == len(base) else " [card test on the first %.0f%% of the values, the part that fits; switch times scaled to the whole model]" % (100.0 * len_on / n_all)
        if not dparts:
            say("      ladder %s = %.1f%% of a full copy (%.0f MB); no changed tensor in the part on the card" % ("-".join(map(str, ws)), 100 * share, nbytes / 1e6)); return share
        d = np.concatenate(dparts); del dparts; lv = pack(d, ws); del d; scale = n / max(1, oncard)
''')
rep('''        ok1 = same_on_card(gb, target); apply(gb, segs, glv, -1); ok2 = same_on_card(gb, list(base.values()))''',
    '''        ok1 = same_on_card(gb, target); apply(gb, segs, glv, -1); ok2 = same_on_card(gb, [b for k, b in base.items() if k in ONCARD])''')
rep('''        say("      on the card: ladder %s = %.1f%% of a full copy (%.0f MB); version exact: %s, base restored: %s; working memory on the card during a switch %.0f MB" % ("-".join(map(str, ws)), 100 * share, nbytes / 1e6, ok1, ok2, work / 1e6))''',
    '''        tin = [t * scale for t in tin]; tout = [t * scale for t in tout]
        say("      on the card: ladder %s = %.1f%% of a full copy (%.0f MB); version exact: %s, base restored: %s; working memory on the card during a switch %.0f MB%s" % ("-".join(map(str, ws)), 100 * share, nbytes / 1e6, ok1, ok2, work / 1e6, part))''')
rep('''    base, kinds, _ = load(base_repo); n_all = sum(b.size for b in base.values()); gb = torch.empty(n_all, dtype=torch.int16, device=dev); pos = 0
    for b in base.values():
''', '''    base, kinds, _ = load(base_repo); n_all = sum(b.size for b in base.values())
    budget = float(os.environ.get("CARD_BASE_GB", tot_gb * 0.45)) * 1e9; acc = 0; ONCARD = set()
    for k, b in base.items():                                  # the base tensors that stay on the card: a prefix that leaves room for a version and the work
        if acc + b.size * 2 > budget: break
        ONCARD.add(k); acc += b.size * 2
    len_on = acc // 2; gb = torch.empty(len_on, dtype=torch.int16, device=dev); pos = 0
    for k, b in base.items():
        if k not in ONCARD: continue
''')
rep('''%.2f GB as bfloat16, %d tensors ########" % (base_repo, kinds, n_all / 1e6, n_all * 2 / 1e9, len(base)))''',
    '''%.2f GB as bfloat16, %d tensors; on the card %.2f GB (%d tensors) ########" % (base_repo, kinds, n_all / 1e6, n_all * 2 / 1e9, len(base), len_on * 2 / 1e9, len(ONCARD)))''')
rep("piece = min(n_all, 1 << 29)", "piece = min(len_on, 1 << 29)")
rep("up = min(tup) * n_all / piece", "up = min(tup) * n_all / piece")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
