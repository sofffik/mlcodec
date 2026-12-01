p = "big_scratch.py"; s = open(p, encoding="utf-8").read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, ("count %d, wanted %d:" % (s.count(a), n), a[:80]); s = s.replace(a, b)
# 1. lr schedule (SCHED=cos: cosine from the peak to 10% of it after warm-up) and a label that keeps these runs apart
rep('STAT_STEPS = {100, 1000, 2000, 3900};',
    'SCHED = os.environ.get("SCHED", "const"); TAG = ARM + ("" if SCHED == "const" else "@" + SCHED)   # TAG names the run in every output\n'
    'def lr_at(s):\n'
    '    w = min(1.0, (s + 1) / (5 if SMOKE else 200)); W0 = 5 if SMOKE else 200\n'
    '    if SCHED == "cos" and s >= W0: return 3e-4 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - W0) / max(1, STEPS - W0)))))\n'
    '    return 3e-4 * w\n'
    'STAT_STEPS = {100, 1000, 2000, 3900, 3990};')
rep('    for gp in opt.param_groups: gp["lr"] = 3e-4 * min(1.0, (s + 1) / (5 if SMOKE else 200))\n',
    '    for gp in opt.param_groups: gp["lr"] = lr_at(s)\n')
# 2. statistics: the grid of the arm's own weight format (WB-bit rows, or bf16 per value); also for the bf16 arms
rep('            q = torch.pow(2.0, torch.ceil(torch.log2(mx.clamp_min(1e-30))) - 11); r = ',
    '            q = (torch.pow(2.0, torch.floor(torch.log2(a.view(m.shape).abs().clamp_min(1e-30))) - 7) if ("B" in FL or "S" in FL)\n'
    '                 else torch.pow(2.0, torch.ceil(torch.log2(mx.clamp_min(1e-30))) - (WB - 1))); r = ')
rep('if (s in STAT_STEPS and "W" in FL) else None', 'if (s in STAT_STEPS and any(c in FL for c in "WBS")) else None')
rep('    for k, v in sorted(acc.items()):\n        if k.endswith("_gain")', '    say("   stats step %d lr %.2e" % (s, lr_at(s)))\n    for k, v in sorted(acc.items()):\n        if k.endswith("_gain")')
# 3. the label in checkpoints and records
rep('ck = "/content/ck_%s_%d.pt" % (ARM, SEED)', 'ck = "/content/ck_%s_%d.pt" % (TAG, SEED)')
rep('dict(arm=ARM, seed=SEED, step=s', 'dict(arm=TAG, seed=SEED, step=s')
rep('rec = dict(exp="big_scratch", arm=ARM,', 'rec = dict(exp="big_scratch", arm=TAG, sched=SCHED,')
rep('say("   %s seed %d done: %s | peak %.1f GB | %.0f s" % (ARM,', 'say("   %s seed %d done: %s | peak %.1f GB | %.0f s" % (TAG,')
open(p, "w", encoding="utf-8").write(s); print("patched")
