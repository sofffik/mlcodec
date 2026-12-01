p = "big_scratch.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, ("not unique / not found", a[:70]); s = s.replace(a, b)
rep('    cfg = AutoConfig.from_pretrained("EleutherAI/pythia-1b")',
    '    CFG = os.environ.get("CFG", "EleutherAI/pythia-1b"); cfg = AutoConfig.from_pretrained(CFG)   # CFG: architecture, e.g. EleutherAI/pythia-410m')
rep('TAG = ARM + ("" if SCHED == "const" else "@" + SCHED)',
    'TAG = ARM + ("" if SCHED == "const" else "@" + SCHED) + ("" if SMOKE or CFG.endswith("pythia-1b") else "@" + CFG.split("-")[-1])')
old = 'else: say("\\n==== %s seed %d: Pythia-1b architecture, %.0f M weights, %d x %d tokens, %d steps | %s" % (ARM, SEED, n / 1e6, NB, L, STEPS, torch.cuda.get_device_name(0)))'
new = 'else: say("\\n==== %s seed %d: %s architecture, %.0f M weights, %d x %d tokens, %d steps, %d micro-batches | %s" % (TAG, SEED, "tiny" if SMOKE else CFG, n / 1e6, NB, L, STEPS, ACC, GPU))'
rep(old, new)
if "CFG = os.environ" in s and "    cfg = AutoConfig.from_pretrained(\"EleutherAI/pythia-70m\")" in s:
    # SMOKE path defines cfg itself; CFG must exist there too for the TAG line
    rep('    cfg = AutoConfig.from_pretrained("EleutherAI/pythia-70m");', '    CFG = "tiny"; cfg = AutoConfig.from_pretrained("EleutherAI/pythia-70m");')
open(p, "w", encoding="utf-8").write(s); print("patched")
