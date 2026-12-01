p = "big_scratch.py"; s = open(p, encoding="utf-8").read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, ("count %d, wanted %d:" % (s.count(a), n), a[:80]); s = s.replace(a, b)
# micro-batches: the same 8 x 512 batch, split into ACC backward passes on cards under 30 GB (gradients summed, loss / ACC)
rep('    loss = model(x, labels=x).loss; loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0)\n',
    '    for xc in x.chunk(ACC): (model(xc, labels=xc).loss / ACC).backward()\n'
    '    torch.nn.utils.clip_grad_norm_(ps, 1.0)\n')
rep('SCHED = os.environ.get("SCHED", "const");',
    'GPU = torch.cuda.get_device_name(0); GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2 ** 30\n'
    'ACC = int(os.environ.get("ACC", "2" if GPU_GB < 30 else "1"))   # micro-batches per step (same tokens per step)\n'
    'SCHED = os.environ.get("SCHED", "const");')
# the w0+d statistics need a 4 GB copy of the initial weights; NO_W0D=1 skips it
rep('W_INIT = [p.detach().clone() for p in ps] if "W" in FL else None',
    'W_INIT = [p.detach().clone() for p in ps] if ("W" in FL and not os.environ.get("NO_W0D")) else None')
# the card in every record, so runs from different cards are never compared by mistake
rep('dict(arm=TAG, seed=SEED, step=s, held_out=h, t=round(time.time() - t0))', 'dict(arm=TAG, seed=SEED, step=s, held_out=h, t=round(time.time() - t0), gpu=GPU, acc=ACC)')
rep('rec = dict(exp="big_scratch", arm=TAG, sched=SCHED,', 'rec = dict(exp="big_scratch", arm=TAG, sched=SCHED, gpu=GPU, acc=ACC,')
open(p, "w", encoding="utf-8").write(s); print("patched")
