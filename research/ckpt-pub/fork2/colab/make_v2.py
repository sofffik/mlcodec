s = open("C:/tmp/ckpt-pub/fork2/colab/lossy_gpu.py", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep('BITS = {"exact": "32+64", "T16": "16+0", "T12": "12+0", "D": "32+13"}',
    'BITS = {"exact": "32+64", "T16": "16+0", "T12": "12+0", "D": "32+13", "W16": "16+64", "M0": "32+32", "VF": "32+32", "T16m8": "16+8", "M8": "32+40"}')
rep('b1 = cfg["b1"] if variant == "exact" else 0.0', 'b1 = 0.0 if variant in ("T16", "T12", "D", "M0") else cfg["b1"]')
rep('''            if variant in ("T16", "T12"):
                for p in ps: row_fixed(p.data, 16 if variant == "T16" else 12, gr)
            for st in opt.state.values():
                v = st["exp_avg_sq"]
                if variant in ("T16", "T12") and v.dim() == 2: v.copy_(factored(v))
                elif variant == "D": cut_bits(v, 4, gr)''',
'''            if variant in ("T16", "T12", "W16", "T16m8"):
                for p in ps: row_fixed(p.data, 12 if variant == "T12" else 16, gr)
            for st in opt.state.values():
                v = st["exp_avg_sq"]
                if variant in ("T16", "T12", "VF", "T16m8") and v.dim() == 2: v.copy_(factored(v))
                elif variant == "D": cut_bits(v, 4, gr)
                if variant in ("T16m8", "M8"): cut_bits(st["exp_avg"], 8, gr)''')
rep('variants = ["exact", "T16", "T12", "D"]; seeds = [11, 12]', 'variants = os.environ.get("VARIANTS", "exact,T16,T12,D").split(","); seeds = [11, 12]')
rep('for i, kind in enumerate(("scratch", "finetune")):', 'for i, kind in enumerate(os.environ.get("EXPS", "scratch,finetune").split(",")):')
rep('"summary_%s.txt" % kind', '"summary_%s%s.txt" % (kind, os.environ.get("TAG", ""))')
rep('            with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f:', '            rec["tag"] = os.environ.get("TAG", "")\n            with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f:')
open("C:/tmp/ckpt-pub/fork2/colab/lossy_gpu2.py", "w", encoding="utf-8", newline="\n").write(s)
print("written")
