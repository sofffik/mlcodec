"""lossy_gpu6.py = lossy_gpu5.py + Sofi's 'compress the information inside the kernel' check, accuracy side:
  T16mx / T12mx   16- / 12-bit row weights (random rounding) + row x column second moments + EXACT float32 first
                  moments (the storage of m could then be lossless-compressed; accuracy does not depend on it)
and, with DUMP_M=file and DUMP_VARIANT=name, the first moments (float32) of that variant after training are saved, so
their lossless size can be measured with our codec."""
s = open("C:/tmp/ckpt-pub/fork2/colab/lossy_gpu5.py", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
rep('"mom400": "32+64 then 32+32"}', '"mom400": "32+64 then 32+32", "T16mx": "16+32 (m lossless-compressible)", "T12mx": "12+32 (m lossless-compressible)"}')
rep('if variant in ("T16", "T12", "W16", "T16m8", "T12m8", "T12mom200", "T12mom400"):', 'if variant in ("T16", "T12", "W16", "T16m8", "T12m8", "T12mom200", "T12mom400", "T16mx", "T12mx"):')
rep('row_fixed(p.data, 12 if variant in ("T12", "T12m8", "T12mom200", "T12mom400") else 16, gr)', 'row_fixed(p.data, 12 if variant in ("T12", "T12m8", "T12mom200", "T12mom400", "T12mx") else 16, gr)')
rep('if variant in ("T16", "T12", "VF", "T16m8", "T12m8", "T12mom200", "T12mom400") and v.dim() == 2: v.copy_(factored(v))', 'if variant in ("T16", "T12", "VF", "T16m8", "T12m8", "T12mom200", "T12mom400", "T16mx", "T12mx") and v.dim() == 2: v.copy_(factored(v))')
rep("    return out, tl\n", '''    if os.environ.get("DUMP_M") and variant == os.environ.get("DUMP_VARIANT") and not os.path.exists(os.environ["DUMP_M"]):
        ms = [st["exp_avg"].detach().float().reshape(-1).cpu().numpy() for st in opt.state.values()]
        np.save(os.environ["DUMP_M"], np.concatenate(ms).astype(np.float32)); say("   first moments of %s saved to %s" % (variant, os.environ["DUMP_M"]))
    return out, tl
''')
open("C:/tmp/ckpt-pub/fork2/colab/lossy_gpu6.py", "w", encoding="utf-8", newline="\n").write(s)
print("written")
