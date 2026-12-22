"""GPU comparison: switch time, VRAM, first token, tokens/s and exactness for real fine-tunes.

  python benchmarks/gpu/run.py --family smol360 --out l4_smol360.jsonl
  python benchmarks/gpu/run.py --family synthetic --out smoke.jsonl      # no downloads, no generation

One JSON line per result, flushed at once. Sizes are bytes. Times are milliseconds, taken with the CUDA
queue drained before and after. "vram_extra" is what a method keeps on the card beside one set of weights.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0."""
import argparse, gc, json, os, sys, tempfile, time, traceback
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE))]
import mlcodec_versions as mv
import methods as M

FAMILIES = {
    "smol360": ("HuggingFaceTB/SmolLM2-360M@f8027fd0eaeea54caa13c31d31b9fdc459c38b49", {
        "light_lr1e-5": "trantam31/smollm2-360m-e2-pilot-lr1e-5@21508b0fe1cd367f5b233303264255f95a77163b",
        "light_lr5e-5": "trantam31/smollm2-360m-e2-pilot-lr5e-5@160a3374df471ae9cff7e0d95757afa8c0a07ee3",
        "light_lr1e-4": "trantam31/smollm2-360m-e2-pilot-lr1e-4@e60657fbce418d86ffd69921e40d5da7b9eda623",
        "sft": "ShadyAdham0/smol-sft-test",
        "wikisql": "adiitya0929/SmolLM2-360M-WikiSQL-baseline@878588b118841ee118957c27d98b78572b732670",
        "instruct": "HuggingFaceTB/SmolLM2-360M-Instruct"}),
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B@8faed761d4", {
        "ultrachat": "AIR-hl/Qwen2.5-1.5B-ultrachat200k@74a3d1159cc2245cd45040e8ee86b5dbcac84e91",
        "qfin": "pfnet/Qwen2.5-1.5B-pfn-qfin@ee0e12a5f3bae9011b3ffad6840bcf1a0a7f4e6c",
        "instruct": "Qwen/Qwen2.5-1.5B-Instruct",
        "coder_unrelated": "Qwen/Qwen2.5-Coder-1.5B"}),
}
FAMILIES["smol_smoke"] = (FAMILIES["smol360"][0], {k: FAMILIES["smol360"][1][k] for k in ("light_lr1e-5", "instruct")})


def fetch(spec):
    from huggingface_hub import snapshot_download, HfApi
    repo, _, rev = spec.partition("@")
    sha = HfApi().model_info(repo, revision=rev if len(rev) == 40 else None).sha
    path = snapshot_download(repo, revision=sha, allow_patterns=["*.json", "model*.safetensors"],
                             ignore_patterns=["*/*"])
    return path, repo + "@" + sha


def load(args, emit):
    if args.family == "synthetic":
        torch.manual_seed(0)
        model = torch.nn.Sequential(*[torch.nn.Linear(2048, 2048, bias=False) for _ in range(8)]).to(torch.bfloat16)
        model = model.cuda().eval()
        base = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
        out = {}
        for name, share in (("light", .1), ("heavy", .9)):
            out[name] = {k: torch.where(torch.rand(t.shape) < share, t * 1.01, t).to(t.dtype) for k, t in base.items()}
        out["unrelated"] = {k: torch.randn(t.shape).mul(.02).to(t.dtype) for k, t in base.items()}
        return model, out, None
    from transformers import AutoModelForCausalLM
    base, tunes = FAMILIES[args.family]
    path, sha = fetch(base)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    used = {"base": sha}
    sources = {}
    for name, spec in tunes.items():
        sources[name], used[name] = fetch(spec)
    emit(kind="checkpoints", **used)
    return model, sources, model.config.vocab_size


def reference(store, source):
    """The fine-tune in the store's parameter order, as int16 bits in pinned RAM."""
    get = mv._open_source(source)
    ref = torch.empty(store.n, dtype=torch.int16, pin_memory=True)
    for key, p, a, n in store._layout:
        t = get[key]()
        if t.shape != p.shape: raise ValueError("%s has shape %s, expected %s" % (key, t.shape, p.shape))
        ref[a:a + n] = t.to(p.dtype).reshape(-1).view(torch.int16)
    return ref


def drain(): torch.cuda.synchronize()


def used():                                           # everything on the card, nvCOMP's own pool included
    free, total = torch.cuda.mem_get_info()
    return total - free


def pct(x): return {"p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "n": len(x)}


def clean():
    gc.collect(); drain(); torch.cuda.empty_cache()


def restore(ctx):
    """Put the exact base back whatever the last method did."""
    for _, p, a, n in ctx.store._layout: p.data = ctx.store.flat[a:a + n].view(p.dtype).view(p.shape)
    ctx.store.flat.copy_(ctx.base); ctx.store.current = None; ctx.store._invalid = False
    clean()


def micro(cls, ctx, args, emit):
    m = cls(ctx)
    clean(); a0, u0 = torch.cuda.memory_allocated(), used()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); m.setup(); drain()
    setup_s = time.perf_counter() - t
    clean(); torch.cuda.reset_peak_memory_stats()
    times = {n: [] for n in ctx.names}
    rebuilt = {}
    kept = [torch.cuda.memory_allocated() - a0]
    peak_used, cold, seen = 0, [], ctx.names[0]
    # Visit every ordered pair once. Triton compiles a kernel for each new pair of code widths here.
    for a in ctx.names:
        for b in ctx.names:
            for name in (a, b):
                if name == seen or a == b: continue
                if m.uses_hint: m.hint(name); drain()
                drain(); t = time.perf_counter(); m.switch(name); drain(); seen = name
                cold.append((time.perf_counter() - t) * 1e3)
    for i, name in enumerate(M.walk(ctx.names, args.warmup + args.switches, 1, seen)):
        if m.uses_hint: m.hint(name); drain()          # best case: the next version was known early enough
        drain(); t = time.perf_counter(); m.switch(name); drain()
        ms = (time.perf_counter() - t) * 1e3
        if i >= args.warmup: times[name].append(ms)
        kept.append(torch.cuda.memory_allocated() - a0)
        peak_used = max(peak_used, used() - u0)
    peak = torch.cuda.max_memory_allocated() - a0
    for name in ctx.names:
        m.switch(name); drain(); rebuilt[name] = m.exact(name)
    every = [x for v in times.values() for x in v]
    emit(kind="switch", method=m.name, ms=pct(every), per_version={k: pct(v) for k, v in times.items() if v},
         vram_extra=max(kept) - m.credit, vram_peak_extra=peak - m.credit, vram_used_extra=peak_used - m.credit, setup_s=setup_s,
         first_pass={"total_ms": sum(cold), "max_ms": max(cold), "n": len(cold)},
         exact=rebuilt, sizes=getattr(m, "sizes", None), pack_s=getattr(m, "pack_s", None), lru_slots=ctx.lru_slots if m.name == "resident_lru" else None)
    if m.name == "xor_delta_sparse":
        emit(kind="sizes", method=m.name, bytes={n: sum(t.nbytes for t in d) for n, d in m.d.items()})
    if m.name == "bitmap_delta":
        emit(kind="sizes", method=m.name, bytes={n: ctx.store.versions[n]["size"] for n in ctx.names})
    m.close(); del m; restore(ctx)
    if not all(rebuilt.values()): raise AssertionError("bits differ: %s %s" % (cls.name, rebuilt))


@torch.inference_mode()
def answer(model, ids, new):
    """Greedy batch with a fresh cache. Returns the tokens and the time the first ones reached the host."""
    out = model(input_ids=ids, use_cache=new > 1, logits_to_keep=1)
    tok = out.logits[:, -1].argmax(-1, keepdim=True)
    tok.cpu(); first = time.perf_counter()
    got = [tok]
    for _ in range(new - 1):
        out = model(input_ids=tok, past_key_values=out.past_key_values, use_cache=True)
        tok = out.logits[:, -1].argmax(-1, keepdim=True)
        got.append(tok)
    return torch.cat(got, 1).cpu(), first


def serve(cls, ctx, prompts, order, new, want):
    """Batches arrive in a known order. The queue is visible, so prefetching methods see the next version."""
    clean(); ctx.idle = torch.cuda.memory_allocated()
    m = cls(ctx); m.setup(); clean()
    for name in ctx.names: m.switch(name); answer(ctx.model, prompts[0], 2)
    drain(); torch.cuda.reset_peak_memory_stats(); misses = getattr(m, "misses", 0)
    first, start, live, same = [], time.perf_counter(), ctx.names[-1], True
    for i, name in enumerate(order):
        t = time.perf_counter()
        if name != live: m.switch(name); live = name
        later = next((x for x in order[i + 1:] if x != name), None)
        if m.uses_hint and later: m.hint(later)
        got, at = answer(ctx.model, prompts[i % len(prompts)], new)
        first.append((at - t) * 1e3)
        if want is not None: same &= torch.equal(got, want[i])
        else: ctx.answers.append(got)
    drain(); total = time.perf_counter() - start
    copies = ctx.model_bytes
    r = dict(vram_peak_extra=torch.cuda.max_memory_allocated() - ctx.idle - m.credit, copy_bytes=copies,
             tokens_per_s=len(order) * prompts[0].shape[0] * new / total, ttft_ms=pct(first), total_s=total,
             same_tokens_as_resident=same, vram_peak=torch.cuda.max_memory_allocated())
    if hasattr(m, "misses"): r["misses"] = m.misses - misses
    m.close(); del m; restore(ctx)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", required=True, choices=list(FAMILIES) + ["synthetic"])
    p.add_argument("--out", required=True)
    p.add_argument("--switches", type=int, default=60)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--many", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--plan", default="1x1x48,16x1x24,16x4x24,64x1x8", help="new tokens x batches per version x batches")
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    f = open(args.out, "a", buffering=1)

    def emit(**r):
        r = {"family": args.family, "card": torch.cuda.get_device_name(), **r}
        f.write(json.dumps(r) + "\n"); print(json.dumps(r), flush=True)

    emit(kind="env", torch=torch.__version__, native=mv._native is not None, triton=bool(mv._kernels()),
         vram=torch.cuda.mem_get_info()[1], args=vars(args))
    model, sources, vocab = load(args, emit)
    store = mv.VersionStore(model)
    store.cache_bytes = 1 << 60                        # keep host arrays only while packing; methods stage them
    ctx = SimpleNamespace(store=store, model=model, names=list(sources), refs={}, lru_slots=2,
                          work=tempfile.mkdtemp(), model_bytes=2 * store.n)
    ctx.base = store.flat.detach().cpu().pin_memory()
    copy_bytes = 2 * store.n
    for name, src in sources.items():
        ctx.refs[name] = reference(store, src)
        t = time.perf_counter(); info = store.add(name, src, verify=False)
        emit(kind="packed", version=name, pack_s=time.perf_counter() - t, copy_bytes=copy_bytes, **info)
        store._release(store.versions[name])
    store.cache_bytes = None
    clean()
    # Give the LRU baseline at least the card memory that the packed versions take, scratch included.
    extra = store.memory_bytes() + 2 * max(r["top"].nbytes + sum(2 * k for _, k, _, _ in r["levels"][1:])
                                           for r in store.versions.values())
    ctx.lru_slots = min(len(ctx.names), 1 + max(1, -(-extra // copy_bytes)))
    emit(kind="budget", versions_extra=extra, lru_slots=ctx.lru_slots)

    wanted = [c for c in M.MEMORY if not args.only or c.name in args.only]
    for cls in wanted:
        try:
            micro(cls, ctx, args, emit)
        except AssertionError: raise
        except Exception as e:
            emit(kind="failed", method=cls.name, error="%s: %s" % (type(e).__name__, str(e)[:300]))
            print("\n".join("  | " + x for x in traceback.format_exc().splitlines()[-4:]).replace("Traceback", "trace"))
            restore(ctx)

    for cls in (M.Versions, M.VersionsHost):
        m = cls(ctx); m.setup()
        order = M.walk(ctx.names, args.many, 7)          # a different order from the timed one
        for name in order: m.switch(name)
        drain(); last = m.exact(order[-1])
        every = {}
        for name in ctx.names: m.switch(name); drain(); every[name] = m.exact(name)
        base = None
        if cls is M.Versions: store.use(None); ctx.refs[None] = ctx.base; base = m.exact(None)
        emit(kind="many", method=cls.name, switches=args.many, last_exact=last, every_exact=every, base_exact=base)
        m.close(); del m; restore(ctx)
        assert last and all(every.values()) and base is not False

    if vocab:
        broken = set()
        g = torch.Generator().manual_seed(3)
        prompts = [torch.randint(vocab, (args.batch, args.prompt), generator=g).cuda() for _ in range(4)]
        for spec in args.plan.split(","):
            new, run, count = map(int, spec.split("x"))
            order = [n for n in M.walk(ctx.names, count // run, 11) for _ in range(run)]
            ctx.answers, want = [], None
            for r in range(args.rounds):
                for cls in (M.SERVING if r % 2 == 0 else [M.Resident] + M.SERVING[:0:-1]):
                    try:
                        got = serve(cls, ctx, prompts, order, new, want)
                    except Exception as e:
                        if cls.name in broken: continue
                        broken.add(cls.name); restore(ctx)
                        emit(kind="failed", method=cls.name, plan=spec, error="%s: %s" % (type(e).__name__, str(e)[:300]))
                        continue
                    if want is None: want = ctx.answers
                    emit(kind="serve", method=cls.name, new_tokens=new, batches_per_version=run, batches=count,
                         batch=args.batch, prompt=args.prompt, round=r, **got)
    emit(kind="done")


if __name__ == "__main__":
    main()
