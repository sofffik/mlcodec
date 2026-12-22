"""The same question inside a real engine (vLLM, one card). Each mode runs in its own process.

  python vllm_run.py export  DIR MODEL OUT.safetensors          worker layout of one fine-tune
  python vllm_run.py versions|upload BASE OUT.jsonl a=A.safetensors b=B.safetensors ...
  python vllm_run.py sleep OUT.jsonl a=DIR b=DIR                two engines, vLLM sleep mode level 1
  python vllm_run.py lora BASE OUT.jsonl a=ADAPTER b=ADAPTER    vLLM's own multi-LoRA, mixed in one batch
  python vllm_run.py plain MODEL OUT.jsonl                      one engine that never switches
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0."""
import hashlib, json, os, random, sys, time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import numpy as np
import torch

BATCH, PROMPT = 32, 128
PLAN = [(1, 40), (16, 20), (64, 10)]                  # new tokens, batches; every batch is for another version


def engine(model, share, **kw):
    from vllm import LLM
    return LLM(model, dtype="bfloat16", gpu_memory_utilization=share, max_model_len=512, enforce_eager=True,
               enable_prefix_caching=False, disable_log_stats=True, distributed_executor_backend="uni", seed=0, **kw)


def params(new):
    from vllm import SamplingParams
    return SamplingParams(temperature=0, max_tokens=new, min_tokens=new, ignore_eos=True, detokenize=False)


def prompts(vocab, seed):
    r = random.Random(seed)
    return [{"prompt_token_ids": [r.randrange(100, vocab - 100) for _ in range(PROMPT)]} for _ in range(BATCH)]


def pct(x): return {"p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "n": len(x)}


def used():
    free, total = torch.cuda.mem_get_info()
    return total - free


def stream(emit, mode, names, vocab, switch, generate, note=None):
    """switch(name) must leave the card idle, so that its time is the whole pause."""
    batches = [prompts(vocab, s) for s in range(4)]
    for n in names + names:
        switch(n); generate(n, batches[0], params(4))
    for new, count in PLAN:
        pause, said, t0 = [], {}, time.perf_counter()
        for i in range(count):
            name = names[i % len(names)]
            t = time.perf_counter(); switch(name); pause.append((time.perf_counter() - t) * 1e3)
            out = generate(name, batches[i % 4], params(new))
            said.setdefault("%s/%d" % (name, i % 4), [list(o.outputs[0].token_ids) for o in out])
        total = time.perf_counter() - t0
        emit(kind="vllm_serve", mode=mode, new_tokens=new, batches=count, batch=BATCH, prompt=PROMPT,
             tokens_per_s=BATCH * new * count / total, switch_ms=pct(pause), vram_used=used(), note=note,
             answers=hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()[:16] if new == 64 else None)


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "export":
        from mlcodec_vllm import export_worker_weights
        return export_worker_weights(engine(args[0], .5), args[1])
    out = args[0] if mode == "sleep" else args[1]
    f = open(out, "a", buffering=1)

    def emit(**r):
        r = {"card": torch.cuda.get_device_name(), **r}
        f.write(json.dumps(r) + "\n"); print("RESULT " + json.dumps(r), flush=True)

    pairs = [a.split("=", 1) for a in args if "=" in a]
    names = [k for k, _ in pairs]
    idle = lambda: torch.cuda.synchronize()
    if mode == "plain":
        llm = engine(args[0], .45)
        stream(emit, mode, ["only"], llm.llm_engine.vllm_config.model_config.hf_config.vocab_size, lambda n: None,
               lambda n, p, s: llm.generate(p, s, use_tqdm=False))
    elif mode in ("versions", "upload"):
        from mlcodec_vllm import OfflineVersions
        from safetensors import safe_open
        llm = engine(args[0], .45)
        vocab = llm.llm_engine.vllm_config.model_config.hf_config.vocab_size
        before = torch.cuda.memory_allocated()
        w = OfflineVersions(llm)
        store = w._store
        if mode == "versions":
            t = time.perf_counter()
            info = {n: w.add(n, p) for n, p in pairs}
            emit(kind="vllm_packed", info=info, seconds=time.perf_counter() - t, model_bytes=2 * store.n,
                 added_bytes=torch.cuda.memory_allocated() - before)

            def switch(n):
                with torch.inference_mode(): store.use(n)
                idle()
            stream(emit, mode, names, vocab, switch, lambda n, p, s: w.generate(n, p, s))
            for n in names: w.generate(n, prompts(vocab, 0), params(1), verify=True)
            emit(kind="vllm_verified", versions=names)
        else:
            ref = {}
            for n, p in pairs:
                ref[n] = torch.empty(store.n, dtype=torch.int16, pin_memory=True)
                with safe_open(p, "pt") as h:
                    for k, q, a, m in store._layout: ref[n][a:a + m] = h.get_tensor(k).reshape(-1).view(torch.int16)

            def switch(n):
                with torch.inference_mode(): store.flat.copy_(ref[n], non_blocking=True)
                idle()
            stream(emit, mode, names, vocab, switch, lambda n, p, s: llm.generate(p, s, use_tqdm=False))
    elif mode == "sleep":
        llms, live = {}, [None]
        for n, p in pairs:
            llms[n] = engine(p, .45, enable_sleep_mode=True)
            llms[n].sleep(level=1)
        vocab = llms[names[0]].llm_engine.vllm_config.model_config.hf_config.vocab_size

        def switch(n):
            if live[0] == n: return
            if live[0]: llms[live[0]].sleep(level=1)
            llms[n].wake_up(); idle(); live[0] = n
        stream(emit, mode, names, vocab, switch, lambda n, p, s: llms[n].generate(p, s, use_tqdm=False))
    elif mode == "lora":
        from vllm.lora.request import LoRARequest
        llm = engine(args[0], .45, enable_lora=True, max_loras=len(names), max_lora_rank=64)
        vocab = llm.llm_engine.vllm_config.model_config.hf_config.vocab_size
        req = {n: LoRARequest(n, i + 1, p) for i, (n, p) in enumerate(pairs)}
        stream(emit, mode, names, vocab, lambda n: None,
               lambda n, p, s: llm.generate(p, s, use_tqdm=False, lora_request=req[n]))
        mixed = [req[names[i % len(names)]] for i in range(BATCH)]
        stream(emit, "lora_mixed", ["all"], vocab, lambda n: None,
               lambda n, p, s: llm.generate(p, s, use_tqdm=False, lora_request=mixed), "every batch mixes all adapters")


if __name__ == "__main__":
    main()
