"""LoRA fine-tunes: PEFT adapters kept as adapters, against the same adapters merged into Versions.

  python benchmarks/gpu/lora.py --family smol360 --out l4_lora.jsonl
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0."""
import argparse, gc, json, os, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE))]
from run import FAMILIES, answer, drain, fetch, pct

ADAPTERS = {"smol360": {"alpaca_r16_all": "Nayil97/smollm2-360m-alpaca-lora",
                        "reasoning_r16_qv": "amiguel/SmolLM2-360M-concise-reasoning-lora"},
            "qwen1.5b": {"sft_r64_attn": "Khaledsaad1/sft-Qwen2.5-1.5B-547",
                         "kd_r64_attn": "Khaledsaad1/Qwen2.5-kd-v2-checkpoint-r64-200"}}


def adapter(repo):
    from huggingface_hub import snapshot_download, HfApi
    sha = HfApi().model_info(repo).sha
    return snapshot_download(repo, revision=sha, allow_patterns=["adapter_config.json", "adapter_model.safetensors"]), repo + "@" + sha


@torch.inference_mode()
def speed(model, prompts, new=64):
    answer(model, prompts[0], 8); drain()
    t = time.perf_counter()
    got = [answer(model, p, new)[0] for p in prompts]
    return prompts[0].shape[0] * new * len(prompts) / (time.perf_counter() - t), got


def switching(use, names, n=60):
    x = []
    for i in range(n + 6):
        drain(); t = time.perf_counter(); use(names[i % len(names)]); drain()
        if i >= 6: x.append((time.perf_counter() - t) * 1e3)
    return pct(x)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--family", required=True); p.add_argument("--out", required=True)
    args = p.parse_args(); f = open(args.out, "a", buffering=1)

    def emit(**r):
        r = {"family": args.family, "card": torch.cuda.get_device_name(), **r}
        f.write(json.dumps(r) + "\n"); print(json.dumps(r), flush=True)

    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    from mlcodec_lora import add_lora
    from mlcodec_versions import VersionStore
    path, sha = fetch(FAMILIES[args.family][0])
    fresh = lambda: AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    dirs = {k: adapter(v) for k, v in ADAPTERS[args.family].items()}
    names = list(dirs)
    emit(kind="lora_sources", base=sha, **{k: v[1] for k, v in dirs.items()})
    model = fresh()
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(model.config.vocab_size, (16, 128), generator=g).cuda() for _ in range(3)]
    copy = sum(q.nbytes for q in model.parameters())
    plain = speed(model, prompts)[0]
    a0 = torch.cuda.memory_allocated()
    peft = PeftModel.from_pretrained(model, dirs[names[0]][0], adapter_name=names[0])
    for n in names[1:]: peft.load_adapter(dirs[n][0], adapter_name=n)
    peft.eval(); drain()
    extra = torch.cuda.memory_allocated() - a0
    ms = switching(peft.set_adapter, names)
    rate, said = {}, {}
    for n in names: peft.set_adapter(n); rate[n], said[n] = speed(peft, prompts)
    emit(kind="lora_peft", copy_bytes=copy, vram_extra=extra, share_of_copy_each=extra / copy / len(names), switch_ms=ms,
         tokens_per_s=rate, tokens_per_s_base=plain)
    del peft, model; gc.collect(); torch.cuda.empty_cache()
    store = VersionStore(fresh())
    info = {}
    for n in names:
        t = time.perf_counter(); add_lora(store, n, dirs[n][0])
        info[n] = dict(store.info(n), pack_s=time.perf_counter() - t)
    for a in names + [None] + names: store.use(a)
    ms = switching(store.use, names)
    rate, agree = {}, {}
    for n in names:
        store.use(n, verify=True); rate[n], got = speed(store.model, prompts)
        agree[n] = float(torch.stack([(a == b).float().mean() for a, b in zip(got, said[n])]).mean())
    store.use(None, verify=True)
    emit(kind="lora_versions", copy_bytes=copy, versions=info, switch_ms=ms, tokens_per_s=rate,
         same_tokens_as_peft=agree)


if __name__ == "__main__":
    main()
