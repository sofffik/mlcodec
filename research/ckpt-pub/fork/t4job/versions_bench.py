"""Item 3 on a real card through the PACKAGE API (mlcodec.versions), not the benchmark prototype:
(1) each version added from its published file, exact both ways (checksums), size as a share of a full copy;
(2) switch time with the GPU kernel vs uploading a full copy from pinned host memory;
(3) SERVING: requests for random versions interleaved, each = switch + greedy generation of GEN tokens at batch 1;
    our in-place switch against "switch = copy the version's full weights from pinned RAM into the model". Both arms
    must produce the SAME tokens (the weights are bit-identical), and tokens/s is reported for each.
usage: versions_bench.py <out dir>     (SMOKE=1: a tiny random model built locally, CPU allowed, no downloads)"""
import os, sys, time, json, random, tempfile
import numpy as np, torch
W = sys.argv[1]; os.makedirs(W, exist_ok=True); SMOKE = os.environ.get("SMOKE") == "1"
OUT = os.path.join(W, "versions_results.txt")
def say(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
from mlcodec import versions as V
from transformers import AutoModelForCausalLM, AutoTokenizer
dev = "cuda" if torch.cuda.is_available() else "cpu"
def sync():
    if dev == "cuda": torch.cuda.synchronize()
def path_of(repo):
    if os.path.isdir(repo): return repo
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "tokenizer*"], cache_dir="/content/hf")
def smoke_models():
    """a tiny Llama with random weights saved as a base and three 'fine-tunes' (light / heavy / float32-published)"""
    from transformers import LlamaConfig, LlamaForCausalLM
    from safetensors.torch import save_file
    d = tempfile.mkdtemp(); cfg = LlamaConfig(vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(0); m = LlamaForCausalLM(cfg).to(torch.bfloat16); m.save_pretrained(os.path.join(d, "base"))
    out = []
    for name, share, f32 in (("light", 0.05, False), ("heavy", 0.9, False), ("f32pub", 0.2, True)):
        sd = {k: v.clone() for k, v in m.state_dict().items()}
        g = torch.Generator().manual_seed(len(out) + 1)
        for k, v in sd.items():
            msk = torch.rand(v.shape, generator=g) < share; sd[k] = torch.where(msk, (v.float() * 1.01).to(v.dtype), v)
            if f32: sd[k] = sd[k].float()
        os.makedirs(os.path.join(d, name)); cfg.save_pretrained(os.path.join(d, name))
        save_file({k: t.contiguous() for k, t in sd.items() if k != "lm_head.weight" or not cfg.tie_word_embeddings}, os.path.join(d, name, "model.safetensors"))
        out.append(os.path.join(d, name))
    return [(os.path.join(d, "base"), out)]
SETS = smoke_models() if SMOKE else [
    ("HuggingFaceTB/SmolLM2-360M", ["HuggingFaceTB/SmolLM2-360M-Instruct", "ShadyAdham0/smol-sft-test", "trantam31/smollm2-360m-e2-pilot-lr1e-5"]),
    ("Qwen/Qwen2.5-1.5B", ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-Math-1.5B"]),
    ("Qwen/Qwen2.5-3B", ["Qwen/Qwen2.5-3B-Instruct"])]
SETS = [x for x in SETS if os.environ.get("ONLY", "") in x[0]]      # ONLY=1.5B: one base (a check of one path)
REQ, GEN = (6, 4) if SMOKE else (40, 16)
say("=== %s | %s | torch %s | kernel %s" % (time.strftime("%Y-%m-%d %H:%M"), torch.cuda.get_device_name(0) if dev == "cuda" else "CPU",
    torch.__version__, "triton" if (dev == "cuda" and V._kernels()) else "torch fallback"))
for base_repo, vers in SETS:
    bp = path_of(base_repo)
    model = AutoModelForCausalLM.from_pretrained(bp, dtype=torch.bfloat16).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(bp) if not SMOKE else None
    st = V.VersionStore(model); nbytes = st.n * 2
    say("--- base %s: %.0f M 16-bit values (%.2f GB)" % (os.path.basename(base_repo.rstrip("/")), st.n / 1e6, nbytes / 1e9))
    names = []
    for r in vers:
        nm = os.path.basename(r.rstrip("/")); t0 = time.perf_counter()
        try:
            info = st.add(nm, path_of(r), verify=True)
        except Exception as e:
            say("   %s: add FAILED %r" % (nm, e)); continue
        say("   %-38s ladder %-10s %5.1f%% of a full copy, exact both ways (checksums), packed in %.0f s; float32 extras %d, missing %d" % (
            nm, info["ladder"], 100 * info["share_of_copy"], time.perf_counter() - t0, info["other_tensors"], info["missing"]))
        names.append(nm)
    if not names: continue
    free = (torch.cuda.mem_get_info()[0] if dev == "cuda" else 0)
    say("   on the card: base %.2f GB + versions %.2f GB; a full copy each would take %.2f GB" % (nbytes / 1e9, st.memory_bytes() / 1e9, nbytes * len(names) / 1e9))
    # (2) switch timing vs full-copy upload (upload measured on up to 1 GB and scaled: same bandwidth)
    sw = {}
    for nm in names:
        ts = []
        for _ in range(5 if SMOKE else 10):
            sync(); t0 = time.perf_counter(); st.use(nm); sync(); t1 = time.perf_counter(); st.use(None); sync(); ts.append(t1 - t0)
        sw[nm] = min(ts)
    k = min(st.n, 1 << 29); host = torch.empty(k, dtype=torch.int16).pin_memory() if dev == "cuda" else torch.empty(k, dtype=torch.int16)
    spare = torch.empty(k, dtype=torch.int16, device=dev); tu = []
    for _ in range(5):
        sync(); t0 = time.perf_counter(); spare.copy_(host, non_blocking=False); sync(); tu.append(time.perf_counter() - t0)
    up = min(tu) * st.n / k; del spare, host
    say("   switch with the kernel: %s | full copy from pinned RAM: %.1f ms" % (", ".join("%s %.1f ms" % (nm[:18], 1e3 * sw[nm]) for nm in names), 1e3 * up))
    # (3) serving: interleaved requests, our switch vs full-copy reload; same tokens required
    pinned = {}
    for nm in names:
        st.use(nm); pinned[nm] = st.flat.detach().cpu().pin_memory() if dev == "cuda" else st.flat.detach().cpu().clone(); st.use(None)
    pinned[None] = st.flat.detach().cpu().pin_memory() if dev == "cuda" else st.flat.detach().cpu().clone()
    rng = random.Random(7); seq = [rng.choice([None] + names) for _ in range(REQ)]
    prompt = (tok("The capital of France is", return_tensors="pt")["input_ids"] if tok else torch.tensor([[1, 5, 9, 2]])).to(dev)
    def serve(arm):
        outs = []; cur = None; sync(); t0 = time.perf_counter()
        for v in seq:
            if arm == "ours": st.use(v)
            elif v != cur: st.flat.copy_(pinned[v], non_blocking=False); cur = v
            with torch.no_grad():
                o = model.generate(prompt, max_new_tokens=GEN, do_sample=False, min_new_tokens=GEN)
            outs.append(o[0, prompt.shape[1]:].tolist())
        sync(); dt = time.perf_counter() - t0
        if arm == "ours": st.use(None)
        else: st.flat.copy_(pinned[None]); st.current = None
        return outs, dt
    serve("ours")                                                  # warm-up
    o1, t_ours = serve("ours"); o2, t_up = serve("reload")
    same = o1 == o2
    say("   serving %d requests over %d versions + base, %d tokens each: ours %.1f tok/s, full-copy reload %.1f tok/s (x%.2f); identical outputs: %s" % (
        REQ, len(names), GEN, REQ * GEN / t_ours, REQ * GEN / t_up, t_up / t_ours, same))
    if not same: say("   !!! outputs differ between the arms - the weights were NOT identical")
    del model, st, pinned
    if dev == "cuda": torch.cuda.empty_cache()
say("VERSIONS DONE")
