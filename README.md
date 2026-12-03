# mlcodec

Lossless codec for machine-learning tensors, checkpoints and fine-tunes.

Status: local prototype, version 0.2.11. Not published. Name not final. Licence: PolyForm Noncommercial 1.0.0, any commercial use needs a written licence ([LICENSE.md](LICENSE.md)).

Docs: [SPEC.md](SPEC.md) · [PERFORMANCE.md](PERFORMANCE.md) · [benchmarks](benchmarks/README.md)

```bash
pip install .                       # builds the bundled C libraries (fdl4, fdli, mlreplay, ggufq)
pip install '.[all]'                # optional torch/safetensors/lightning/zstd adapters
python -m pytest -q                 # or run tests/test_*.py directly
python tests/test_robustness.py     # corruption, truncation, byte flips, wrong dtype/shape/prev
```

## What it is for

- Compress `float32`, `float16` and `bfloat16` NumPy arrays or PyTorch tensors.
- Losslessly code integer and boolean tensors too (`mlcodec.ints`, an integer coder of its own).
- Save state dicts and **full training checkpoints** — model, optimizer, scheduler, step counters, arbitrary Python metadata.
- Code a checkpoint as a change against the previous checkpoint or a base model.
- Restore files byte for byte, including `safetensors` files.

## Quickstart

### Tensors

```python
import numpy as np, mlcodec

a = np.random.default_rng(0).standard_normal((1024, 1024)).astype(np.float32)
b = (a * 1.0001).astype(np.float32)

blob = mlcodec.compress(b, ref=a)                 # delta against a
b2 = mlcodec.decompress(blob, b.dtype, b.shape, ref=a)
assert b2.tobytes() == b.tobytes()
```

### State dict / previous checkpoint in memory

```python
mlcodec.save_state("step1000.fdls", state)
mlcodec.save_state("step1001.fdls", next_state, prev=state)
state2 = mlcodec.load_state("step1001.fdls", prev=state)
```

```python
w = mlcodec.CheckpointWriter()
w.save("step1000.fdls", state)
w.save("step1001.fdls", next_state)       # no old file read
```

### Full PyTorch checkpoint

```python
state = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "step": step,
}
mlcodec.torch_save("step1000.fdls", state)

next_state = {**state, "step": step + 1}
w = mlcodec.TorchCheckpointWriter()
w.save("step1000.fdls", state)
w.save("step1001.fdls", next_state)       # delta, previous state kept in RAM

restored = mlcodec.torch_load("step1001.fdls", prev=state)
# decode tensor leaves directly onto a torch device when one is available
restored = mlcodec.torch_load("step1001.fdls", prev=state, map_location="cuda:0")
```

All tensor leaves are coded. Other values are JSON by default, so loading an untrusted file cannot
execute code. For trusted checkpoints with arbitrary Python objects, use `allow_pickle=True` on both
`torch_save` and `torch_load`. Without `map_location`, tensors are restored as CPU numpy arrays
(bfloat16 as a torch tensor). An explicit `map_location` returns torch tensors on that device.
Gradient flags and tensor sharing/aliasing are not preserved.

### Random access

A checkpoint file carries an index in its footer. You can inspect and decode one tensor without
reading or rebuilding the rest:

```python
mlcodec.list_tensors("step1000.fdls")
w = mlcodec.load_tensor("step1000.fdls", ("model", "layers", 0, "weight"))
```

A dotted string such as `"model.layers.0.weight"` is also accepted; tuple paths are safer when keys
contain dots. Delta tensors still need `prev=`. `load_tensor(..., map_location=...)` returns one
tensor directly on the requested torch device.

### Raw tensors larger than RAM

For one tensor stored as a raw binary file, the streaming codec reads and writes one block at a
time. It never holds the whole tensor or the whole bitstream in memory:

```python
mlcodec.stream_compress("weight.bin", "weight.fdl4strm", "float32", (16384, 16384))
mlcodec.stream_decompress("weight.fdl4strm", "weight_out.bin")
info = mlcodec.stream_info("weight.fdl4strm")

# delta against another raw file of exactly the same size
mlcodec.stream_compress("step1.bin", "step1.fdl4strm", "float32", (16384, 16384),
                        ref="step0.bin", block_values=1 << 19)
mlcodec.stream_decompress("step1.fdl4strm", "step1_out.bin", "float32", (16384, 16384), ref="step0.bin")
```

`block_values` defaults to 2^20 values. Each block has a BLAKE2b digest of its coded payload and,
when a reference is used, of the raw reference block. Both are checked before the C decoder runs,
so corrupted streams and wrong references fail early. This is a separate file-to-file path from
the in-memory `compress`/`decompress` API; wrapper formats still use `load_tensor` for random access.

### Safetensors files

```python
mlcodec.compress_file("base.safetensors", "base.fdlt")
mlcodec.compress_file("fine.safetensors", "fine.fdlt", base="base.safetensors")
mlcodec.decompress_file("fine.fdlt", "fine_out.safetensors", base="base.safetensors")
```

The restored file is byte-identical to the original.

### Framework adapters

`mlcodec.integrations` provides lazy adapters; heavy dependencies are imported only when used.

```python
from mlcodec.integrations import save_pretrained, load_pretrained

save_pretrained(model, "model.fdls", base=base_state_dict)   # delta when base matches
load_pretrained(model, "model.fdls", base=base_state_dict)
```

```python
from mlcodec.integrations import (
    save_safetensors_model, load_safetensors_model,
    save_lightning_checkpoint, load_lightning_checkpoint,
    compress_checkpoint_dir, decompress_checkpoint_dir,
)

save_safetensors_model(model, "model.fdlt", base="base.safetensors")
load_safetensors_model(model, "model.fdlt", base="base.safetensors")

save_lightning_checkpoint(ckpt, "step1000.fdls", prev=None)
ckpt = load_lightning_checkpoint("step1000.fdls")

compress_checkpoint_dir("checkpoint-1000", "checkpoint-1000.fdlt",
                        base_dir="checkpoint-0")                # sharded directory
decompress_checkpoint_dir("checkpoint-1000.fdlt", "restored",
                          base_dir="checkpoint-0")
```

`mlcodec.hooks` adds duck-typed callback adapters for framework save paths:

```python
from mlcodec.hooks import (
    HuggingFaceMLCodecCallback, LightningMLCodecCallback,
    save_fsdp_model, load_fsdp_model,
    save_resharded_state, load_resharded_state,
    save_deepspeed_resharded_model, load_deepspeed_resharded_model,
)

# Lightning: path_fn keeps one file per checkpoint instead of overwriting one path
trainer.callbacks.append(LightningMLCodecCallback(
    path_fn=lambda trainer, module, ckpt: "step-%s.fdls" % ckpt["global_step"],
    allow_pickle=True,                  # only for a trusted checkpoint dict
))

# Hugging Face Trainer: writes checkpoint-<step>/model.fdls under output_dir
trainer.add_callback(HuggingFaceMLCodecCallback(base=base_state_dict))

# FSDP: materialise a FULL_STATE_DICT on rank 0, then code it normally
save_fsdp_model(model, "step1000.fdls", base=base_state_dict)
load_fsdp_model(model, "step1000.fdls", prev=base_state_dict)

# Reshardable model + optimizer state (official torch DCP API); call on every rank
save_resharded_state(model, optimizer, "step1000.fdls", base=base_state_dict)
load_resharded_state(model, optimizer, "step1000.fdls", prev=base_state_dict)

# DeepSpeed ZeRO: consolidate FP32 master weights with DeepSpeed's own converter
save_deepspeed_resharded_model("checkpoint-1000", "model.fdls")
load_deepspeed_resharded_model(model, "model.fdls")
```

These are still adapters, not full framework integration. They do not replace
`Trainer.save_checkpoint` or save optimizer/scheduler/config/tokenizer state for Hugging Face.
`save_resharded_state` / `load_resharded_state` use
`torch.distributed.checkpoint.state_dict` canonical names, so the reader may use a different
parallel layout, but GPU/distributed behaviour has not been validated locally. The DeepSpeed helper
uses `get_fp32_state_dict_from_zero_checkpoint` and recovers FP32 master weights only; it does not
preserve optimizer moments, scheduler state or DeepSpeed metadata. Lightning callbacks use
`allow_pickle=True` only for trusted checkpoints because real Lightning dicts often contain callback
objects. `load_pretrained` and the hook loaders honour `map_location` for the decoded temporary
state dict but do not move the model itself; `model.load_state_dict` copies into the parameters
wherever they already live. The directory adapter preserves paths, checks sizes and SHA-256 on
restore, and uses same-relative-path files from `base_dir` as references.

### CLI

```bash
mlcodec compress model.safetensors -b base.safetensors -o model.fdlt --compact -t 8
mlcodec decompress model.fdlt -b base.safetensors -o model.safetensors
mlcodec check model.safetensors -b base.safetensors
mlcodec info model.fdlt
mlcodec tensors checkpoint.fdls
mlcodec tensor checkpoint.fdls --path model.layers.0.weight
mlcodec stream-compress weight.bin weight.fdl4strm --dtype float32 --shape 16384x16384
mlcodec stream-decompress weight.fdl4strm weight_out.bin
```

`check` prints size and speed and verifies the restored file with SHA-256. `info` reads only the footer.
`tensors` lists the random-access index; `tensor` decodes and hashes one tensor. `info` also
recognises `FDL4STRM` files. Both streaming commands accept `--ref`; compression also accepts
`--block-values`.

## Profiles

| level | what |
|---|---|
| `0` / default | fast: length-limited prefix codes, 8 bit streams, one pass. Against a reference it also marks unchanged values and writes small steps as one byte code each (block modes 11, 12). That is a speed trade: a light fine-tune decodes 2.2-2.6x faster and costs 2.4-3.1 points of raw more than under `2` |
| `1` / compact | rANS, the smallest: about 0.3–0.9% smaller on single files and checkpoints, up to a third smaller than `0` on light fine-tunes; slower to decode |
| `2` | `0` without block modes 11-12: on a light fine-tune 0.0701 of raw where `0` writes 0.0936, at 349 against 893 MB/s decode on one thread; the same file as `0` on everything else |
| `"auto:<MB/s>"` | per block, whichever of `0` / `1` loads sooner from storage of that speed |

## Formats

- `FDLS0001`: state dict; JSON footer, per-tensor entries, optional reference tensors.
- `FDLT0001`: safetensors file wrapper; memory-mapped, tensor by tensor.
- `FDLT2CKP` version 2: full checkpoint wrapper; JSON (or explicit pickle) metadata, tensor payloads, JSON footer.
  A wrong `prev` (right shape, other values) is refused: the decoder verifies a 64-bit checksum of
  every decoded block.
- That same per-block checksum, kept inside the fdl4 stream and checked in the codec's own threads,
  catches damaged payloads in `FDLS0001`, `FDLT0001`, `FDLT2CKP`, and (for the `FDL4STRM` fourth format,
  below, via its BLAKE2b digests) `FDL4STRM`. The C decoder checks its input and does not read or
  write out of bounds on damaged files. The checksum is not cryptographic. Files written by earlier
  versions (with BLAKE2b digests in the footer) remain readable; version-0 fdl4 streams are read without
  a checksum.
- `FDL4STRM` version 1: streaming container of ordinary fdl4 block payloads, with a 48-byte header
  and a 48-byte index entry per block holding offset, length, value count, payload digest and
  reference-block digest. The per-block fdl4 checksum is not stored; integrity is the two BLAKE2b digests,
  and readers rebuild a version-0 one-block header. It is local and new in 0.2.2.

`mlcodec.ints` (`FDLI` version 2 integer coder, `src_c/fdli.c`) and `mlcodec.rules` (`FDLRULE1` version 3),
`mlcodec.replay` (`MLRSTEP1`), `mlcodec.versions` (`MLCVERS1`), and `mlcodec.gguf_repo` (`FDLGGUF1` versions 5-7)
add further formats; see `SPEC.md`.

The `fdl4` bitstream is not frozen in 0.2.x: format version 1 (a per-block checksum) was added in 0.2.7, and block
forms and wrappers were added (block modes 9-13, kind-4 dictionary; a reader from before a form rejects it); readers
accept format versions 0 and 1 and reject unknown versions. Separately, checkpoint footer `kind`s `same` / `fdli` /
`raw` and `ref_cast` / `pred` fields were added; readers reject unknown versions.

## Measured standing (do not treat as marketing until independently reproduced)

**Current full picture (all directions, closed ones included, today's test run): see [STATUS.md](STATUS.md).** The rows below are the 2026-11-24 snapshot.

On public runner CPUs, 2026-11-24, ZipNN timings exclude its input copies:

| data | mlcodec | ZipNN |
|---|---:|---:|
| fp32 checkpoint against the previous one | 76.9% | 79.2% |
| fp32 single file | 83.15% | 83.16% |
| 16-bit checkpoint against the previous one | 60.3% | 67.9% |
| bf16 fine-tune vs base | 44.9–45.8% | 54.4–54.9% |
| fp32 change, 4 threads | 1699 / 3480 MB/s | 608 / 1228 MB/s |
| 16-bit single decode, 4 threads | 8062 MB/s | 9667 MB/s |

A separate 1-thread A/B after the 0.2.5 short-code decoder path measured
2375 -> 2563 MB/s median on 70 M float16 values, with identical compressed bytes and
`code_hash` (`benchmarks/results/short8-ab-single.json`). This is not a direct
replacement for the older 4-thread row above.

Real application, Pythia-410m 1.6 GB: plain write 5.07 s save / 4.60 s load;
mlcodec single 42.2%, 3.82 / 2.31 s; delta 28.6%, 2.74 / 2.19 s, exact.

New local reproduction, Pythia-70m 281.7 MB safetensors, step 101000 against step 100000:
`mlcodec check` reported **30.3%**, 81 MB/s encode, 28 MB/s decode, restored file identical.
`benchmarks/run_checkpoint_benchmark.py` on the same pair reported mlcodec **30.3%**,
106/41 MB/s and zstd level 3 **58.5%**, 63/329 MB/s, both bit-exact. Generated Adam-like
optimizer state from the same model: single 83.0%, delta 61.3%, delta 174/343 MB/s.
This is one model and one spacing; it is a smoke test, not an independent study.

A clean Linux container with a locally built ZipNN wheel was also used for a new synthetic
five-case reproduction (`benchmarks/results/docker-zipnn.json`, 800,000-byte cases, 3 repetitions,
all rows bit-exact). At that small scale ZipNN matched `mlcodec` on fp32 size and was faster on
fp32 decode, but `mlcodec` decoded true fp16 about 1.6x and bf16 fine-tune about 1.4x faster.
This is a reproducibility check, not a replacement for full-size numbers.

A second clean-container run (`benchmarks/results/checkpoints-pt-multi.json`, four local real
`.pt` checkpoints from two model families, spacings 1/5/8 epochs, 3 repetitions, all rows bit-exact)
measured delta size ratios: mlcodec **75.6–83.5%**, zstd level 3 **91.9–92.6%**, ZipNN byte mode
**82.8–83.4%**. Generated Adam-like state over the same models was **93.6–94.1%** single and
**71.5–71.8%** delta. These are local reproducibility numbers on one machine, not an independent study;
ZipNN here is a whole-file byte baseline, not tensor-aware delta.

## Limits / roadmap

- No stable public format yet: no final name, patent decision or published spec.
- Framework support uses callbacks plus official DCP/DeepSpeed state-dict APIs; it still does not replace native trainer writers or recover arbitrary DeepSpeed optimizer shards. CPU `gloo` resharding is validated locally, but GPU/NCCL and CPU FSDP full-state dicts are not. GPU tensor saves work, and loads accept an explicit torch `map_location`.
- Random access is per tensor inside wrapper files; raw single-tensor files larger than RAM use the separate `FDL4STRM` path.
- Optimizer state at normal 1,000-step spacing is near the noise floor; gains there are small.
- Big-lab demand is unmeasured; storage arithmetic is real, willingness to pay is not proven.
- Remaining speed loss on 16-bit single decode versus ZipNN is in the C entropy decoder, not the Python wrapper.

The format-neutral 8-state decode experiment was run locally and rejected: it kept the compressed bytes
identical but was slower, especially at four threads (`PERFORMANCE.md`, `benchmarks/results/decode-ab.json`).

Next targets: public benchmark runner, independent reproduction, format freeze, patent decision,
native replacement of framework writers, GPU/distributed validation and arbitrary DeepSpeed optimizer-state recovery.
