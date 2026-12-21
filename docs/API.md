# API reference

Derived from the code of the working copy on 2026-12-02 at commit `3f7391a` (`__version__ = "0.2.11"`), not from the README. Every
signature below is the one in the source; `file:line` points to the definition.

Conventions used throughout the package:

- A **tensor** argument may be a numpy array, a `Bf16Array`, or a torch tensor (moved to the CPU for coding).
- Float types coded by the codec: `float32`, `float16`, `bfloat16`. numpy has no bfloat16; the package holds it as
  an int16 array of class `Bf16Array`, or as a torch tensor.
- `threads=None` means `mlcodec.THREADS` (`os.cpu_count()`).
- `level`: `0` default profile, `1` compact, `2` accepted (see DISCREPANCIES.md 2.7), or a string `"auto"`,
  `"auto:<storage MB/s>"`, `"auto:<storage MB/s>:<decode threads>"` (`mlcodec/__init__.py:129-140`).
- `DecodeError` is a `ValueError`.

Contents: [1 Tensors](#1-tensors) · [2 State dicts](#2-state-dicts) · [3 Full checkpoints](#3-full-checkpoints) ·
[4 safetensors files](#4-safetensors-files) · [5 Streaming](#5-streaming-raw-files) ·
[6 Framework adapters](#6-framework-adapters) · [7 Framework hooks](#7-framework-hooks) ·
[8 Replay](#8-mlcodecreplay) · [9 Rules](#9-mlcodecrules) · [9a Integers](#9a-mlcodecints) · [10 Versions](#10-mlcodecversions) ·
[11 GGUF](#11-gguf-repo-mode) · [12 Command line](#12-command-line) · [13 C libraries](#13-exported-c-functions)

---

## 1. Tensors

### `mlcodec.compress(a, ref=None, threads=None, level=0) -> bytes`
`mlcodec/__init__.py:159`. One tensor to one `fdl4` stream.

| argument | meaning |
|---|---|
| `a` | tensor of float32, float16 or bfloat16, any shape |
| `ref` | an earlier version of the same tensor, same dtype and shape; the stream is then a delta and needs the same `ref` to decode |
| `threads` | block threads |
| `level` | profile |

Raises `TypeError` for another dtype; `ValueError` if `ref` differs in dtype or shape, or `level` is not valid;
`RuntimeError("mlcodec: encode failed")` if the C encoder returns 0.

### `mlcodec.decompress(blob, dtype, shape, ref=None, threads=None)`
`mlcodec/__init__.py:167`. Returns a numpy array (`float32`, `float16`) or, for `bfloat16`, a torch tensor when
torch is installed, else a `Bf16Array`. `dtype` may be a string, a numpy dtype or a torch dtype.

Raises `TypeError` (unsupported dtype), `ValueError` (not an fdl4 stream; width, value count, block size or
version does not match; truncated; reference of another dtype or shape), `DecodeError` (damaged block, code 4;
checksum mismatch or wrong reference, code 5).

```python
import numpy as np, mlcodec
a = np.random.default_rng(0).standard_normal((1024, 1024)).astype(np.float32)
b = (a * np.float32(1.0001)).astype(np.float32)
blob = mlcodec.compress(b, ref=a, level=1)
assert mlcodec.decompress(blob, "float32", b.shape, ref=a).tobytes() == b.tobytes()
```

### `mlcodec.as_bf16(a) -> Bf16Array`
`mlcodec/__init__.py:78`. Views a 16-bit integer array as bfloat16 bit patterns. `class Bf16Array(np.ndarray)`
(`:70`) is only a marker type.

### `mlcodec.trim() -> None`
`mlcodec/__init__.py:186`. Releases the library's pooled working memory and this thread's output buffer. Called
automatically after every `save_*` / `load_*`.

### `class mlcodec.DecodeError(ValueError)`
`mlcodec/__init__.py:47`. The coded data is damaged, or the reference is not the tensor the data was saved
against.

### Module attributes
`mlcodec.__version__` (`"0.2.11"`), `mlcodec.THREADS`, `mlcodec.MAGIC` (`b"FDLS0001"`).
Environment: `FDL4_LIB_DIR` (directory searched first for the three libraries, `mlcodec/__init__.py:29`);
`FDL4_SCALAR=1` (turns off the AVX2 / BMI2 loops, `src_c/fdl4.c:50`).

---

## 2. State dicts

### `mlcodec.save_state(path, state, prev=None, threads=None, level=0, fsync=False) -> (file_bytes, raw_bytes)`
`mlcodec/__init__.py:494`. Writes a flat dict `name -> tensor` as `FDLS0001`.

| argument | meaning |
|---|---|
| `state` | dict of tensors; float tensors are coded, every other dtype is stored raw with a BLAKE2b digest |
| `prev` | dict of earlier tensors; a tensor with the same name and shape is used as the reference; a float tensor of another float type is converted and recorded as `ref_cast` |
| `fsync` | call `os.fsync` before returning |

### `mlcodec.load_state(path, prev=None, threads=None) -> dict`
`mlcodec/__init__.py:522`. Raises `ValueError` for a wrong magic, invalid or truncated footer, inconsistent
layout, a missing or wrong `prev` tensor, or a raw payload whose digest fails; `DecodeError` from the decoder.

### `class mlcodec.CheckpointWriter(threads=None, level=0)`
`mlcodec/__init__.py:557`. `save(path, state, fsync=False)` writes with `save_state` against the previous call's
state and then keeps a copy of `state` in memory as the next reference.

```python
w = mlcodec.CheckpointWriter()
w.save("step1000.fdls", state)
w.save("step1001.fdls", next_state)          # delta against step1000, no file read
state2 = mlcodec.load_state("step1001.fdls", prev=state)
```

---

## 3. Full checkpoints

Module `mlcodec.torch_ckpt`; the five names below are also exported from `mlcodec`.

### `torch_save(path, obj, prev=None, threads=None, level=0, fsync=False, allow_pickle=False, predict=True) -> (file_bytes, raw_tensor_bytes)`
`mlcodec/torch_ckpt.py:524`. Saves any nesting of dicts (keys `str` or `int`), lists and tuples whose leaves are
tensors or other values, as `FDLT2CKP` version 2.

| argument | meaning |
|---|---|
| `obj` | the checkpoint object |
| `prev` | an earlier object of the same structure; matching tensor paths are references |
| `allow_pickle` | store non-tensor values with pickle instead of JSON. Only for files you trust |
| `predict` | with `prev`, try predicted references for float32 tensors (MATH.md section 10); `False` codes against the earlier values only |

Behaviour worth knowing: integer and boolean tensors go through the integer coder (`kind: "fdli"`, since commit `abd076b`; when the
`fdli` library is missing, those of 2, 4 or 8 bytes per value are coded as words by `fdl4` and one-byte types are
stored raw); a tensor
that shares memory with an earlier tensor of the same file is stored as a name (`kind: "same"`).

Raises `TypeError` (dict key not `str`/`int`; non-JSON metadata without `allow_pickle`; unpicklable metadata),
`ValueError` (duplicate path).

### `torch_load(path, prev=None, threads=None, allow_pickle=False, map_location=None)`
`mlcodec/torch_ckpt.py:821`. Rebuilds the object. Without `map_location`, tensor leaves are numpy arrays (torch
tensors for bfloat16); with a device string they are torch tensors on that device.

Raises `ValueError` (wrong magic, bad footer, unsupported version, inconsistent layout, pickle needed but not
allowed, missing or wrong `prev`, invalid prediction record, a `same` entry without its source, invalid
`map_location`), `DecodeError`.

### `list_tensors(path) -> list[dict]`
`mlcodec/torch_ckpt.py:760`. Per tensor: `path` (tuple), `dtype`, `shape`, `kind`, `delta`, `raw_bytes`,
`coded_bytes`, `same_as`. Reads only the footer.

### `load_tensor(path, name, prev=None, threads=None, map_location=None)`
`mlcodec/torch_ckpt.py:778`. Decodes one tensor. `name` is a tuple such as `("model", "layers", 0, "weight")` or
a dotted string (digits become integers). Raises `KeyError` if there is no such tensor, `TypeError` for a `name`
of another type.

### `class TorchCheckpointWriter(threads=None, level=0, allow_pickle=False, ref_dir=None, ref_coded=False, ref_cache=1 << 28)`
`mlcodec/torch_ckpt.py:1182`. Keeps the last checkpoint as the reference.

| argument | where the reference lives between saves |
|---|---|
| default | a copy in memory |
| `ref_dir=<directory>` | a raw scratch file there, memory-mapped |
| `ref_coded=True` | coded, in memory; with `ref_dir` also, in one coded scratch file |
| `ref_cache` | bytes of decoded reference tensors that may be held while one save runs |

Methods: `save(path, obj, fsync=False) -> (file_bytes, raw_bytes)`; `reference_bytes() -> (in process, on disk,
full copy)`; `close()`; usable as a context manager.

### `mlcodec.torch_ckpt.info(path) -> dict`
`mlcodec/torch_ckpt.py:1238`. Counts and sizes for the CLI; does not decode or unpickle.

```python
import mlcodec
w = mlcodec.TorchCheckpointWriter(ref_coded=True)
w.save("s1000.ckp", {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": 1000})
w.save("s1001.ckp", {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": 1001})
first = mlcodec.torch_load("s1000.ckp")
second = mlcodec.torch_load("s1001.ckp", prev=first)
one = mlcodec.load_tensor("s1000.ckp", ("model", "embed.weight"))
```

---

## 4. safetensors files

Module `mlcodec.st`; the first three are exported from `mlcodec`.

### `compress_file(src, dst, base=None, threads=None, level=0) -> (compressed_bytes, original_bytes)`
`mlcodec/st.py:23`. `src` a safetensors file, `dst` an `FDLT0001` file, `base` an optional safetensors file whose
tensors of the same name and shape are references (another float type is converted). Raises `ValueError` if `src`
is not a safetensors file or has gaps between tensors or bytes after the last one.

### `decompress_file(src, dst, base=None, threads=None) -> int`
`mlcodec/st.py:127`. Writes the original safetensors file back, byte for byte, and returns its size. Raises
`ValueError` (not an `.fdlt` file; needs `base`; base lacks a tensor or holds it in another type; truncated
payload), `DecodeError`.

### `load_file(src, base=None, threads=None) -> dict`
`mlcodec/st.py:138`. Name to torch tensor (numpy array without torch).

### `mlcodec.st.sha256(path) -> str`
`mlcodec/st.py:152`.

```python
mlcodec.compress_file("fine.safetensors", "fine.fdlt", base="base.safetensors", level=1)
mlcodec.decompress_file("fine.fdlt", "fine_out.safetensors", base="base.safetensors")
```

---

## 5. Streaming raw files

For one tensor stored as a raw binary file that may be larger than memory. One block at a time, one thread.

### `stream_compress(src, dst, dtype, shape, ref=None, level=0, block_values=1048576) -> (coded_bytes, raw_bytes)`
`mlcodec/__init__.py:276`. `ref` is a raw file of exactly the same size. `level` must be 0, 1 or 2 (no `auto`).
Raises `TypeError` (dtype), `ValueError` (empty shape product, `block_values` outside 1..2^20, bad level, paths
not distinct, file size does not match dtype and shape, truncated read).

### `stream_decompress(src, dst, dtype, shape, ref=None) -> (raw_bytes, coded_bytes)`
`mlcodec/__init__.py:379`. `dtype` and `shape` are **required** and must match the header. Raises `ValueError`
(not a streaming file, version, dtype, value count, block range, payload digest mismatch, reference needed or not
allowed, reference digest mismatch), `DecodeError`.

### `stream_info(path) -> dict`
`mlcodec/__init__.py:362`. Keys `format`, `version`, `dtype`, `values`, `block_size`, `blocks`, `level`,
`has_reference`.

```python
mlcodec.stream_compress("w.bin", "w.fdl4strm", "float32", (16384, 16384))
i = mlcodec.stream_info("w.fdl4strm")
mlcodec.stream_decompress("w.fdl4strm", "w_out.bin", i["dtype"], (i["values"],))
```

---

## 6. Framework adapters

Module `mlcodec.integrations`; all eight are exported from `mlcodec`. torch, safetensors and Lightning are
imported only inside the functions that need them. `base` / `prev` may be a state-dict mapping or the path of an
mlcodec checkpoint (`_prev`, `integrations.py:44`); any other type raises `TypeError`.

| function (`integrations.py` line) | does | returns |
|---|---|---|
| `save_pretrained(model, path, base=None, threads=None, level=0, allow_pickle=False)` (96) | `torch_save` of `model.state_dict()` | `(file_bytes, raw_bytes)` |
| `load_pretrained(model, path, base=None, map_location="cpu", strict=True, allow_pickle=False)` (114) | `torch_load`, convert leaves to torch, `model.load_state_dict` | `model` |
| `save_safetensors_model(model, path, base=None, metadata=None)` (147) | writes a temporary safetensors file next to `path`, compresses it to `path` (`.fdlt`); `base` is a *path* to a safetensors file | `(path, compressed_bytes, original_bytes)` |
| `load_safetensors_model(model, path, base=None, output=None, strict=True)` (192) | decompresses, loads; `output` keeps the restored safetensors file | `model` |
| `save_lightning_checkpoint(ckpt, path, prev=None, threads=None, level=0, allow_pickle=False, fsync=False)` (226) | `torch_save` of a Lightning checkpoint dict; `TypeError` if `ckpt` is not a mapping | `(file_bytes, raw_bytes)` |
| `load_lightning_checkpoint(path, prev=None, allow_pickle=False, map_location=None)` (251) | the dict, numeric leaves as torch tensors | dict |
| `compress_checkpoint_dir(src_dir, dst_dir, base_dir=None, pattern="*", threads=None, level=0)` (303) | walks a directory; files that look like safetensors are compressed (against the file at the same relative path in `base_dir`), the rest copied; writes `manifest.json` | the manifest dict |
| `decompress_checkpoint_dir(src_dir, dst_dir, base_dir=None)` (364) | restores, checking sizes and SHA-256 | `dst_dir` |

Errors: `ImportError` when safetensors (or torch) is needed and missing; `ValueError` for a directory that is not
one, a manifest of another format, an unsafe manifest path, a size or checksum mismatch, a missing `base_dir`;
`FileNotFoundError` for a missing listed file.

```python
from mlcodec.integrations import compress_checkpoint_dir, decompress_checkpoint_dir
compress_checkpoint_dir("checkpoint-1000", "checkpoint-1000.mlc", base_dir="checkpoint-0")
decompress_checkpoint_dir("checkpoint-1000.mlc", "restored", base_dir="checkpoint-0")
```

---

## 7. Framework hooks

Module `mlcodec.hooks`; all eight are exported from `mlcodec`. They add an mlcodec file next to what the trainer
saves; they do not replace the trainer's writer.

### `class LightningMLCodecCallback(path=None, path_fn=None, prev=None, threads=None, level=0, fsync=False, allow_pickle=False, restore=False, map_location=None, ref_dir=None, ref_coded=False)`
`mlcodec/hooks.py:36`. `on_save_checkpoint(trainer, pl_module, checkpoint)` writes the checkpoint dict to `path`
or to `path_fn(trainer, pl_module, checkpoint)`, coded against the previous save; returns `(file_bytes,
raw_bytes)`. `on_load_checkpoint(...)` with `restore=True` merges the last written file back into the dict.
`close()` drops references and scratch files. Raises `ValueError` if neither `path` nor `path_fn` is given, if
`path_fn` returns `None`, or if restore is requested after a save made without it; `TypeError` if the checkpoint
is not a mapping.

### `class HuggingFaceMLCodecCallback(path=None, path_fn=None, filename="model.fdls", base=None, threads=None, level=0, allow_pickle=False, update_base=True)`
`mlcodec/hooks.py:132`. `on_save(args, state, control, model=None, **kwargs)` writes `model.state_dict()` to
`path_fn(args, state)`, else `path`, else `<output_dir>/checkpoint-<step>/<filename>`. With `update_base` each
saved state becomes the next reference. `load_model(model, path=None, base=None, map_location="cpu",
strict=True)`. Raises `ValueError` when no model is passed.

### Distributed helpers

| function (`hooks.py` line) | does | returns |
|---|---|---|
| `save_fsdp_model(model, path, base=None, rank0_only=True, threads=None, level=0, allow_pickle=False)` (207) | materialises an FSDP full state dict and saves it; all ranks must call | `(file_bytes, raw_bytes)`, `(0, 0)` on other ranks |
| `load_fsdp_model(model, path, prev=None, map_location="cpu", strict=True, allow_pickle=False, rank0_only=False)` (226) | loads into an FSDP-wrapped model | `model` |
| `save_resharded_state(model, optimizers, path, base=None, threads=None, level=0, allow_pickle=False, full_state_dict=True, cpu_offload=True)` (306) | `torch.distributed.checkpoint.state_dict.get_state_dict`, saved as `{"model", "optimizer"}` | `(file_bytes, raw_bytes)`, `(0, 0)` on non-zero ranks with the defaults |
| `load_resharded_state(model, optimizers, path, prev=None, map_location="cpu", strict=True, allow_pickle=False, full_state_dict=True, cpu_offload=True, broadcast_from_rank0=False)` (334) | `set_state_dict`; `ValueError` if the file lacks `model` / `optimizer` | `set_state_dict`'s result |
| `save_deepspeed_resharded_model(checkpoint_dir, path, tag=None, exclude_frozen_parameters=False, base=None, threads=None, level=0, allow_pickle=False)` (376) | DeepSpeed's ZeRO-to-FP32 converter, then save; master weights only | `(file_bytes, raw_bytes)` |
| `load_deepspeed_resharded_model(model, path, prev=None, map_location="cpu", strict=True, allow_pickle=False)` (399) | `model.load_state_dict` | its result |

`ImportError` when the framework API is missing (FSDP, DCP needs PyTorch 2.2+, DeepSpeed).

```python
from mlcodec.hooks import HuggingFaceMLCodecCallback
trainer.add_callback(HuggingFaceMLCodecCallback(base=base_state_dict, level=1))
```

---

## 8. `mlcodec.replay`

See [Replay](../replay/README.md) for installation, a runnable example and the limits of recovery.
The full package exposes `mlcodec.replay`. The standalone package exposes `mlcodec_replay`.
Both use the same native libraries and step format.

### Persistent history

`Replay.create(path, optimizer, names=None, *, start_step=0, checkpoint_interval=100, level=1, threads=None)`
writes an initial base. `Replay.open(path, optimizer=None, names=None, *, branch="main", level=1, threads=None)`
reopens the branch tip, applying it immediately if an optimizer is supplied.

| Method | Behaviour |
|---|---|
| `record() -> int` | Call after backward in place of `optimizer.step()`. Run one update and return its step. |
| `restore(step=None) -> state` | Select a step, defaulting to the current tip. Restore the bound optimizer and clear gradients. |
| `diff(first, second, *, other_branch=None) -> dict` | Compare weights, optimizer tensors and counters without changing the selection. |
| `branch(step=None, name=None) -> str` | Create and select a branch, sharing earlier files. Default to the selected step. |
| `rollback(step=None) -> str` | Move the current branch tip to an earlier step. Return the backup branch holding its former history. |
| `branches() -> dict`, `checkout(name) -> state` | List branch tips or switch to one. Properties `name`, `step`, `head` identify the selection and branch tip. |

### Low-level API

A state maps each parameter name to NumPy arrays. `w` holds FP32 weights. Adam adds FP32
`m` and `v` together on the first update. SGD may include `buf` for momentum.
Recorder states include an Adam `step` array of shape `(1,)` with dtype float32 or float64.
The original base must supply the counter for each parameter before resuming Adam.
Supported recipes are `adamw_fused`, `adamw_fused32`, `adamw_foreach`, `sgd_fused` and `sgd_foreach`.

| Function or class | Behaviour |
|---|---|
| `TorchStepRecorder(optimizer, names=None, level=1, threads=None)` | Wrap AdamW, Adam without weight decay, or SGD. Use `state()` for the base. Call `before_step()` after processing gradients, then `save(path, fsync=False)` after one update. |
| `save_base(path, state, fsync=False) -> int` | Atomically write a NumPy archive and return its byte length. |
| `load_base(path) -> state` | Load a base with pickling disabled. |
| `restore(base, steps, threads=None) -> state` | Read a base path and apply consecutive step paths or byte strings in the supplied order. |
| `apply_state(optimizer, state, names=None)` | Validate names, parts and shapes, then restore parameters and optimizer tensors. Model buffers and optimizer settings are separate. |
| `scalars(kind, hp, step=None, first=False) -> ndarray` | Compute group constants. Pass the Adam count after this update, or `first=True` for SGD initializing a momentum buffer. |
| `replay(kind, sc, prev, g) -> dict` | Predict the updated FP32 arrays of one parameter on CPU. |
| `encode_step(kind, groups, prev, grads, new, level=1, threads=None) -> bytes` | Encode one step with `groups = [{"scalars": ..., "names": [...]}]`. |
| `save_step(path, kind, groups, prev, grads, new, level=1, threads=None, fsync=False) -> int` | Atomically write the step and return its byte length. |
| `load_step(src, prev, threads=None) -> state` | Accept a path or bytes. Unchanged tensors are shared with `prev`. Validation or checksum failures raise `DecodeError`. |
| `step_info(src) -> dict` | Validate the header and offsets without decoding payloads. |
| `choose_kind(candidates, meta, prev, grads, new, sample=65536) -> str` | Choose the recipe reproducing the most sampled values bit for bit. |

---

## 9. `mlcodec.rules`

Float data that was computed from whole numbers (MATH.md section 12). Not re-exported. The searches and rebuilds
run in C (`src_c/fdlr.c`, library `fdlr`, wrappers in `mlcodec/_fdlr.py`) when the library is built and in numpy
otherwise; `tests/test_rules_c.py` holds the two to the same whole numbers. Stream formats: `SPEC.md`.

| function | meaning |
|---|---|
| `encode(a, level=1, threads=None, noise=None, effort=1, forms=("grid", "rule", "ranks")) -> bytes` | one float32 / float64 array. Tries the decimal grid, the step rule (offset and plain form) and ranks, keeps the shortest; the values as ordered integers when nothing fits. `effort` 0: one pass, the form picked before coding; 1: the whole numbers coded as they are and as differences, the shorter kept; 2: also a search for repeated runs. `TypeError` for another dtype |
| `decode(blob, threads=None) -> ndarray` | the original array, from `encode` or `encode_each`. `ValueError` for a damaged stream (magic, version, lengths, CRC-32 of the rebuilt bytes) |
| `encode_each(a, ...) -> bytes` | every slice `a[i]` with its own rule, on a thread pool (a weather archive: one reference and step per hour and level) |
| `encode_table(a, level=1, threads=None, effort=1, explain=None) -> bytes`, `decode_table(blob, threads=None)` | a float64 table (rows, columns) of monitoring metrics: per column a constant, a decimal grid, a counter rate `n * 1000 / T` over the row's shared scrape window, a float-counter rate, or the column's own rule; rows that fit nothing are kept as they are (up to 3 % of a column). Needs the `fdlr` library |
| `encode_records(data, dtype, offset=0, level=1, threads=None, effort=1, explain=None) -> bytes`, `decode_records(blob, threads=None) -> bytes` | a file of fixed-size records laid out as the numpy structured `dtype` after `offset` header bytes: float fields through `encode`, whole-number fields divided by their common divisor, short byte fields as dictionary numbers. Needs the `fdlr` library |
| `encode_calibrated(img, gain, back=None, form="sdss", level=1, threads=None, effort=1, explain=None) -> bytes or None`, `decode_calibrated(blob, gain, back=None, threads=None) -> ndarray` | a calibrated float32 image as the whole detector counts it was computed from (`form` "sdss": `(n - back) * gain` with low mantissa bits dropped; "ratio": `n / gain`, e.g. GALEX intensity = counts / exposure). The calibration is not stored: give the same `gain` (one a column or one a pixel) and `back` to decode; a different one raises `ValueError`. None when under 97 % of the pixels are reproduced. `sky_image(grid, yinterp, xinterp)` builds an SDSS frame's sky from its ALLSKY grid |
| `detect(a, noise=None, max_bits=40) -> dict or None` | the step rule `{ref, step, form, nmin, n, corr, levels}`: `form` 0 is `T(ref + n*step)`, 1 is `T(n*step)`; `corr` in float steps, one per value or (`levels`) a table indexed by `n - nmin`. Verified by rebuilding `a` bit for bit. `None` for fewer than 16 values or 8 distinct ones, a non-finite value, or no grid. `noise` defaults to 1e-12 of the largest value for float64 and 1e-9 for float32. `detect_py` is the numpy reference |
| `grid(a) -> (m, M, g, base) or None` | the decimal grid `a == T((base + m*g) / M)`, M in 1 .. 1e9 times 1, 2 or 4; for float32 only while the whole numbers stay under 2^22 |
| `ranks(a, maxdict=None) -> (r, d) or None` | `a.ravel() == d[r]`, `d` the distinct values in the order of their bit patterns; `None` above `maxdict` (default a quarter of the values) |
| `median_residual(n2) / median_restore(r2)` | the 2-D median predictor (LOCO-I) on whole numbers and its inverse, for use with a coder that has no 2-D prediction of its own |
| `explain(a, noise=None) -> str` | one line: what was found, or that there is nothing |

```python
import numpy as np, mlcodec.rules as rules
a = (250.0 + (np.arange(4000) % 977) * 0.0017).astype(np.float32)
print(rules.explain(a))       # value = 249.99... + n * 0.0017..., n in 0..976 (10 bits of 32 stored); ...
blob = rules.encode(a)
assert rules.decode(blob).tobytes() == a.tobytes()
```

---

## 9a. `mlcodec.ints`

Integer and boolean arrays (MATH.md section 15). Added by commit `abd076b`; needs the `fdli` library. Not
re-exported from `mlcodec`.

| function (`ints.py` line) | meaning |
|---|---|
| `available() -> bool` (59) | whether the `fdli` library can be loaded |
| `encode(a, stride=None, threads=None, copy=True) -> bytes` (198) | `a`: an array of 8/16/32/64-bit integers or bools. `stride`: the row length of a grid; default the last dimension of an array with two or more dimensions, 0 for a plain sequence. Arrays above the piece size are cut into pieces (whole rows; $2^{20}$ values, $2^{22}$ when repeats are present, MATH.md 15.14) coded on `threads` threads. **`copy`** (new keyword, default `True`): `copy=False` **skips both the search for repeated runs and the longer pieces** (no `FDLZ` copy pieces, no `2^22` piece lengthening; rank `FDLR` pieces are still considered; MATH.md 15.10, 15.14); used with `copy=False` for `_res_pack` in `mlcodec/gguf_repo.py` — prediction residuals have no repeats worth it and the search costs time (MATH.md 13.3-13.4). `TypeError` for another dtype; `MemoryError` if the C encoder returns 0 |
| `decode(blob, dtype, shape, threads=None) -> ndarray` (224) | the array, bit for bit. `TypeError` for an unsupported dtype; `ValueError` for a wrong magic, a value count or piece layout that does not match `shape`, truncated or trailing bytes, a damaged piece, a checksum mismatch, or a bool array holding a value above 1. A checksum mismatch is decoder code -7 from a sub-stream (`fdli_decode` `hash64`, MATH.md 15.7); the outer CRC-32 fields of `FDLZ` / `FDLR` pieces are written but not checked (MATH.md 15.11, 15.13) |

```python
import numpy as np, mlcodec.ints as ints
ids = np.random.default_rng(0).integers(0, 50000, (300, 700))
blob = ints.encode(ids)                       # 411504 bytes for 1680000 (checked while writing this document)
assert ints.decode(blob, ids.dtype, ids.shape).tobytes() == ids.tobytes()
```

**Decode signature unchanged; `encode` gains `copy`.** `decode(blob, dtype, shape, threads=None) -> ndarray`
is the same as before; `encode(a, stride=None, threads=None, copy=True) -> bytes` adds the `copy` keyword (old
calls `encode(a, stride, threads)` are unaffected). The blob may contain, per piece, **copy pieces** (magic
`FDLZ`, a LITERAL / COPY parse) and **rank pieces** (magic `FDLR`, values renumbered by frequency with a stored
dictionary) in addition to plain `FDLI` pieces; the piece kind is read from the piece, not passed by the caller
(MATH.md section 15.10-15.14). **Old blobs still decode:** a `FDLJ` container holding only plain `FDLI` pieces
written before copy and rank pieces existed is read by the same `decode`; `_part_decode` falls back to
`fdli_decode` when a piece has no `FDLZ` / `FDLR` magic, and no container field changed. (This is checked in the
code: `_part_decode`, `_uncopy`, `_unrank`, `_piece`, `_plain`, `_copy`, `_rank`, `mlcodec/ints.py`.)
`copy=False` only restricts what `encode` writes; `decode` reads any piece kind regardless.

---

## 10. `mlcodec.versions`

Many fine-tunes of one base on one device (MATH.md section 14). Imports torch at module import; Triton is
optional. Not re-exported.

### `class VersionStore(model)`
`mlcodec/versions.py:268`. Moves every bfloat16 / float16 parameter of `model` into one flat buffer (each
parameter becomes a view). `VersionError` if the model has no such parameter or they sit on several devices.

| method | meaning |
|---|---|
| `add(name, source, verify=True) -> dict` | packs a version; `source` a state dict, a safetensors file, or a directory of `.safetensors` shards. Returns `info(name)`. `VersionError` if the name exists or a tensor's element count differs |
| `use(name, verify=False)` | switches the weights in place; `None` = the base. With `verify`, raises `VersionError` on a checksum mismatch |
| `info(name) -> dict` | `name`, `ladder`, `bytes`, `share_of_copy`, `other_tensors`, `missing` |
| `memory_bytes() -> int` | bytes held for all versions |
| `save(path)` | writes `MLCVERS1`; must be on the base |
| `VersionStore.load(model, path, verify=True)` (classmethod) | attaches saved versions to a model holding the same base; `VersionError` for any damage, a different layout or a different base |

`class VersionError(ValueError)` (`versions.py:36`).

```python
from mlcodec.versions import VersionStore
store = VersionStore(model)                      # model on its device, 16-bit parameters
print(store.add("instruct", "instruct/model.safetensors"))
store.use("instruct"); out = model.generate(...); store.use(None)
```

---

## 11. GGUF repo mode

Module `mlcodec.gguf_repo`. Needs `zstandard` and the `ggufq` library. Not re-exported.

### `pack(paths, out_path, threads=None, level=1, log=print, external=(), laws="predict", imatrix=None) -> dict`
`mlcodec/gguf_repo.py:390`. Packs the GGUF files of one repository into one `FDLGGUF1` container. `log` receives
one line per file. Returns `{"files": [per-file stats], "total_in", "total_out"}`. A file the strict parser
rejects is stored whole.

**`laws=` (`"predict"` default, or `"fast"`).** `predict` re-runs llama.cpp's own block-law search on the reference
and keeps the difference (`gq_lawpred2` + `gq_lawcond2`, scale search once a block); `fast` predicts a K-type block's
law from the search's starting point (`gq_lawcheap2`, one pass a sub-block; segment flag `lawp` 2; container version
7). `unpack` needs no flag. Measured figures: `research/codec_free/PREDICTION_cheaplaw.md`.

**`external=` (container version 6; MATH.md 13.8, 13.9).** `external` is a list of paths of GGUF files of
**another repository**: they are **named, not stored**, and used as prediction references. **An external file
may be a `.safetensors` file** (`_is_st`: path string lower-cased ends in `.safetensors`; `_st_tensors`; float
tensors `F32` / `F16` / `BF16` only, others fall into gaps; paired with packed tensors by measured content,
MATH.md 13.9) — e.g. the model's **original safetensors weights** (**upstream weights**). An `external` entry
that is also in `paths` is dropped; **basenames** must be unique across `paths + external` (`ValueError`). The container
`version` is **6 when `external` is non-empty after that, else 5**; with no external file a **version-5 container
is written, unchanged**. (Container version 7 adds integer-coded residuals `rc` / `lc`, `lawp` 2, and `pm` / `pc`; see
MATH.md and SPEC.md.) For an external file a manifest `files` entry is added: `name`, `size`, `sha256`,
**`"ext": 1`**, and `segs` = `[{"k": "ext", "len": n}, ...]`, the segment layout (gaps and tensors) of the
external file, lengths adding to `size`; **no bytes are stored**. A tensor of a packed file may then use an
external tensor three ways: as a **link** (`k: "link"`, same bytes); as a **seat coded against the external
tensor**; or, for a **non-seat quant**, coded against the external tensor **instead of the local seat** — for the
last, both are tried on a middle sample (`m = min(nblk, max(64, (1 << 18) // wpb))` blocks; `i0 = (nblk - m) //
2`; `wpb` weights per block; `nc` codes per block) and **the one that predicts more codes exactly wins** (strict
`hx > hs`; `gq_encode`; tie keeps the local seat). The **segment kind `"ext"`** marks those bytes. External files
are read while packing; nothing of them is written into the container.

`imatrix`: path of the importance-matrix file the quants were made with (llama.cpp's GGUF format, `<model>-imatrix.gguf` or
`<model>.imatrix.gguf`, or its older binary format, `imatrix.dat` or `<model>.imatrix`). It is kept inside the container. With it, tensors made
by ggml's importance-matrix search (Q4_K, Q5_K, Q6_K, Q3_K, Q2_K, IQ4_NL, IQ4_XS, Q4_0, Q5_0, Q4_1, Q5_1 and the
repacked Q4_0 types) have their law, and for the 32-weight types their codes, predicted by that search
(docs/MATH.md 13.11). A file that is not such a matrix raises `ValueError`; a matrix that does not fit a tensor is
simply not used for it. `unpack` needs no argument for it.

Codebook tensors (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) and IQ4_NL / IQ4_XS tensors whose float source is at hand are re-quantised exactly
(docs/MATH.md 13.12): with the matrix for importance-matrix files, without one for IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS
of static files. Nearly nothing of such a tensor is stored, but packing and rebuilding run ggml's search again (3-10 MB/s of
those tensors on 8 laptop threads). `laws="fast"` keeps the faster, larger codebook coding.

Quant types predicted: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS,
IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, and the repacked Q4_0 / IQ4_NL types. Other types are stored with zstd.

### `unpack(container, out_dir, names=None, threads=None, log=print, external=()) -> list[str]`
`mlcodec/gguf_repo.py:702`. Rebuilds all files, or those in `names` (plus, temporarily, the files they depend
on). Returns the paths written. Raises `ValueError` for a container that is not `FDLGGUF1` **version 5, 6 or 7**,
any inconsistent manifest entry, a stream of the wrong length, or a rebuilt file whose SHA-256 does not match.

**`external=` (MATH.md 13.8).** For a version-6 container, the reader supplies the external files (matched by
**basename**); a missing one is refused; **each is checked by `size` and `sha256` before use**; a different file
under the same name is refused. **An external file is never written, never deleted, and cannot be asked for as
an output** (`names`, `ValueError`); it is only read. Rebuilding order: segments stored on their own; then
**files coded against an external file first** (and dictionary-compressed gaps), then segments predicted from a
local seat; then links. Helper packed files pulled in are removed; externals are not.

### `rank_external(path, candidates, threads=None, tensors=8) -> list[tuple[float, str]]`
`mlcodec/gguf_repo.py:540`. **Which candidate file (of another repository) is the nearest relative** of the
quantised GGUF `path`? `path` must be a GGUF file the strict parser accepts (`ValueError` otherwise). For the
`tensors` largest quantised tensors of `path`, per candidate, on a sample from the middle (`m =
min(nblk, max(64, (1 << 18) // wpb))` blocks, `m * wpb` weights), **the share of codes predicted exactly** (count
of zero residuals / total; `gq_encode`) is measured; a tensor a candidate lacks counts as nothing predicted.
Returns `[(share, candidate)]`, **best first**. Candidates are read but not modified; nothing is packed.
**Warning: a model card's `base_model` is not a reliable guide** (measured: a fine-tune of a QAT checkpoint names
the plain base; against the plain base its file costs 72 % of its size, against a sibling fine-tune of the same
QAT base 7 %); pick a reference with `rank_external`. (MATH.md 13.8.)

Other public names in the module, used by the tests and by the pack path: `codes_of(cb, ty)`, `code_bytes(q, ty)`
(codes to and from code bytes), `predict(law_blocks, ref, ty)` (a numpy predictor that needs the optional `gguf`
package; not used by `pack` / `unpack`), `deinterleave` / `interleave` (the repacked `Q4_0_4_4`-style layouts),
`float_bits(ref32, ty)`, and the tables `BLOCK`, `FINE`, `INTERLEAVED`.

### `mlcodec.gguf_parse.parse(buf) -> dict`
`mlcodec/gguf_parse.py:62`. Strict GGUF reader (versions 2 and 3) for untrusted files: returns `version`,
`alignment`, `data_start`, `tensors = [(name, type, n_elements, abs_offset, n_bytes, first_dim)]`. Raises
`gguf_parse.Malformed` (a `ValueError`) on any violated bound.

```python
from mlcodec import gguf_repo
st = gguf_repo.pack(["m-f16.gguf", "m-Q4_K_M.gguf", "m-Q8_0.gguf"], "m.fdlg")
gguf_repo.unpack("m.fdlg", "out", names=["m-Q4_K_M.gguf"])
```

---

## 12. Command line

Installed as `mlcodec` (`pyproject.toml:21-22`), or `python -m mlcodec` (`mlcodec/__main__.py`).

| command | arguments | does |
|---|---|---|
| `compress FILE` | `-b BASE`, `-o OUT`, `--compact` or `--storage MB_PER_S`, `-t N` | safetensors to `.fdlt` |
| `decompress FILE` | `-b BASE`, `-o OUT`, `-t N` | back to safetensors; refuses to overwrite without `-o` |
| `check FILE` | `-b BASE`, profile flags | compress, decompress, compare SHA-256, print sizes and speeds; exit status 1 if not identical |
| `info FILE` | | format, counts and sizes of an `FDLT0001`, `FDLS0001`, `FDL4STRM` or `FDLT2CKP` file |
| `tensors FILE` | | lists the tensor paths of an `FDLT2CKP` file |
| `tensor FILE --path P` | | decodes one tensor and prints its dtype, shape and a BLAKE2b hash |
| `stream-compress FILE [OUT]` | `--dtype`, `--shape 4096x4096`, `--ref`, `--block-values`, `--compact` | raw file to `FDL4STRM`; `--storage` is rejected |
| `stream-decompress FILE [OUT]` | `--ref` | back to a raw file |

`python -m mlcodec.gguf_repo pack OUT.fdlg FILE.gguf [FILE.gguf ...]` and
`python -m mlcodec.gguf_repo unpack OUT.fdlg DIR [NAME ...]` (`mlcodec/gguf_repo.py:758-765`).

The C self-test program (built with `-DFDL4_MAIN`, `src_c/fdl4.c:1084-1144`):
`fdl4 W target ref|- [threads] [reps] [level] [damaged-input trials]`; prints size, speeds, a hash of the coded
bytes and `BIT-EXACT`; exit status 3 on any failure, 4 if a damaged input decoded silently wrong.

---

## 13. Exported C functions

All take and return little-endian data in caller-owned buffers. None keeps global state except a pool of working
memory (`fdl4`) and lazily filled constant tables (`ggufq`, `fdli`).

### 13.1 `fdl4` (`src_c/fdl4.c`)

| function | meaning |
|---|---|
| `size_t fdl4_bound(int W, size_t n)` (1005) | size of the output buffer the encoder needs for `n` values of width `W` |
| `size_t fdl4_encode3(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads, int level, double kb)` (1013) | encodes. `ref` may be NULL. `level` 0, 1, 2. `kb > 0` selects `auto` (thread-nanoseconds per stored byte). Returns the stream length, 0 on error (bad `W`, NULL `out`, `kb` negative or NaN, `cap` too small, out of memory) |
| `size_t fdl4_encode2(W, target, ref, n, out, cap, threads, level)` (1025) | `fdl4_encode3` with `kb = 0` |
| `size_t fdl4_encode(W, target, ref, n, out, cap, threads)` (1026) | `fdl4_encode3` with level 0 |
| `int fdl4_decode2(int W, const void *in, size_t inlen, const void *ref, void *out, size_t n, int threads)` (1031) | decodes into `n` values. `W` = the width the output buffer was sized for, 0 = take it from the stream. Returns 0, or 1 (not a known fdl4 stream), 2 (value count / block size), 3 (width or index), 4 (damaged block), 5 (checksum). Safe on arbitrary input |
| `int fdl4_decode(in, inlen, ref, out, n, threads)` (1044) | `fdl4_decode2` with `W = 0` |
| `uint64_t fdl4_hash64(const void *data, size_t len)` (1045) | the block checksum |
| `int fdl4_predict(int kind, const void *ref, void *out, size_t n, double c, int steps, int has_floor, float floor)` (1055) | a predicted reference: kind 0 `pow`, 1 `mul32`, 2 `fma`. Returns 0, or 1 for arguments that make no sense |
| `int fdl4_cpu_level(void)` (1077) | 1 if the AVX2 / BMI2 loops are in use |
| `void fdl4_trim(void)` (1082) | frees the pooled working memory |

```c
size_t cap = fdl4_bound(32, n);
uint8_t *buf = malloc(cap);
size_t len = fdl4_encode3(32, target, ref, n, buf, cap, 4, 1, 0.0);
if (!len || fdl4_decode2(32, buf, len, ref, back, n, 4)) abort();
```

### 13.2 `mlreplay` (`src_c/replay.c`)

All arrays are float32 of length `n`. The Python wrapper always passes separate output arrays; the C source does
not say whether an output may alias an input, and I did not test it.

| function | scalars |
|---|---|
| `void mlr_adamw_fused(size_t n, const float *w, const float *m, const float *v, const float *g, const double *sc, float *wo, float *mo, float *vo)` (32) | 8 doubles: `lr*wd, beta1, 1-beta1, beta2, 1-beta2, eps, bias_correction2_sqrt, step_size` |
| `void mlr_adamw_fused32(..., const float *sf, ...)` (51) | the same 8 as floats |
| `void mlr_adamw_foreach(..., const float *sf, ...)` (66) | 7 floats: `1-lr*wd, 1-beta1, beta2, 1-beta2, bias_correction2_sqrt, -(lr/bias_correction1), eps` |
| `void mlr_sgd_fused(size_t n, const float *w, const float *b, const float *g, const double *sc, float *wo, float *bo)` (82) | 6 doubles: `lr, momentum, 1-dampening, weight_decay, nesterov, first`; `b` may be NULL when momentum is 0 |
| `void mlr_sgd_foreach(..., const float *sf, ...)` (99) | the same 6 as floats |
| `int mlr_version(void)` (114) | 2 |

### 13.3 `ggufq` (`src_c/ggufq.c`)

`t` is a ggml type id; `blocks` is `nblk` blocks of that type; `ref` holds the reference values, one float32 per
weight. Every function returns -1 for an unsupported type.

| function | meaning |
|---|---|
| `int gq_info(int t, int *out4)` (56) | block bytes, weights per block, codes per block, largest code |
| `void gq_init(void)` (255) | fills the IQ3_S table; call once before threads start |
| `int64_t gq_encode(int t, const uint8_t *blocks, int64_t nblk, const float *ref, int16_t *res)` (295) | residuals of the codes against the prediction; returns the number of zero residuals |
| `int gq_decode(int t, uint8_t *blocks, int64_t nblk, const float *ref, const int16_t *res)` (306) | writes the code bytes into blocks that already hold their law bytes |
| `int gq_dequant(int t, const uint8_t *blocks, int64_t nblk, float *out)` (317) | block values |
| `int gq_nlaw(int t)` (358) | number of canonical law integers per block, 0 if the law is not predicted |
| `int gq_nhead(int t)` (783) | how many of them (d, dmin) come before the scales |
| `int gq_lawget(int t, const uint8_t *blocks, int64_t nblk, uint16_t *out)` (754) | law bytes to canonical integers |
| `int gq_lawput(int t, uint8_t *blocks, int64_t nblk, const uint16_t *in)` (761) | the inverse |
| `int gq_lawpred(int t, const float *ref, int64_t nblk, uint16_t *out)` (768) | the law the quantiser's search gives for the reference values |
| `int gq_lawcond(int t, const float *ref, int64_t nblk, uint16_t *v)` (776) | fills the scale integers of `v` given the head integers already in `v` |
| `int gq_lawpred2(int t, const float *ref, int64_t nblk, uint16_t *out, float *sm)` | as `gq_lawpred`, and also the sub-block scales/mins the search found in `sm` (32 floats a block); `gq_lawcond2` then needs no second search; bit for bit the same law; `lawp` 1 |
| `int gq_lawcheap2(int t, const float *ref, int64_t nblk, uint16_t *out, float *sm)` | the cheap prediction (`law_cheap_sm`): law from the search's starting point, one pass a sub-block; `lawp` 2 (`laws="fast"`); `research/codec_free/PREDICTION_cheaplaw.md` |
| `int gq_lawcond2(int t, const float *sm, int64_t nblk, uint16_t *v)` | `gq_lawcond` from the stored search results `sm` instead of re-reading the reference |

### 13.4 `fdli` (`src_c/fdli.c` as of commit `3f7391a`, stream version 2)

| function | meaning |
|---|---|
| `size_t fdli_bound(size_t n, int w)` (402) | output buffer size: `48 + n*w + 64` |
| `size_t fdli_encode(const void *src, size_t n, int w, int is_signed, size_t stride, void *out, size_t cap)` (432) | `w` = 1, 2, 4 or 8 bytes per value; `stride` = row length, 0 (or a value not below `n`) for a plain sequence. Returns bytes written, at most `48 + n*w`; 0 on failure (bad `w`, `cap` below the bound, out of memory) |
| `int fdli_decode(const void *in, size_t inlen, void *dst, size_t n, int w)` (477) | 0, or: -1 header does not match `n`, `w` or the version; -2 raw size; -3 inconsistent header fields; -4 out of memory; -5 damaged block; -6 trailing or missing bytes; -7 checksum of the decoded values does not match |

```c
size_t cap = fdli_bound(n, 4);
uint8_t *buf = malloc(cap);
size_t len = fdli_encode(ids, n, 4, 1, row_length, buf, cap);      /* int32 grid */
if (!len || fdli_decode(buf, len, back, n, 4)) abort();
```
