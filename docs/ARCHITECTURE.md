# Architecture

See the [Python modules](../mlcodec/), [native code](../src_c/) and [format specification](../SPEC.md).

Extended mathematical sections 13.8–13.12 and 15.10–15.14 refer to the [expanded derivations](https://github.com/sofffik/mlcodec/blob/v0.2.12/docs/MATH.md). Historical evidence paths refer to the [v0.2.12 archive](https://github.com/sofffik/mlcodec/tree/v0.2.12), including [research](https://github.com/sofffik/mlcodec/tree/v0.2.12/research), [benchmark outputs](https://github.com/sofffik/mlcodec/tree/v0.2.12/benchmarks/results) and [discrepancy notes](https://github.com/sofffik/mlcodec/blob/v0.2.12/docs/DISCREPANCIES.md).

How the pieces fit: what turns a tensor, a file or a repository into bytes and back, which container holds what
and where it is specified, how threads and memory are used, and how the libraries are built. The mathematics of
each stage is in [MATH.md](MATH.md); signatures are in [API.md](API.md).

## 1. Components

```text
                         Python package mlcodec/                               C libraries (src_c/)
 +-------------------------------------------------------------------+     +-------------------------+
 | __init__.py   compress / decompress, save_state / load_state,     | --> | fdl4.c + fdl4_tpl.h     |
 |               stream_*, thread pool, FDLS0001, FDL4STRM           |     |   -> fdl4 (.dll/.so)    |
 | torch_ckpt.py torch_save / torch_load, prediction, references     | --> |   coder, checksum,      |
 | st.py         safetensors <-> FDLT0001                            |     |   fdl4_predict          |
 | integrations.py, hooks.py   adapters over the three above         |     +-------------------------+
 | rules.py      whole-number front end, FDLRULE1                    | --> fdlr, fdli, fdl4
 | replay.py     step files MLRSTEP1                                 | --> | replay.c -> mlreplay    |
 | versions.py   ladder + GPU kernels, MLCVERS1                      |     (torch / Triton, no C)
 | gguf_repo.py  repo container FDLGGUF1                             | --> | ggufq.c + ggufq_tables.h|
 | gguf_parse.py strict GGUF reader                                  |     |   -> ggufq              |
 | _ggufq.py     ctypes wrapper of ggufq                             |     +-------------------------+
 | __main__.py   command line                                        |     | fdli.c -> fdli         |
 +-------------------------------------------------------------------+     |   integer coder         |
                                                                           +-------------------------+
```

`mlcodec/ints.py` (added by commit `abd076b`, not in the diagram) is the ctypes wrapper of `fdli`;
`torch_ckpt.py` calls it for integer and boolean tensors and `rules.py` for the whole numbers.

The Python layer reaches C through `ctypes` only (`mlcodec/__init__.py:27-39`, `mlcodec/replay.py:42-59`,
`mlcodec/_ggufq.py:14-40`). There is no extension module and no use of the Python C API; one wheel serves every
Python 3 on a platform (`setup.py:1-3`, `36-39`). Libraries are looked for in `$FDL4_LIB_DIR`, then
`mlcodec/_lib/`, then `mlcodec/`.

`fdl4_tpl.h` is included twice by `fdl4.c`, with `FD_W` = 16 and 32 (`src_c/fdl4.c:206-212`), and generates the
block coders `enc_block16/32`, `dec_block16/32`, the mode-13 coders and the fast emitters. Everything else
(wrappers, passes, threading, the stream) is in `fdl4.c`.

## 2. Data flow

### 2.1 One tensor

```text
compress(a, ref)                               decompress(blob, dtype, shape, ref)
  _as_numpy: contiguous bit patterns             _check_blob: header vs dtype/shape (before any C)
  fdl4_bound -> thread-local output buffer       allocate output
  fdl4_encode3(W, a, ref, n, out, cap, T, lv, kb)  fdl4_decode2(W, blob, len, ref, out, n, T)
     split into blocks of 2^20 values                per block: bounds, decode, checksum
     per block: enc_job -> enc_one -> enc_coded      rc != 0 -> DecodeError
     blocks placed in block order
  copy out[:len] to bytes
```

Inside `enc_coded` (`src_c/fdl4.c:809-848`) a block goes through the decision tree of MATH.md section 5.6 and ends
in one of the block forms of MATH.md section 3.2.

### 2.2 Many tensors (a state dict, a checkpoint, a safetensors file)

`save_state`, `torch_save` and `compress_file` build a *plan* (one footer entry and one encode job per tensor) and
pull payloads from `_encode_stream` (`mlcodec/__init__.py:194-210`):

- a tensor of at most one block (2^20 values) is coded on **one** thread, and many such tensors run in parallel
  on a `ThreadPoolExecutor` (the C calls release the GIL because `ctypes.CDLL` does);
- a larger tensor is coded alone with the codec's own block threads;
- small tensors are grouped into windows of 256 MB of raw data so that results are consumed before more are
  queued (`_WINDOW`, `mlcodec/__init__.py:181`);
- payloads are written in plan order, so the file layout does not depend on thread timing.

Loading mirrors this with `_decode_stream` (`mlcodec/__init__.py:211-226`).

`torch_save` adds, per tensor, in a generator that is consumed lazily (`mlcodec/torch_ckpt.py:566-582`):
memory-identity check (`kind: "same"`), integer tensors viewed as words, reference lookup by path, conversion of a
reference of another float type, candidate predictions, and the replacement of the reference by a predicted one.
A GPU tensor is brought to the CPU only when its turn comes.

### 2.3 A checkpoint series

`TorchCheckpointWriter` (`mlcodec/torch_ckpt.py:1182-1235`) and `CheckpointWriter` keep the previous checkpoint as
the reference of the next save. The reference lives in one of three places: a clone in memory, a raw memory-mapped
scratch file (`_DiskRef`, `torch_ckpt.py:1096-1179`), or coded (`_CodedRef`, `torch_ckpt.py:970-1093`: a few large
buffers in memory or one scratch file, each tensor decoded when the next save reads it, with a least-recently-used
cache of decoded tensors).

`mlcodec.replay` is a different series format: each step file needs the *state* before it (not the file), and a
chain starts from a full checkpoint.

### 2.4 A raw file larger than memory

`stream_compress` (`mlcodec/__init__.py:276-340`) reads one block, encodes it as a complete one-block fdl4 stream,
and stores only the block payload plus two BLAKE2b digests in the container index. `stream_decompress` rebuilds a
one-block header around each payload and calls the ordinary decoder. One block in memory at a time; one thread.

### 2.5 A GGUF repository

```text
pack(paths)                                          unpack(container, out_dir, names)
  parse every file (gguf_parse, strict)                read and validate the manifest (untrusted)
  choose one seat per (tensor name, element count)     close the set of files needed (links, seats, dictionary)
  order files: the one holding most seats first        pass 1: segments stored on their own (all seats)
  per file, per segment:                               pass 2: dictionary gaps, segments predicted from a seat
     gap (header, padding)   -> zstd (+ dictionary)    pass 3: links
     identical tensor        -> link                   sha256 of every requested file
     seat                    -> fdl4 (float) / zstd    remove helper files that were not requested
     float vs seat           -> XOR + zstd, or fdl4
     quant vs seat           -> ggufq: codes residual, law residual -> integer coder or zstd (rc / lc)
                                (codebook types: sign / shift codes + rank codes; with a matrix: ggml's matrix search)
     anything else           -> zstd
  manifest (JSON) + blob table at the end
```

`mlcodec/gguf_repo.py`, `pack` / `unpack`. Files are memory-mapped; quantised tensors are processed in chunks
of 2^15 blocks (`CHUNK`, `gguf_repo.py:23`).

**Residual coding** (`_code_quant`, `_res_pack`, `_res_unpack`; MATH.md 13.3-13.4): code residuals and law
residuals are zigzag streams (`gq_zig`; 32-bit zigzag for law), `uint8` or `uint16` (`wide` / `lwide`), coded
with `mlcodec.ints` `copy=False`, or zstd -9 when that is smaller; code residuals under 2^20 values and law
residuals are tried both ways, smaller kept. **`q`-segment flags `rc` and `lc`**: `rc` = 1 marks an integer-coded
code-residual stream (`res`), `lc` = 1 marks an integer-coded law-residual stream (`law`, with `lawp` = 1);
**a `q` segment without `rc` / `lc` reads as zstd, so containers without them read as before**
(`s.get("rc")` / `s.get("lc")`, `_res_unpack`; the flags are not required by `_validate`).

**External references** (`pack(..., external=...)`, MATH.md 13.8-13.9; `unpack(..., external=...)`): external
files are named, not stored; `_tensors` reads GGUF (strict) **or `.safetensors`** (`_is_st`, `_st_tensors`,
float `F32` / `F16` / `BF16` only); a safetensors external file is paired with packed tensors by measured
content (`_pair`, `pm` / `pc`, MATH.md 13.9); `fx` / `q` segments referencing an external file carry
**`rf` / `rs` / `rt`** into the external manifest entry; a reference whose rows are in another order adds
**`pm`** (zstd'd uint32 row order blob index) and **`pc`** (row length); externals are re-supplied by the reader
and checked by size + sha256.

#### Segment fields of a predicted quant (`k: "q"`), container version 7

Every quant segment names its seat (`rf`, `rs`, `rt`) and holds the blobs `law` and `res`. The other fields say how
the two were coded; a reader that does not know a value refuses the container (`_validate`).

| field | meaning |
|---|---|
| `lawp` | how the law is coded: 0 raw law bytes (zstd); 1 difference against the plain search; 2 against the search's starting point (`laws="fast"`); 3 codebook law against `c * max\|x\|` (with `ld`, `lk`); 4 against ggml's importance-matrix search (needs the container's `imatrix`); 5 against the plain search of a build with fused products |
| `fz` | hex mask of the fused products of the quantiser's build (with `lawp` 4 or 5; absent = none) |
| `lc`, `lwide` | the law differences are an integer-coder stream / 16-bit wide |
| `rc`, `wide` | the same for the code residuals |
| `cq` | hex: the codes of Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 are predicted with the quantiser's unrounded scale (bit 63), with the fused `x * id + c` (bit 62) |
| `cw` | the codes of a matrix-made Q4_0 / Q5_0 / Q4_1 / Q5_1 tensor are predicted as the integers of ggml's matrix search (with `lawp` 4) |
| `cb` | codebook coding (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M): `sg` = sign (or shift) codes, `res` = rank codes; `sc` marks `sg` as an integer-coder stream. An IQ3_S segment without `cb` is the older residual coding and is still read |
| `cx` | the tensor is re-quantised exactly (all seven codebook types, IQ4_NL, IQ4_XS; MATH 13.12): 1 = ggml's matrix search with the container's `imatrix`, 2 = its search without a matrix (IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS). The segment has no `law`; `res` is the patch list: uint32 count, uint32 block indices (increasing), then for each listed block stored XOR re-computed bytes; zstd |
| `gz` | hex mask of the fused products inside the codebook quantiser routines (with `cx`; `fz` holds the shared ones) |
| `h16` | the reference floats pass through fp16 before the quantiser runs (the uploader quantised an F16 file) |
| `ld`, `ldc`, `lk` | codebook law (`lawp` 3): the stream of `d` differences, its coder flag, the fitted constant |
| `ilv` | repacked type (Q4_0_4_4 ...): rows per group, interleave size, XOR |
| `pm`, `pc` | row order against an upstream tensor |
| `ne0` | row length of the tensor (the matrix is one value per column) |

The manifest may hold `imatrix`: `{name, size, sha256, b}`, the importance-matrix file as given to `pack`, zstd in
blob `b`. `unpack` checks its size and sha256 before any segment that needs it. The packer decides per tensor, on
the first chunk of 2^15 blocks, which search, which build mask and which code arithmetic reproduce the stored
blocks best; later chunks use that choice. A wrong choice costs bytes, never exactness: the reader runs what the
segment names.

When decoding stops early on a code no encoder writes and outside files were given, `unpack` checks them and
reports the wrong one (`_external_mismatch`); partly written outputs are removed.

### 2.6 Versions on a GPU

`VersionStore` moves the model's 16-bit parameters into one flat int16 buffer on the device; a version is a set
of packed streams on the same device; a switch is a few kernel launches over the flat buffer
(`mlcodec/versions.py:216-244`). Packing runs on the host in chunks of 2^24 values.

## 3. Containers and where each is specified

| magic | written by | holds | specified in |
|---|---|---|---|
| `FDL4` | `fdl4_encode3` | one tensor: header, block index with checksums, blocks | `SPEC.md` "fdl4 bitstream"; MATH.md sections 3-8 |
| `FDLS0001` | `save_state` | flat dict of tensors; JSON footer | `SPEC.md` |
| `FDLT0001` | `compress_file` | a safetensors file: its header verbatim, coded tensors, JSON footer | `SPEC.md` |
| `FDLT2CKP` v2 | `torch_save` | nested object: metadata blob (JSON or pickle), tensors, JSON footer with schema | `SPEC.md` |
| `FDL4STRM` v1 | `stream_compress` | one tensor, block by block, 48-byte header and 48-byte index entries with BLAKE2b digests | `SPEC.md` |
| `MLRSTEP1` | `mlcodec.replay` | one optimizer step: JSON header + BLAKE2b-64, then per tensor a gradient stream and correction streams | `SPEC.md`; `mlcodec/replay.py`, MATH.md 11.2 |
| `MLCVERS1` | `VersionStore.save` | versions of one base: JSON header + BLAKE2b-64, then per version its streams with a BLAKE2b-128 digest | `SPEC.md`; `mlcodec/versions.py` |
| `FDLRULE1` | `rules.encode` | one float array as rule + integer streams + CRC-32 (version 3; 1, 2 read) | `SPEC.md`; `mlcodec/rules.py` |
| `FDLGGUF1` v5 | `gguf_repo.pack` | a repository: magic, blobs, JSON manifest, its length (u64), magic again | `SPEC.md`; `mlcodec/gguf_repo.py`, `_manifest`, `_validate`. Version 5 written when no external file is given |
| `FDLGGUF1` v6 | `gguf_repo.pack(..., external=...)` | version 5 plus **references from another repository** (MATH.md 13.8-13.9): a manifest `files` entry `{"name", "size", "sha256", "ext": 1, "segs": [{"k": "ext", "len": n}, ...]}` per external file (named, not stored; lengths add to `size`; an external file may be a **`.safetensors`** file, `_st_tensors`, float `F32` / `F16` / `BF16` only); segments of stored files may use **segment kind `"ext"`** (a tensor coded against / linked to an external tensor); version-5 containers are unchanged and still read | `SPEC.md`; `mlcodec/gguf_repo.py`, `pack`, `_validate`, `unpack(..., external=...)` |
| `FDLGGUF1` v7 | `gguf_repo.pack` | version 5/6 plus integer-coder residuals and law forms: `q` segments may carry **`rc` / `lc`** (integer-coded residuals; absent = zstd), **`lawp` 2** (K-type law from the search starting point, `laws="fast"`), **`pm` / `pc`** (stored row order of a permuted reference); rejected in older containers; `_validate` reads 5, 6, 7 | `SPEC.md`; `mlcodec/gguf_repo.py`, `_res_pack`, `_lawfull`, `_validate` |
| `FDLI` v3 (also reads v2) | `fdli_encode` | one integer array: 48-byte header with a checksum, block lengths, blocks | `SPEC.md`; `src_c/fdli.c`, MATH.md 15.2 |
| `FDLJ` | `mlcodec.ints.encode` | an integer array as pieces of 2^20 values (2^22 when repeats are present, MATH.md 15.14), each an `FDLI` stream, a copy piece `FDLZ`, or a rank piece `FDLR` | `SPEC.md`; `mlcodec/ints.py`, `encode` / `decode`; MATH.md 15.2, 15.10-15.14 |
| `manifest.json` | `compress_checkpoint_dir` | a directory of files, each compressed or copied, with SHA-256 | `mlcodec/integrations.py:303-361` |

Common convention of the three footer formats: the file ends with the UTF-8 JSON footer followed by its length as
a little-endian u64 (`SPEC.md` "Common footer convention").

## 4. Threading model

**Inside one `fdl4` call** (`src_c/fdl4.c:956-1003`). `run` creates up to 256 OS threads for the call (clamped to
the number of blocks) and joins them; there is no persistent thread pool in C. Each thread loops: take the next
block index from an atomic counter, code the block into its own buffer, then wait (spinning with a yield) until
all earlier blocks have been placed, and append its block (`fdl4.c:975-981`). This is what makes the output
independent of thread count and timing. With one thread the block is coded straight into the output
(`fdl4.c:969-973`). The first error wins through a compare-and-swap on a shared flag (`fdl4.c:232-234`); the
decoder's threads write disjoint ranges of the output.

**Across tensors** (Python). One `ThreadPoolExecutor` per distinct thread count, kept for the life of the process
(`mlcodec/__init__.py:180-185`). A second pool serves `fdl4_predict` on large tensors
(`mlcodec/torch_ckpt.py:457-464`), split at multiples of 4096 values.

**GGUF.** `_ggufq` splits the block range into parts of at least 256 blocks and runs the C function on each part
in a short-lived `ThreadPoolExecutor` (`mlcodec/_ggufq.py:55-72`). zstd uses its own threads for large gaps
(`gguf_repo.py:406`).

**Not threaded:** `FDL4STRM`, `mlreplay` (one thread per call; the caller may call it per tensor), `mlcodec.rules` (numpy),
a single `fdli` call. `mlcodec.ints` runs one `fdli` call per piece of $2^{20}$ values ($2^{22}$ when repeats are
present, MATH.md 15.14) on a short-lived thread pool (`mlcodec/ints.py`, `encode` / `decode`).

**Re-entrancy.** `fdl4` has no global state apart from the pool of working memory, guarded by a spin lock
(`fdl4.c:912-918`), and the cached CPU-feature flag (`fdl4.c:36-52`, atomic). Calls from different threads are
allowed (`fdl4.c:9`).

## 5. Memory use

Figures below are computed from the allocation sizes in the source, not measured.

**`fdl4` working memory** (`res_take`, `fdl4.c:927-953`): one `Res` per running thread, kept in a pool between
calls and released by `fdl4_trim()`. For a block class of $c$ values ($c$ = the block size rounded up to a power of
two, at least 2^14, at most 2^20):

- fixed tables in `Scratch`: about 3 MB (`fdl4.c:89-92`: histograms, 256 x 256 encoder entries, 256 decode
  tables);
- decoding: about $19\,c$ bytes of buffers (symbols, two 16-bit scratch arrays, a $5c$ byte temporary, two $4c$
  value buffers, bitmaps, indices);
- encoding adds about $15.5\,c$ bytes (contexts, rANS words, the per-thread output block of
  `blk_bound(32, c)` $\approx 6.25\,c$, eight lane buffers, dictionary histogram);
- `auto` adds another $6.25\,c$ for the alternative block (`fdl4.c:961`).

So a thread coding full blocks holds roughly 22 MB when decoding and 38-45 MB when encoding.

**Output buffer.** `fdl4_bound` is about $6n$ bytes for 32-bit data and $4n$ for 16-bit data, i.e. 1.5 to 2 times
the raw tensor; the Python layer keeps one such buffer per thread (grown, never shrunk, until `trim()`;
`mlcodec/__init__.py:124-128`). For a tensor of several GB this is the dominant transient allocation of a save.
The streaming path avoids it by working one block at a time.

**Between saves.** A writer holds its reference: a full copy (default), nothing but page cache (`ref_dir`), or the
coded size (`ref_coded`); STATUS.md gives 1.18x to 0.02x of a checkpoint for `ref_dir` (measured, round 47).

**GGUF.** Input files are memory-mapped; per quantised tensor the residual and law streams are accumulated in
memory before coding (integer coder `mlcodec.ints`, or zstd; `gguf_repo.py`, `_code_quant`, `_res_pack`), i.e. a
few bytes per weight of the tensor being coded.

**Versions.** Host packing needs the int16 difference of the whole model ($2n$ bytes) plus chunk temporaries; the
device holds the flat base buffer ($2n$ bytes) plus each version's streams.

**`fdli`.** Encoder and decoder each hold one array of $8(n+1)$ bytes plus about 4 MB of block buffers and
tables (`fdli.c:391-399`, `439`, `492`). `mlcodec.ints` codes pieces of $2^{20}$ values ($2^{22}$ when repeats
are present, MATH.md 15.14), so at most $2^{22}\cdot 8$ bytes of values per thread plus that piece's output
buffer; copy mode (`_copy`, `fdli_lz_parse_opt`) allocates further piece-sized scratch arrays.

## 6. Build

`build_lib.py` compiles each C file to a shared library in `mlcodec/_lib/` and removes anything else from that
folder. `setup.py` runs it from `build_py` and tags the wheel `py3-none-<platform>`.

| library | source | flags |
|---|---|---|
| `fdl4` | `src_c/fdl4.c` (includes `fdl4_tpl.h`) | `-O3 -ffp-contract=off` |
| `mlreplay` | `src_c/replay.c` | `-O2 -ffp-contract=off -fno-fast-math`, plus `-mfma` on x86-64 |
| `ggufq` | `src_c/ggufq.c` (includes `ggufq_tables.h`) | `-O2 -ffp-contract=off -fno-fast-math`, plus `-mfma` on x86-64 |
| `fdli` | `src_c/fdli.c` | `-O3` |
| `fdlr` | `src_c/fdlr.c` | `-O2 -ffp-contract=off -fno-fast-math` |

Common: `-shared -fvisibility=hidden`, and `-fPIC -pthread` outside Windows (`build_lib.py:49-53`).

**Compilers.** Tried in order: clang, cc, gcc, then zig (`python -m ziglang cc`); on Windows only zig, because the
code uses GCC / Clang builtins (`__builtin_clz`, `__uint128_t`, `__atomic_*`, `__builtin_fma`) that MSVC lacks
(`build_lib.py:9-10`, `29-36`). On macOS `ARCHFLAGS` is honoured, including universal builds
(`build_lib.py:40-46`).

**Why the determinism flags.**

- `fdl4` is meant to be whole-number arithmetic only, so that any compiler writes and reads the same bytes
  (`fdl4.c:13`). The encoder's cost estimates use a fixed-point $\log_2$ (MATH.md 4.3) for that reason. Two places
  use floating point: `fdl4_predict` (written so that fusing cannot change the result, MATH.md 10.3) and the
  `auto` comparison (DISCREPANCIES.md 3.2).
- `mlreplay` and `ggufq` compute in floating point and must give the same bits on every CPU: `-ffp-contract=off`
  forbids the compiler from merging `a*b+c` into a fused multiply-add the source did not ask for;
  `-fno-fast-math` forbids reordering and reciprocal tricks. In `mlreplay` the fused operations that the GPU
  kernels do have are written as explicit `__builtin_fma`; `-mfma` makes those single instructions on x86-64
  (ARM64 always has them). MATH.md 11.4 gives the argument.

**Run-time dispatch.** On x86-64, `fdl4` contains AVX2 and BMI2 builds of a few loops of the 16-bit delta
encoder and decoder, selected by its own CPUID check (`fdl4.c:32-53`, `fdl4_tpl.h:260-325`); `FDL4_SCALAR=1`
disables them; all variants produce the same bytes (CHANGELOG.md, 0.2.9). SSE2 and NEON forms of four plain loops
are compiled in unconditionally where available (`fdl4.c:54-60`).

**Self-test program.** `cc -O3 -pthread -DFDL4_MAIN -o fdl4 src_c/fdl4.c` builds a command-line tool that encodes,
decodes, compares, and optionally runs a damaged-input test (`fdl4.c:1084-1144`).

## 7. Tests and research layout

[Tests](../tests/) include [frozen version-1 examples](../tests/data/format_v1/) for checking backward compatibility.
The [benchmark guide](../benchmarks/README.md) links to the scripts, inputs and archived outputs for each workload.
