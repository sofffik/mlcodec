# mlcodec format specification (format version 1, frozen 2026-12-03; package 0.2.11)

This document freezes the externally visible behaviour of the local formats. It is a draft for review,
not a public standard. 0.2.7 adds format version 1 of the `fdl4` stream (a checksum per block); version 0 streams stay readable.

## Format version 1 - FROZEN (2026-12-03, git tag `format-v1`)

Decided by the author on 2026-12-03. Format version 1 is the set of container and stream versions below. From the
tag on, a writer of format version 1 must produce exactly the bytes it produces today for the same input and
settings, and every reader keeps reading them. `tests/test_format_frozen.py` holds one stored file of every fdl4
block form and of the containers marked "stored": it decodes them and re-encodes their inputs, and fails if one
byte differs. Any change of what is written - a new block form, a new kind, a changed choice between existing forms
for the same input, a new field - needs a new version number of that container AND format version 2, written here,
with the readers keeping version 1. Decode-only changes (speed, checks) are allowed when the frozen test still
passes. `mlcodec.FORMAT_VERSION` = 1; `mlcodec.FORMAT_PARTS` lists the table below.

| part | magic / version written in format 1 | still read | frozen test |
|---|---|---|---|
| fdl4 stream | `FDL4`, stream format version 1 (64-bit checksum per block) | version 0 | stored |
| fdl4 block forms | first byte 0, 1 (rANS delta / single), 2, 3 (prefix codes delta / single), 6 (stored), 7, 8 (16-bit planes single / delta), 9 (zero wrapper), 10 kinds 1, 3, 4 (mixed widths, low-half dictionary), 11 (unchanged values marked), 12 (small steps as bytes), 13 (wide symbol), 14 kinds 0, 1 (16-bit byte planes; mantissa with exponent), 0x80 + kind (32-bit block narrowed to 16 bits) | - | stored, one file a form |
| `FDLS0001` state dict | as described above | - | stored |
| `FDLT0001` safetensors wrapper | as described above | - | covered by tests/test_roundtrip.py |
| `FDLT2CKP` checkpoint | version 2 | - | covered by tests/test_torch_ckpt.py |
| `FDL4STRM` stream file | version 1 | - | stored |
| `MLRSTEP1` replay step | format 1 | - | stored |
| `MLCVERS1` versions file | format 1 | - | covered by tests/test_versions.py (needs torch) |
| `FDLRULE1` rule stream | version 4 (bodies 0-4, whole-number kinds 0-2) | 1-3 | stored |
| `FDLRSET1`, `FDLRTAB1`, `FDLRREC1`, `FDLRCAL1` | as described below | - | stored (SET, TAB, REC); CAL by tests/test_rules_c.py |
| `FDLI` integer stream | version 3 (four lanes) | 2 | stored (inside `FDLJ`) |
| `FDLJ` integer wrapper, pieces `FDLY` (copy), `FDLR` (ranks) | as described below | `FDLZ` copy pieces | stored |
| `FDLGGUF1` GGUF repository container | container version 7, trailer `FDLGGUF2`, segment kinds incl. `tc`, `fx` keys `cs` / `cc` / `rsc`, optional `hint` | 5, 6 | decode of tests/data/legacy and tests/test_gguf_repo.py; its encode uses zstd, whose bytes follow the zstd library version, so it has no stored-bytes check |

GGUF default, decided 2026-12-03: `pack(..., laws="predict", hints=False)`: exact re-quantisation, no rebuild
hints; `laws="fast"` and `hints=True` are options. Every mode rebuilds every file byte for byte.

Not part of the format promise: anything under `research/` (for example `research/chgraph/chg.c`,
`research/catxf`), lab prototypes, benchmark scripts.

## Guarantees

- Every load is bitwise exact: decoded tensor bytes equal the encoded tensor bytes.
- Integer, boolean and other unsupported-dtype tensors are restored exactly. In `FDLT2CKP`, integer and boolean
  tensors of every width (1, 2, 4 or 8 bytes per value) are coded through the integer coder (entry kind `fdli`;
  `mlcodec.ints`, `src_c/fdli.c`); when that library is missing they are coded as whole 16- or 32-bit words through
  `fdl4` (`kind` `fdl4` with `code_dtype` / `code_shape`), and only then stored raw. In `FDLS0001` and `FDLT0001`
  unsupported-dtype tensors are stored raw and restored exactly.
- Files are self-describing: dtype, shape, tensor path and coding method are in the footer.
- Damaged tensor data and a wrong delta reference are never returned as values. Every fdl4 block carries a
  64-bit checksum of its decoded values (eight lanes of 64x64->128-bit multiply-fold; whole numbers
  only, the same value on every machine), computed and verified inside the codec's own threads. A damaged payload or a reference with other values fails the check and raises
  `DecodeError` (a `ValueError`). The guarantee covers tensor values in checksummed streams; it does not cover
  metadata, JSON footers, or version-0 `fdl4` streams, which carry no checksum (see below), nor two independent
  damages, one of which hits the stream version byte. `FDLRULE1` streams carry their own CRC-32.
- The C decoder checks its input: on arbitrary bytes it does not read outside the input buffer or write
  outside the output buffer. This is a robustness property against damaged files. The checksum is not
  cryptographic: it does not authenticate a file against deliberate tampering.
- Raw (non-float) tensor payloads keep a 16-byte BLAKE2b digest in the footer. Files written by
  0.2.1-0.2.6 also carry BLAKE2b digests for coded payloads and references; readers still verify them
  when present.
- Public loading does not execute code. Checkpoint metadata is JSON unless `allow_pickle=True` was
  used when writing and reading a trusted file.
- The coded bytes depend only on the input and the level, not on the thread count or thread timing
  (blocks are placed in block order; tested from 1 to 12 threads).

## Common footer convention

All formats end with an 8-byte little-endian unsigned integer giving the byte length of a UTF-8 JSON
footer immediately before it. Readers should reject impossible lengths, truncated footers and unknown
magic values with a clear error.

## `FDLS0001` — state dict

```text
"FDLS0001" | tensor payloads... | JSON footer | uint64 footer_len
```

Footer entries contain `name`, `dtype`, `shape`, `off`, `len`, `kind` (`fdl4` or `raw`), `ref`
(bool) and, for `raw` entries, `digest` (BLAKE2b-128 hex). `load_state(path, prev=...)` requires `prev`
for any entry with `ref=true`.

### Reference of another float type (`ref_cast`)

In `FDLS0001`, `FDLT0001` and `FDLT2CKP` an entry coded against a reference may carry `ref_cast`: the name of the
float type (`float32`, `float16`, `bfloat16`) in which the reference holds this tensor. The reader converts the
reference to the entry's own type before decoding: widening is exact; narrowing rounds to nearest, ties to even, by
IEEE conversion (float16) or by integer arithmetic on the bits (bfloat16; infinities and NaNs keep their top half), so
every machine builds the same reference. A reference whose type is not the one named is an error. Typical use: a
model served as bfloat16 or float16 stored against its float32 base, or the reverse.

## `FDLT0001` — safetensors wrapper

```text
"FDLT0001" | original safetensors header | coded tensor payloads... | JSON footer | uint64 footer_len
```

Decompression reproduces the original safetensors file byte for byte, including its header.
`base=` supplies reference tensors by name; dtype and shape must match. Each footer entry also
of kind `raw` carries the `digest` of its payload.

## `FDLT2CKP` version 2 — full checkpoint

```text
"FDLT2CKP" | metadata blob | tensor payloads... | JSON footer | uint64 footer_len
```

The metadata blob is JSON by default (`metadata_codec="json"`) or pickle only when explicitly
requested (`metadata_codec="pickle"`). The footer contains:

- `version`: 2
- `schema`: nested node tree; node kinds `d` dict, `l` list, `p` tuple, `t` tensor, `o` other value
- `tensors`: entries with `id`, `dtype`, `shape`, `kind`, `off`, `len`, `raw`, optional `digest`,
  and for delta entries `ref` (files from 0.2.0-0.2.6 also `ref_digest`)
  and optionally `pred` (from 0.2.10), a prediction record. `kind` is `fdl4` (a checked fdl4 stream; for integer /
  boolean tensors stored as whole words, `code_dtype` and `code_shape` give the view actually coded), `raw`, `same`
  (`kind` `same` with `src`: this tensor shares memory with an earlier tensor `src` in the same file; no payload,
  `len` 0), `fdli` (an `FDLI` integer-coder stream, `mlcodec.ints`, `src_c/fdli.c`; integer and boolean tensors of
  every width go through it first). When `pred` is present, the reference of this float32 tensor is
  not the earlier tensor itself but a prediction computed from it:

  | `kind` | fields | reference |
  |---|---|---|
  | `pow` | `c`: float64 as a C99 hex string | `float32(float64(x) * c)` |
  | `mul32` | `c`: a float32 value as hex, `steps` 1..256 | `x` multiplied by `float32(c)` in float32, `steps` times |
  | `fma` | `c`: a float32 value as hex, `steps` 1..64 | `steps` times `x = float32(float64(x) - c * float64(x))` |

  `c` must lie strictly between 0 and 1. An optional `floor` (from 0.2.11; a positive float32 value as hex) is applied
  last: `reference = max(reference, floor)`. The sequence of operations is fixed and uses IEEE arithmetic (float32
  products are exact in a double intermediate, a NaN result is stored as the one NaN 0x7FC00000; `fdl4_predict`,
  `src_c/fdl4.c`, is built with `-ffp-contract=off`), so every machine rebuilds the same reference; not every step
  is a single rounding. The writer takes candidates from two places: the optimizer's own rule for recognised
  state (`exp_avg_sq`, `square_avg`, `exp_avg`, when both checkpoints carry the step count), and, from 0.2.11, a rule
  read off the data of any float32 tensor of 65536 values or more ("at least 5% of a sample was multiplied by one
  number"). A prediction is used only when a sample shows it is cheaper than the plain reference. A reader that ignores `pred` fails the block checksum; a record with an unknown
  kind or out-of-range fields is rejected.
- `others_off`, `others_len`, `other_count`, `metadata_codec`

Tensor paths are JSON arrays of tagged components: `["s", "model"]` or `["i", 0]`. The path key is
the compact JSON string of that array. Random access uses `list_tensors()` and `load_tensor()`; only
the selected payload is read.

### Object model

- Dict keys must be `str` or `int`.
- Tensor leaves may be NumPy arrays, `Bf16Array`, or PyTorch tensors.
- Other leaves must be JSON-serializable by default; arbitrary objects require `allow_pickle=True`.
- GPU tensors are moved to CPU for coding. A load with an explicit `map_location` returns torch
  tensors on that device; without it, ordinary tensors are CPU numpy arrays and bfloat16 is a torch
  tensor.
- Gradient flags, storage aliases and shared tensor identity are not preserved; device placement comes
  from the explicit load option, not from the file.

## `FDL4STRM` version 1 — streaming raw tensor

```text
header[48] (starts with "FDL4STRM") | index[nblocks * 48] | coded block payloads...
```

Header fields (little-endian unless single byte):

| bytes | meaning |
|---|---|
| 0–7 | magic `FDL4STRM` |
| 8 | fdl4 width: 16 or 32 |
| 9 | fdl4 interleaving byte (`NL | NLF << 4`) |
| 10 | version: 1 |
| 11 | dtype: 0 `float32`, 1 `float16`, 2 `bfloat16` |
| 12–19 | value count `n` (uint64) |
| 20–27 | block size in values (uint64, 1…2^20) |
| 28–35 | block count (uint64) |
| 36–39 | fdl4 level (uint32: 0, 1 or 2) |
| 40–47 | reserved, zero |

Each index entry is:

| bytes | meaning |
|---|---|
| +0–+7 | payload offset from file start (uint64) |
| +8–+11 | payload length (uint32) |
| +12–+15 | value count in this block (uint32) |
| +16–+31 | BLAKE2b-128 of the coded payload |
| +32–+47 | BLAKE2b-128 of the raw reference block, or 16 zero bytes |

A block payload is the payload region of an ordinary one-block fdl4 file: the same bytes the
in-memory encoder emits for that block. The container does not store the per-block fdl4 header or
trailer, nor the per-block fdl4 checksum. Readers reconstruct a one-block fdl4 header (format version
0, a 12-byte index entry, no block checksum), verify both digests, and then call the C decoder.
Integrity of the streaming container rests on the two BLAKE2b digests; no per-block fdl4 checksum is
verified. The total tensor size is `n * (2 for 16-bit dtypes, else 4)` bytes. A non-zero reference
digest means `stream_decompress` requires a raw reference file of exactly that size; a zero digest
means no reference may be supplied.

## fdl4 bitstream

Native widths: 16 and 32 bits. Profiles:

| profile | description |
|---|---|
| compact | rANS, smallest tested size |
| fast | length-limited prefix codes, 8 interleaved bit streams, one pass |
| fast, 16-bit values | planes: one coded byte per value in eight runs, the rest raw; delta keeps large values in a 17-bit side list (block modes 7 single, 8 delta; layout as of 0.2.9) |

The three profiles share one decoder: a reader does not need to know which profile wrote a stream.

Stream layout: 24-byte header (`"FDL4"`, width, interleaving byte, format version, zero byte, value count
uint64, block size uint64), then one index entry per block, then the block payloads in block order.

| format version | index entry |
|---|---|
| 0 (0.1.0-0.2.6) | payload offset uint64, payload length uint32 (12 bytes) |
| 1 (from 0.2.7) | the same, plus a 64-bit checksum of the block's decoded values (20 bytes) |

Blocks coded without a reference may be wrapped (from 0.2.10; a 0.2.9 reader reports such a block as damaged):

| first byte | layout | used when |
|---|---|---|
| 9 | count of non-zero values uint32, bitmap (1 = non-zero) coded as a byte section, then an ordinary block holding only the non-zero values | exact zeros (all bits zero) are at least 1/32 of a 16-bit block or 1/48 of a 32-bit block |
| 10 | kind (1 = value sits in the high half, 3 = IEEE half), count uint32, bitmap (1 = 16-bit value), length uint32 of the 16-bit part, the 16-bit part as a 16-bit block, the rest as a 32-bit block | a 32-bit block of 256 values or more in which at least 1/26 of the values, but not all, are exactly 16-bit numbers |
| 10, kind 4 (from 0.2.11) | kind byte 4, count uint32, bitmap (1 = value of this kind), dictionary size 1..255 as one byte, the dictionary as little-endian uint16 in ascending order, length uint32 of the 16-bit part, the high halves as a 16-bit block (no zero wrapper inside), one dictionary index per value coded as a byte section, then the remaining values as a 32-bit block (absent when the count equals the block's size) | the low halves of at least 1/26 of the values come from a small set, and that set covers at least 1.25 times as many values as plain 16-bit numbers do. A low half enters the dictionary when it holds at least 1/2048 of a sample of the block (and six hits); the 255 most frequent are kept. An index at or above the dictionary size is an error |

A 16-bit block coded without a reference has one more form, of two kinds (added 2026-12-03 on branch `finish`; a
reader that does not know it reports such a block as damaged):

| first byte | layout | used when |
|---|---|---|
| 14, kind 0 | kind byte 0, the low plane as a byte section, then the high plane as a byte section. The planes are those of block mode 7: with v = the value rotated left by one bit, the high plane is the high byte of v (bits 7..14 of the value) and the low plane is its low byte (bits 0..6, then the sign). A byte section is prefix codes over the bytes, or "every byte is this one" | a block of 256 values or more in which a sample says the low plane costs at most seven bits a value with prefix codes: values that were rounded to fewer bits before they were stored, e.g. IEEE halves that hold bfloat16 numbers (three zero mantissa bits). Both profiles write the same bytes for such a block |
| 14, kind 1 | kind byte 1, J (1..24), P, then J + P exponent bytes (bits 7..14 of a value), count uint32 of values with a rare exponent, a rANS section of one symbol per value, three bits for each rare-exponent value in order, five bits for every value. Symbol s < 8J: exponent number s >> 3 of the list, bits 4..6 of the value = s & 7. Symbol 8J <= s < 8J + P: exponent number J + s - 8J of the list, bits 4..6 from the three-bit stream. The five bits are the sign (lowest) and bits 0..3 of the value above it; both bit streams are packed low bit first. The rANS section is a count uint16 of used symbols, that many (symbol byte, frequency uint16) entries summing to 2048, eight 32-bit states, a length uint32, then the 16-bit words | compact profile only, a block of 4096 values or more: the J exponents that each hold at least 1/256 of the block get eight symbols, the others one; taken when the estimate says it saves at least a fiftieth of a bit a value over coding the exponent byte alone (trained bfloat16 weights: the top mantissa bits depend on the exponent) |

Form 14 may sit inside a zero wrapper, inside the 16-bit part of a mixed-width wrapper and inside a narrowed 32-bit
block. It never appears in a block coded against a reference.

Wrappers apply to blocks of 256 values or more. They nest: the block inside a zero wrapper may be a mixed-width
wrapper or a narrowed block, and the 16-bit part of a mixed-width wrapper may carry a zero wrapper of its own; a
zero wrapper never sits inside another zero wrapper, nor a mixed-width wrapper inside another. The decoder checks
that the bitmap's number of set bits equals the stored count. Minus zero is an ordinary value.

Blocks coded against a reference have four more forms (a reader that does not know these forms reports such a block
as damaged). "Ordered integer" below means the bit pattern of a float with the magnitude bits of a negative number
flipped, so that the next integer is the next representable value; a "step" is a difference of ordered integers.

| first byte | layout | used when |
|---|---|---|
| 11, count 0 | count uint32 = 0 (the encoder writes five bytes) | the block equals its reference |
| 11 | count uint32 of changed values, then their places, then an inner block holding only the changed values, coded against the reference values at the same places. Places: either a bitmap (1 = changed) as a byte section, or the byte 2, a length uint32 and that many bytes of gaps (place minus the previous place minus one; the first gap is the place itself; 7 bits per byte, low bits first, the top bit set on all bytes but the last). The inner block is a mode 12 block or an ordinary delta block, never another mode 11 | at least half of the block's values are unchanged (a sample decides, then the full count); the gap list when at most 1/64 changed. Blocks of 256 values or more |
| 12 | count uint32 of side-list values, one symbol per value as a byte section, then the side list. Symbol = zigzag of the step when below 255; 255 = the value itself is the next entry of the side list, stored as it is | few values moved far (at most 1/64 in the side list) and the symbols take at most two bits each on average (fast profile) or this form is the smallest of those tried (compact profile, up to six bits) |
| 13 | number of exponent classes with their own table (one byte) and those classes; count uint16 of tables; per table: its class index, a kind byte (0 = count minus one and a list of the symbols in use, 1 = a bitmap of them), then one 11-bit field per symbol in use holding its frequency minus one (the frequencies sum to the coder's total); then the rANS state words, length uint32 and the rANS stream; then the raw low bits | compact profile, blocks of 4096 values or more, unless coding without the reference is estimated smaller |

Mode 13 symbol: with z = zigzag(magnitude of the value minus magnitude of the reference value), the symbol holds
whether the sign differs from the reference's, the bit length of z, and the two bits below its leading one; the bits
of z below those are stored raw, in value order. The table is chosen by the exponent class of the reference value.
Because signs are a separate bit, a small weight that crossed zero costs as much as its change in magnitude, not as
a jump across the whole number line.

The decoder checks: the number of marked places equals the stored count; gaps are increasing, below the block size,
and use exactly the stated length; the number of symbols 255 equals the side-list count; a mode 11, 12 or 13 block
without a reference is an error.

A block payload whose first byte is 6 holds the values as they are (stored block): the encoder uses it
whenever coding would take more than the raw size, so a block never exceeds its raw size plus one byte.

Writers emit version 1. Readers accept both; a version 0 stream is decoded without the checksum check.
Decoder result codes: 1 not an fdl4 stream of a known version, 2 value count or block size mismatch,
3 width or index mismatch, 4 a block is damaged, 5 checksum mismatch after decoding.

## Additional formats

### `MLRSTEP1` — replay step (`mlcodec.replay`, `src_c/replay.c`)

```text
"MLRSTEP1" | uint32 LE header_len | JSON header | 8-byte BLAKE2b-64 of header | blobs...
```

`header.format` = 1; `header.kind` one of `adamw_fused`, `adamw_fused32`, `adamw_foreach`, `sgd_fused`,
`sgd_foreach`; `header.groups[].scalars` (C99 hex strings; float64 or float32 as the kind says);
`header.tensors[]`: `name`, `group`, `shape`, `n`, `grad_dtype` (`bfloat16` or `float32`), `parts`. Each tensor has a
gradient part `g` (an fdl4 stream; stored as bfloat16 when every float32 gradient value has a zero low half, else
float32) and one fdl4 stream per state part (`w`, `m`, `v` /
`buf`, coded against the CPU replay, `src_c/replay.c` `mlreplay`, `-ffp-contract=off`, canonical NaN). Every stream
carries the codec's per-block checksums; a damaged file or the wrong previous state raises `DecodeError`. Per-step
scalars are computed by the writer and stored, so the reader never calls `pow()`.

### `MLRSTEP2` — opt-in adaptive Replay steps (Replay 1.3)

The new container uses magic `MLRSTEP2` and `header.format = 2`. The default writer
and the frozen format-1 table above remain unchanged. An indexed history records
`config.version = 2` from creation, including when it holds only a base. A v2
reader also supports v1 histories. Opening a history preserves its format.

Framing, group scalars, raw gradient precision and tensor fields follow
`MLRSTEP1`. Each tensor adds a `codecs` map with exactly the keys in `parts`.
Each part is a pair of byte offset from the end of the header checksum and
byte length. Together the streams partition the payload with no gaps.
The additional optimizer kind `adamw_cpu` uses the seven float32 scalars
of `adamw_foreach`. Its reference arithmetic is `mlr_adamw_cpu` in
`src_c/replay.c`, with explicit fused multiply-adds, other operations rounded
separately and output NaNs canonicalized before applying corrections.

| Part | Codec | Stored bytes |
| --- | --- | --- |
| Gradient | `dense` | Checksummed FDL4 stream of the stored gradient words |
| Gradient | `sparse` | Checksum followed by zero or more gap and literal pairs |
| State | `predicted` | Checksum of the exact optimizer prediction |
| State | `unchanged` | Checksum of the previous state part |
| State | `correction` | Checksummed FDL4 delta against the optimizer prediction |
| State | `delta` | Checksummed FDL4 delta against the previous state part |

Each standalone checksum is the little-endian uint64 `fdl4_hash64` of the full
decoded bytes in the stored dtype. In a sparse stream, start at word zero.
Read an unsigned canonical LEB128 count of skipped positive-zero words, then
one nonzero raw little-endian word (two bytes for BF16 or four for FP32).
Advance past the literal. All remaining words up to `n` are positive zero
at end of stream. Negative zero is explicit. Reject overlong gaps, positions
outside the tensor, zero literals, truncated records and checksum mismatches.
Sampling only guides the choice of representation. Reference-only encodings
require exact equality of all words, including NaN payloads.

### `MLCVERS1` — versions file (`mlcodec.versions`)

```text
"MLCVERS1" | uint32 LE header_len | JSON header | 8-byte BLAKE2b-64 of header | payloads...
```

`header.format` = 1; `n`, `layout`, `base_check`, `versions[]`: `name`, `other`, `bytes`, `digest`
(BLAKE2b-128 hex of the payload). Per-version payloads checked against `digest`. A version is a difference to the
base on ordered-integer 16-bit patterns, packed into a ladder of 1/2/4/8-bit streams then 16, one int32 per block of
1024; 32-bit values are kept as full copies when they differ.

### `FDLRULE1` — whole-number rule stream (`mlcodec.rules`, `src_c/fdlr.c`)

```text
"FDLRULE1" | version u8 | dtype u8 | ndim u8 | shape uint64 LE... | body | CRC-32 u32 LE of the original bytes
body       = code u8 | stream code u8 | kind u8 | ...
```

`version` = 4 (1, 2 and 3 still decode; 3 added the trailing CRC-32 of the original array bytes, checked on
decode). `dtype` 1 float32, 2 float64. `kind` 0: the whole numbers as they are; 1: differences to the previous one;
2 (version 4): block minima, `blk u32 | mw u8 | mlen u64 | stream of the differences of the block minima (code mw,
ceil(size / blk) values) | stream of the whole numbers minus the minimum of their block` (blk is 1024 when written).
Whole numbers are coded with stream code 201 through `mlcodec.ints` (streams of up to 4096 values may instead use
the codec's 16/32-bit path or bit packing, codes 16 / 32 / 64 / 129..192 / 200). Body `code`:

| code | body after the three bytes | value rebuilt as |
|---|---|---|
| 0 | `len u64`, stream of the floats' ordered bit patterns | the bits themselves (no rule) |
| 1 | `ref f64`, `step f64`, `len u64`, `cw u8`, `clen u64`, `csize u64`, `flags u8`, (version 4:) `nmin i64`, stream of n, stream of corrections | `T(ref + n * step)` (flag 4 clear) or `T(n * step)` (flag 4 set, n of either sign), moved by `corr` float steps; `corr` is one per value, or with flag 1 a table indexed by `n - nmin`; flag 2: the table is stored as differences |
| 2 (version 4) | `M i64`, `g i64`, `base i64`, `len u64`, stream of m | `T((base + m * g) / M)`, a decimal grid; no correction |
| 3 (version 4) | `nd u64`, `dw u8`, `dlen u64`, `len u64`, stream of the dictionary, stream of ranks | `dict[rank]`; the dictionary is the `nd` distinct values in the order of their bit patterns, stored as differences of the ordered patterns |
| 4 (version 4) | `k u64`, `plen u64`, `rlen u64`, stream of the k position differences (stream code = the body's stream code), stream of the k ordered bit patterns (stream code = the body's `kind` byte), then an inner body (code 1 or 2) for the whole array | the inner body's array with the k listed positions overwritten by their own bit patterns (non-finite values and strays that sit off the rule) |

"Float steps" are differences of the sign-magnitude ordered bit pattern (`-0.0` is one step below `+0.0`).
`T(...)` is one IEEE-754 double operation after another in the order written, then one conversion to the type; no
fused multiply-add (`fdlr` is built with `-ffp-contract=off`). CRC-32 mismatch raises `ValueError`. The stream for a
0-d array has `ndim` 0; empty arrays are supported.

### `FDLRSET1` — one rule stream per slice (`rules.encode_each`)

```text
"FDLRSET1" | version u8(=1) | dtype u8 | ndim u8 | shape uint64 LE... | length uint64 LE per slice (shape[0] of them) | FDLRULE1 streams
```

Slice `i` is `a[i]`, coded as an `FDLRULE1` stream of its own (own rule, own CRC-32). `rules.decode` reads both.

### `FDLRTAB1` — monitoring table (`rules.encode_table`)

```text
"FDLRTAB1" | version u8(=1) | rows u64 | columns u32 | block u32 | window | column... | CRC-32 u32 LE
window     = 0 u8   or   1 u8 | base i64 | S(T - base)          T: the scrape window in milliseconds, one per row
S(a)       = divisor i64 | stream code u8 | len u64 | bytes     the int64 stream a / divisor (codes as in FDLRULE1)
E          = count u32 | S(row number differences) | count x float64     rows kept as they are
```

Columns are float64; the CRC-32 is of all columns one after another. Column `kind u8`:

| kind | after the kind byte | value rebuilt as |
|---|---|---|
| 0 | 8 bytes | that one value in every row |
| 1 | `M i64`, `g i64`, `base i64`, `S(m)` | `(base + m * g) / M` |
| 2 | `S(n)`, `S(d)`, `E` | `n * 1000 / T`, moved by `d` float steps |
| 3 | `D i64`, `S(K)` (one per `block` rows), `S(n)`, `S(J)`, `S(dq)`, `E` | `m = rint(n * 2^K / D) + J`; `g = m * 2^-K * 1000 / T`; the value is `floor(g * 10^16) + dq` units of `10^-16` as the nearest double |
| 4 | `len u64`, an `FDLRULE1` stream | that stream |
| 5 | `src u32` | a copy of the earlier column `src` (repeated columns) |

### `FDLRREC1` — fixed-size records (`rules.encode_records`)

```text
"FDLRREC1" | version u8(=1) | total u64 | offset u64 | records u64 | record size u32 | fields u16 |
header bytes (offset of them) | tail length u32 | tail bytes | field... | CRC-32 u32 LE of the original bytes
field      = offset in the record u32 | type length u8 | numpy type string | kind u8 | ...
```

Field `kind` 0: `len u64` + an `FDLRULE1` stream (float32 / float64 of either byte order); 1: `S(values)` (whole
numbers); 2: `count u32`, the distinct byte strings in order, `S(dictionary numbers)`; 3: `len u64` + the bytes
through `mlcodec.ints` (also the bytes of a record that no field covers). Fields must not overlap.

### `FDLRCAL1` — calibrated image as whole counts (`rules.encode_calibrated`)

```text
"FDLRCAL1" | version u8(=1) | form u8 | drop u8 | flags u8 | rows u64 | columns u64 | S(counts) | k u64 |
(k > 0:) S(position differences) | S(ordered bit patterns) | CRC-32 u32 LE of the float32 image
```

The calibration is NOT in the stream: the decoder is given the same `gain` (one float32 a column, or one a pixel:
flags bit 1) and, for form 0, the same `back` image (flags bit 2). Pixel value from its count `n` (float32 arithmetic,
in this order): form 0 (`sdss`) `(float(n) - back) * gain`; form 1 (`ratio`, GALEX intensity = counts / exposure)
`float(n) / gain`, 0 where gain is not positive. Then the low `drop` mantissa bits are rounded away on the bit pattern
(`((u + 2^(drop-1)) >> drop) << drop`). The k listed pixels are stored as their own bit patterns. A wrong calibration
fails the CRC-32 and raises `ValueError`. `S(...)` as in `FDLRTAB1`.

### `FDLI` version 3 — integer coder (`src_c/fdli.c`, `mlcodec.ints`)

```text
"FDLI" | version u8(=3; 2 still read) | width u8 | signed u8 | predictor u8 | n u64 | row length u64 | minimum i64 | nblocks u32 |
0 u32 | checksum u64 of the values | block lengths (nblocks x u32) | blocks...
```

`width` 1, 2, 4 or 8 bytes per value. One exact predictor for the stream (none, 1-L, (1-L)^2, (1-L)(1-U),
(1-L)^2(1-U), LOCO-I median, 1-U on a grid), residuals zigzagged; per block of 2^18 values a 256-token rule, contexts
from neighbours' bit lengths, static 12-bit tables, four rANS states in [2^15, 2^31); integer arithmetic only;
a checksum of the values is verified on decode. `fdli_init` fills the tables once at load. Version 3 is written (four rANS lanes over quarters of a
context block, a four-lane checksum); version 2 is still read; version-1 integer streams are not. In `mlcodec.ints` a stream is one piece of 2^20 values (2^22 when repeats are present); large arrays
are pieces; each piece may be plain, `FDLY` copy pieces (written; `FDLZ`, the older LITERAL/COPY kind, is still read; inner
streams are checksummed) or `FDLR` rank form. The `mlcodec.ints` file wrapper `magic` is `FDLJ`.

### `FDLGGUF1` — GGUF repository container (`mlcodec.gguf_repo`, `src_c/ggufq.c`)

```text
"FDLGGUF1" | blobs... | JSON manifest | uint64 LE manifest_len | "FDLGGUF1"
```

One seat per tensor (name, element count); byte-identical tensors are links; non-tensor bytes zstd; a rejected
quant type is stored whole. Container `version`:

| version | adds |
|---|---|
| 5 | the base form; one seat per tensor; predicted block law (`lawp` 0 stored, 1 full search); `q` segments; `rc`/`lc` absent = zstd; read |
| 6 | external references from another repository: manifest `files` entry `ext` 1, segments kind `ext`, `name`/`size`/`sha256`, named not stored; written when `external=` non-empty; read |
| 7 | integer-coder residuals: `q` segments may carry `rc` / `lc`, `lawp` 2 (law from the search starting point, `laws="fast"`), `pm` / `pc` (permuted reference rows); rejected in older containers; read |

`pack(..., laws="predict" | "fast")`: `predict` (default) re-runs llama.cpp's own search on the reference and keeps
the difference; `fast` predicts the K-type law from the search's starting point (one pass a sub-block;
`gq_lawcheap2` / `law_cheap_sm`); `unpack` needs no flag. Block-law prediction `gq_lawpred2` / `gq_lawcond2`: the
sub-block scale search is done once a block (`gq_lawpred2` also returns `sm`, `gq_lawcond2` re-derives scales from
it without a second search; `lawp` 1 / 2); the law is bit for bit the same as `gq_lawpred`. Manifest validated on
read (`_validate` reads 5, 6, 7). `gq_init` fills tables once at load. (measured `laws=` figures:
`research/codec_free/PREDICTION_cheaplaw.md`.)

## Compatibility rules

- Readers must reject unknown `version` values.
- The `digest` field is an additive footer extension: writers from 0.2.1 emit it, older files may omit
  it, and readers must accept both.
- Writers must not change an existing format's byte layout without incrementing the version.
- `FDL4STRM` is a new container; plain fdl4 files must be rejected by its reader rather than guessed.
- A delta reference with a different dtype or shape, or with other values, is an error, not a fallback to raw data.
- Missing reference objects are an error.
- `allow_pickle=True` is never implied by a file's own metadata.

## Error behaviour

- Wrong magic: `ValueError` naming the file.
- Invalid or truncated footer: `ValueError` with file name and measured size; never a bare OS error.
- Inconsistent tensor layout (offset/length outside the payload region, overlap, or bytes removed
  from the middle of a file): `ValueError` before any decode or copy.
- Short payload read: `ValueError` naming the tensor and expected/got byte counts.
- Damaged coded payload: `DecodeError` (a `ValueError`) from the decoder, either code 4 (the block does
  not parse) or code 5 (checksum mismatch). Damaged raw payload: `ValueError` from the footer digest.
- Malformed fdl4 bitstream: `ValueError` before calling C; width, value count, block size and minimum
  length are checked against the requested dtype and shape.
- Wrong dtype/shape passed to decode: clear exception before writing output; same-width dtype
  substitutions such as `int32` for `float32` are rejected.
- Streaming block index outside the payload region, wrong block value count, or a non-zero reference
  digest without a matching raw reference file: `ValueError` before any C decode.
- Missing delta reference, or one with the wrong dtype or shape: `ValueError`, never a bare `KeyError`.
- Delta reference with the right shape but other values: `DecodeError` (checksum mismatch).

## Open items

- Formal alignment/padding rules for very small payloads.
- Multipart/sharded checkpoint manifest format.
- Full native framework integration. Duck-typed callback adapters exist for Lightning/Hugging Face
  save paths; `save_resharded_state` / `load_resharded_state` use PyTorch's official
  `torch.distributed.checkpoint.state_dict` API for reshardable model and optimizer state, and
  `save_deepspeed_resharded_model` uses DeepSpeed's ZeRO-to-FP32 converter. None replace framework
  writers or preserve arbitrary DeepSpeed optimizer shards. CPU `gloo` resharding is tested; GPU/NCCL
  and FSDP full-state dicts remain unvalidated locally (the latter is broken for CPU in this torch build).
- Public format registry and stable magic allocation.
