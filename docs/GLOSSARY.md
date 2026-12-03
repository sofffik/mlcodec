# Glossary

Every project term in one or two plain sentences. Section numbers refer to [MATH.md](MATH.md).

| Term | Meaning |
|---|---|
| **anchor (median anchor)** | In the whole-number rules, the median of the distinct values, from which the step is refined outward; anchoring at the minimum fails on data with a sparse tail. (12.2) |
| **auto (profile)** | The level `"auto:<MB/s>"`: every block is coded by both profiles and the one with the smaller estimated load time for storage of that speed is kept. Also called the storage-speed profile. (6) |
| **base** | The model a fine-tune was made from; used as the reference when the fine-tune is coded. |
| **bfloat16 (bf16)** | A 16-bit float with 1 sign bit, 8 exponent bits and 7 mantissa bits: the top half of a float32. |
| **`Bf16Array`** | The numpy class the package uses to carry bfloat16 values as int16 bit patterns, because numpy has no bfloat16 type. |
| **bit length** | For an unsigned integer, the position of its leading one counted from 1; 0 for zero. The main entropy-coded symbol of the delta coder. (4.1) |
| **block** | An independently coded run of up to 2^20 values of an fdl4 stream (2^18 in `fdli`, 1024 in the versions ladder, 256 in the rules bit packer). |
| **block form / block mode** | The first byte of a block payload, which says how the block is coded (0-3, 6-13, or `0x81`-`0x83`). (3.2) |
| **block index** | The table after the fdl4 header with, per block, its offset, length and checksum. (9.2) |
| **block law (law)** | In a quantised GGUF block, the header fields (scale `d`, minimum `dmin`, per-sub-block scale and min integers) that say how the integer codes become values. (13.2) |
| **canonical law integers** | The law of a GGUF block unpacked into a fixed vector of 16-bit integers, so that a predicted law and the actual law can be subtracted. (13.4) |
| **"changed" pass** | Block mode 11 with a non-zero count: the positions of the values that differ from the reference, then only those values. (5.4) |
| **checksum** | The 64-bit multiply-fold hash of a block's decoded values, stored in the block index and verified after decoding. It detects damage and a wrong reference; it is not cryptographic. (9.1) |
| **class (exponent class)** | Bits 7..14 of a 16-bit value or 23..30 of a 32-bit value; for bfloat16 and float32 this is the exponent field. The class of the reference value is the coding context. (1) |
| **code** | Depending on context: a prefix code word; or, in GGUF, the small integer stored per weight in a quantised block. |
| **codes section** | A byte array stored as a small header (code lengths) and eight prefix-coded bit streams, or as "every byte is this one". Used for coded bytes, bitmaps and dictionary indices. (4.7) |
| **coded reference (`ref_coded`)** | Keeping the previous checkpoint in compressed form between saves and decoding each tensor only when the next save needs it. |
| **compact (profile)** | Level 1: rANS everywhere and the mode-13 symbol; smallest files, slower to decode. (6) |
| **computed** | A number obtained by entropy or arithmetic on real data without building the coder. Not a measurement of a working format. |
| **context** | The side information that selects which frequency table codes a symbol: the reference's exponent class in `fdl4`, the bit length of neighbouring values in `fdli`. |
| **copy piece** | In `mlcodec.ints`, a piece stored as a LITERAL / COPY parse (magic `FDLZ`): literals plus three streams — literal run lengths, match lengths, distances (0 = same distance as the previous match) — each plain-coded; minimum match 3 values; the outer CRC-32 field is written but **not checked** (inner `FDLI` streams are checksummed). (15.11) |
| **correction** | In replay: the fdl4 delta between the replayed state and the state the optimizer really produced. In the rules: the per-value or per-level number of float steps between the rule's prediction and the stored value. |
| **default profile (fast)** | Level 0: prefix codes and 16-bit planes where they cost at most 3 % more than the entropy estimate, plus the "same" / "changed" / "small" passes. (6) |
| **delta** | Coding a tensor as its difference from a reference. Block modes 0, 2, 8, 12 and 13 are delta forms. |
| **`DecodeError`** | The exception (a `ValueError`) raised when coded data is damaged or the reference is not the one the data was saved against. |
| **dictionary (kind 4)** | A mixed-width wrapper variant in which the low 16 bits of many float32 values come from a set of at most 255 values; each such value is stored as its high half and an index. (5.3) |
| **direct mode** | In `fdli`, using a value below 256 itself as the token, when every value of the block is below 256. (15.4) |
| **escape** | A reserved code meaning "this value did not fit; take it from the side list or from the next wider stream". |
| **exact replay** | Recomputing an optimizer step on the CPU with arithmetic that gives the same bits on every machine, so that only the gradient and a correction need to be stored. (11) |
| **fast mode** | Block modes 2 and 3: prefix codes over eight interleaved bit streams. (4.6) |
| **`fdl4`** | The float delta coder: the C library, and the bitstream it writes (magic `FDL4`). |
| **`fdli`** | The integer coder in `src_c/fdli.c` (magic `FDLI`): predictors over wrapping 64-bit integers, a 256-token rule, bit-length contexts, 4-state rANS. (15) |
| **`mlcodec.ints`, `FDLJ`** | The Python module over `fdli` and its container: an integer or boolean array cut into pieces of 2^20 values (2^22 when repeats are present), each piece a plain `FDLI` stream, a copy piece `FDLZ`, or a rank piece `FDLR`. (15.2, 15.10-15.14) |
| **`FDLS0001`, `FDLT0001`, `FDLT2CKP`, `FDL4STRM`** | The container formats for a state dict, a safetensors file, a full checkpoint, and a streamed raw tensor. (ARCHITECTURE.md section 3) |
| **`FDLGGUF1`, `FDLRULE1`, `MLRSTEP1`, `MLCVERS1`** | The container formats of the GGUF repo mode, the whole-number rules, a replay step file, and a versions file. |
| **fine-tune** | A model trained further from a base; coded against the base it shares most values with. |
| **floor** | An optional field of a prediction record: the predicted value is raised to at least this number (Adamax keeps `max(decayed, eps)`). (10.3) |
| **footer** | The JSON object at the end of a container file that lists every tensor's dtype, shape, offset, length and coding. |
| **fused multiply-add (fma)** | $ab+c$ computed with one rounding instead of two. GPU kernels use it; a replay must use it in exactly the same places. (11.4) |
| **gap list** | The positions of changed values stored as distances to the previous one, 7 bits per byte. (5.4) |
| **GGUF** | The model file format of llama.cpp / ggml: a header, metadata, and tensors in float or block-quantised types. |
| **head (of a law)** | The first law integers of a block (`d`, and `dmin` where present), predicted and differenced before the scales. (13.4) |
| **interleaving** | Coding consecutive values with several independent coder states or bit streams in rotation, so that a decoder can advance them in parallel. (7.5, 4.6) |
| **kind** | A sub-type field: of a narrowing (1, 2, 3), of a mixed-width wrapper (1, 3, 4), of a prediction record (`pow`, `mul32`, `fma`), of a replay recipe, of a footer entry (`fdl4`, `raw`, `same`). |
| **ladder** | The sequence of fixed-width streams (a subset of 1, 2, 4, 8 bits, then 16) into which a version's differences are packed; a value that does not fit takes the next entry of the next wider stream. (14.3) |
| **level** | The Python and C argument that selects the profile: 0, 1, 2, or an `auto` string. |
| **level table (per-level correction)** | In the rules, the correction stored once per whole number `n` instead of once per value, when every value on a level holds the same float. (12.3) |
| **literal** | A value stored as it is rather than as a copy, in a LITERAL / COPY parse (`fdli` copy piece `FDLZ`; `fdli_lz_parse`, `fdli_lz_parse_opt`). (15.11) |
| **link** | In the GGUF container, a tensor stored as a pointer to an identical tensor already stored. (13.6) Also a link to an external tensor in a version-6 container. (13.8) |
| **lossless / bit-exact** | The decoded bytes equal the encoded bytes. |
| **match** | In a LITERAL / COPY parse (`fdli` copy piece `FDLZ`): `L >= 3` values copied from `d >= 1` positions back inside the piece; `d = 0` in the stored distance stream means the same distance as the previous match. (15.11) |
| **measured** | A number produced by a real run with a bit-exact round trip check, with a results file. |
| **merged table** | The one-load rANS decode table of the single mode: symbol, frequency and offset packed in one 32-bit entry per slot. (7.6) |
| **mixed-width wrapper** | Block form 10: a 32-bit block split by a bitmap into the values that are 16-bit numbers and the rest. (5.2) |
| **mode 13** | The compact delta form whose symbol holds a sign-change flag, the bit length of the magnitude difference and the two bits below its leading one. (4.5) |
| **narrowing** | Coding a float32 block as 16-bit values because every value is exactly a bfloat16 or an IEEE half. (2.4) |
| **ordered integer** | A float's bit pattern with the magnitude bits of a negative number flipped, read as a signed integer, so that the next representable value is the next integer. (2.2) |
| **own class** | One of the at most 63 most frequent exponent classes of a block that gets a frequency table of its own; the others share one. (4.1) |
| **package-merge** | The algorithm of Larmore and Hirschberg that finds optimal prefix-code lengths under a maximum length. (8) |
| **pairing** | In GGUF repo mode, matching a tensor of a packed file with an upstream tensor of the same element count by a measured sample (share bit-equal after the cast, floor 0.5, for floats; share of codes predicted exactly, floor 0.3, for quantised tensors), not by name; same first number in the name tried first. (13.9, `_pair`) |
| **planes** | The 16-bit block forms 7 and 8: one prefix-coded byte per value, everything else stored raw in a separate plane. (4.7) |
| **prediction record (`pred`)** | The footer field that says a tensor was coded against a prediction made from the earlier tensor, and which one. (10.5) |
| **predicted reference** | The earlier tensor after applying an optimizer's decay rule; used as the reference instead of the earlier tensor itself. (10) |
| **price-optimal parse** | The LITERAL / COPY parse of a `fdli` copy piece chosen by shortest path over positions with integer edge prices (`fdli_lz_parse_opt`; literal price + match price `lz_mprice`, 1/16-bit units); candidate depth 12, match length >= 3 up to the full match (extra edge past 48), long-match shortcut 48. (15.12) |
| **prefix code** | A code in which no word is the beginning of another (a Huffman-type code); here length-limited to 8 or 11 bits. (8) |
| **profile** | The speed / size trade the encoder makes: default (fast), compact, or storage-speed (auto). One decoder reads all. (6) |
| **rANS** | Range asymmetric numeral systems: an entropy coder whose whole state is one integer. (7, 15.5) |
| **rank piece** | In `mlcodec.ints`, a piece stored with every value renumbered by frequency (most frequent -> 0; ties by smaller value) plus a dictionary of sorted distinct values and counts (magic `FDLR`); the outer CRC-32 field is written but **not checked** (inner `FDLI` streams are checksummed). (15.13) |
| **raw bits / raw plane** | Bits written as they are, without entropy coding, on the assumption that they are close to random. |
| **recipe** | One of the five C replays of an optimizer step (`adamw_fused`, `adamw_fused32`, `adamw_foreach`, `sgd_fused`, `sgd_foreach`). (11.3) |
| **reference (`ref`, `prev`, `base`)** | The earlier version of a tensor that a delta is taken against; the decoder needs exactly the same reference. |
| **`ref_cast`** | The footer field recording that the reference was held in another float type and was converted before coding. (2.5) |
| **`ref_dir`** | The option that keeps the previous checkpoint in a memory-mapped scratch file instead of in memory. |
| **residual** | What is left after a prediction and is actually stored. |
| **round (r12, r43, ...)** | One numbered benchmark run; its raw output is `research/ckpt-pub/results/rN_result-<runner>.txt`. |
| **row order** | In GGUF repo mode, the stored order of rows of a reference tensor whose rows a converter permuted: uint32 `perm`, zstd'd, once per reference tensor (`pm`, row length `pc`, `_ref_perm`, 13.9). |
| **rule** | A recovered generating law of the data: "value = reference + n x step", "changed values were multiplied by one number", "code = round((ref - c) / a)". The project's stated principle is to store the rule and the residual. |
| **"same" pass** | Block mode 11 with count 0: the block equals its reference; five bytes. (5.4) |
| **scalars** | The per-step numbers of a replay (bias corrections, step size, decay factors), computed by the writer and stored so that the reader never evaluates a power. (11.3) |
| **seat (reference seat)** | In the GGUF container, the one stored occurrence of a tensor (its finest type anywhere in the repository) from which every other occurrence is predicted. (13.6) |
| **side list** | The list of values that did not fit a small symbol and are stored whole. |
| **single** | Coding without a reference: the exponent field is entropy-coded, sign and mantissa are raw (modes 1, 3, 7). (4.4) |
| **"small" pass** | Block mode 12: each value's step from the reference as one byte symbol, with an escape for far values. (5.5) |
| **state (replay)** | A dict: tensor name to its float32 parts (`w`, `m`, `v` or `w`, `buf`). |
| **step** | In the delta coder, a difference of ordered integers (one step = the next representable float). In the rules, the grid spacing `s`. In training, one optimizer update. |
| **stored block** | Block form 6: the values as they are, used when coding would be larger. (3.3) |
| **stride** | In `fdli`, the row length of a grid; 0 for a plain sequence. |
| **symbol** | The quantity an entropy coder codes with a frequency table. |
| **three-pass unpack** | The order in which a GGUF container is rebuilt: segments stored on their own, then segments predicted from a seat, then links. (13.6) |
| **token** | In `fdli`, the entropy-coded part of a value: the value itself below 16, else its bit length and the two bits after the leading one. (15.4) |
| **ulp** | Unit in the last place: the gap between a float and the next representable one. |
| **upstream weights** | The model's original weights (e.g. a published safetensors file) used as an external prediction reference; named, not stored; paired with packed tensors by measured content (`_is_st`, `_st_tensors`, `_pair`, 13.9). |
| **version** | In `mlcodec.versions`, one fine-tune held as packed differences next to its base on a device. Also the format version byte of a stream. |
| **wrapper** | A block form that splits a block and codes the parts as inner blocks: zero wrapper, mixed-width wrapper, dictionary. (5) |
| **zero wrapper** | Block form 9: a bitmap of the non-zero values, then only those values. (5.1) |
| **zigzag** | The map of signed integers to unsigned ones that puts small magnitudes first: 0, -1, 1, -2, 2 become 0, 1, 2, 3, 4. |

## Added 2026-12-03: codebook types and exact re-quantisation

- **Codebook type**: a quant type whose block stores, for each group of 4 or 8 weights, the index of a row of a fixed
  table of magnitudes (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S). MATH 13.10.
- **Group**: the 4 or 8 consecutive weights that share one codebook row.
- **Sign code**: stored sign XOR the sign predicted from the reference.
- **Parity rule**: in IQ2_XXS, IQ2_XS, IQ3_XXS seven signs are stored for eight weights; the eighth makes the number of
  negatives even. The quantiser flips the weight of least weighted square when the count is odd.
- **Rank code**: the rank of the stored codebook row among the K rows nearest to the reference group, by squared
  distance; 0 = the nearest.
- **Candidate table**: for every lattice point of the codebook's levels, the K nearest rows (built once per type).
- **Escape**: the code K + row, used when the stored row is not among the candidates.
- **Shift code** (IQ1 types): stored shift (+1/8 or -1/8) XOR the predicted shift.
- **Multiplier**: the 4-bit (IQ1: 3-bit) integer that scales the block's d for one sub-block.
- **Law coding 3 / 4 / 5**: how a segment's law is predicted - codebook law from the sub-block maxima; ggml's
  importance-matrix search; the plain search of a build with fused products.
- **Importance matrix**: one number per input column of a tensor (mean squared activation), used by ggml as a weight
  in its scale search. File `imatrix.dat` / `*.imatrix`; kept inside the container when given to `pack`.
- **Matrix search**: the search ggml runs when it has an importance matrix (`quantize_row_*_impl`); another
  algorithm than the plain one.
- **Fused product / build mask (`fz`)**: a * b + c computed with one rounding. Which products a build of the
  quantiser fused is a 64-bit mask, found by search on real tensors and stored per segment.
- **The quantiser's own rounding (`cq`)**: codes computed with the unrounded float scale, as ggml does, instead of
  the stored fp16 scale.
- **Whole law of a block exact**: every law integer of the block (d, dmin, scales, mins) predicted right; the
  measure used for exact re-quantisation.
- **Coder name `IQ3_S+`**: the C library's name for IQ3_S coded the codebook way (not a GGUF type id).
- **Exact re-quantisation of a codebook tensor (`cx`)**: ggml's quantiser for the type is run again on the float
  tensor (and the importance matrix); the container keeps only the patch list. MATH 13.12.
- **Patch list**: the blocks where the re-computed bytes are not the file's: their indices and stored XOR re-computed.
- **Lattice point**: the levels a group of weights rounds to at one scale; it is either a row of the codebook ("on the
  grid") or has a list of neighbour rows.
- **Neighbour search**: the choice, among a lattice point's neighbour rows, of the one with the smallest weighted
  squared distance to the group at the current scale.
- **Own sites (`gz`)**: the 13 products inside the codebook quantiser routines that a build may fuse.
- **Reading through fp16 (`h16`)**: the reference float is converted to fp16 and back before the quantiser runs,
  because the uploader quantised an F16 file of the model.
