# mlcodec: the mathematics of every stage

This document states, for each mechanism in the code, the problem, the notation, the exact transform as the code
performs it (with `file:line`), a short proof that it is lossless, the cost model, and the limits.
Line numbers refer to the working copy of 2026-12-02 at 17:10 (branch `gguf`, HEAD `3f7391a`, package version
string `0.2.11`). Commits `abd076b` (16:53) and `3f7391a` (17:04) landed while this was being written;
references into the four files the first one shifted were re-pointed afterwards.

Words used with a fixed meaning: **measured** = a results file in the repository shows the number; **computed** =
arithmetic on data without the coder; **checked here** = I re-derived the formula in a few lines of Python while
writing this document (a transcription of the C, not the C itself). Where I am not sure, the text says so.

Formulas checked here numerically (script not kept in the repository): the float to ordered-integer map (all 65 536
16-bit patterns; float32 `nextafter` = +1), zigzag and its inverse, the delta symbol and the mode-13 symbol round
trips, both rANS coders (encode and decode recurrences inverse to each other, reciprocal equal to exact division,
final states), the integer coder's token rule (all 256 tokens reachable, exact inverse), the fixed-point $\log_2$,
package-merge against a brute-force optimum, the float32 to float16 narrowing test against IEEE conversion, the
bfloat16 rounding formula, the integer coder's predictors and their inverses modulo $2^{64}$, and the wrap-around
identity of the versions ladder. All passed.

## Contents

1. [Notation](#1-notation)
2. [Floats as ordered integers](#2-floats-as-ordered-integers)
3. [Stream, blocks, block forms](#3-stream-blocks-block-forms)
4. [The delta coder and the single coder](#4-the-delta-coder-and-the-single-coder)
5. [Wrappers and passes: zeros, mixed widths, dictionary, same, changed, small](#5-wrappers-and-passes)
6. [Profiles and the choice by storage throughput](#6-profiles-and-the-choice-by-storage-throughput)
7. [rANS as implemented](#7-rans-as-implemented)
8. [Length-limited prefix codes](#8-length-limited-prefix-codes)
9. [Checksums, index, robustness](#9-checksums-index-robustness)
10. [Checkpoint prediction](#10-checkpoint-prediction)
11. [Exact replay of an optimizer step](#11-exact-replay-of-an-optimizer-step)
12. [Whole-number rules](#12-whole-number-rules)
13. [GGUF repo mode](#13-gguf-repo-mode)
14. [The versions ladder](#14-the-versions-ladder)
15. [The integer coder `fdli`](#15-the-integer-coder-fdli)

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| $W$ | width of a value in bits, 16 or 32 |
| $u, t, r$ | bit patterns (unsigned $W$-bit integers) of a value, of the target, of the reference |
| $s(u)$ | sign bit, $u \gg (W-1)$ |
| $\operatorname{mag}(u)$ | magnitude bits, $u \bmod 2^{W-1}$ |
| $o(u)$ | ordered integer of $u$ (section 2) |
| $\zeta(d)$ | zigzag: $2d$ for $d \ge 0$, $-2d-1$ for $d<0$ |
| $\ell(z)$ | bit length: $0$ for $z=0$, else $\lfloor \log_2 z \rfloor + 1$ |
| $E(u)$ | exponent class, $(u \gg \text{ESHIFT}) \bmod 256$ with ESHIFT $=7$ for $W=16$ and $23$ for $W=32$ (`src_c/fdl4_tpl.h:13,19,22`) |
| $\operatorname{fl}_{32}, \operatorname{fl}_{64}$ | rounding to the nearest float32 / float64, ties to even |
| $n$ | number of values in a tensor or block |

Float layouts (sign, exponent, mantissa bits): float16 (1, 5, 10), bfloat16 (1, 8, 7), float32 (1, 8, 23). The coder
works on bit patterns; float16 and bfloat16 both use $W=16$ and the same code path. The only place the layout enters
is $E(u)$: for bfloat16 and float32 it is exactly the 8-bit exponent field; for float16 it is the 5 exponent bits
followed by the top 3 mantissa bits, i.e. a finer class than the exponent.

---

## 2. Floats as ordered integers

### 2.1 Problem

IEEE floats are sign-magnitude. Two neighbouring negative numbers differ by $-1$ in their bit pattern read as an
unsigned integer and by $+1$ in value order, and $+0$ and $-0$ are $2^{W-1}$ apart. A plain integer difference of bit
patterns is therefore not small for small changes of a negative value or for a sign change.

### 2.2 The map

`src_c/fdl4_tpl.h:28`:

$$o(u) = \operatorname{int}_W\bigl(u \oplus (s(u)\cdot(2^{W-1}-1))\bigr)$$

where $\operatorname{int}_W$ reads a $W$-bit pattern as a two's-complement integer. Written out:

$$o(u) = \begin{cases} \operatorname{mag}(u) & s(u)=0 \\ -\operatorname{mag}(u)-1 & s(u)=1 \end{cases}$$

The inverse (`src_c/fdl4_tpl.h:29`) applies the same XOR to the low $W$ bits of $o$. The same map appears as
`pl_ord` / `pl_unord` (`src_c/fdl4_tpl.h:150-151`), as the unsigned involution `ord16` / `ord32`
(`src_c/fdl4.c:738`), in Python as `_ordi` / `_unordi` (`mlcodec/rules.py:43-57`) and `_ordn`
(`mlcodec/versions.py:41-42`).

**Proposition 1.** $o$ is a bijection from $W$-bit patterns onto $[-2^{W-1},\,2^{W-1}-1]$. For patterns that are not
NaN, $x < y$ as real numbers implies $o(x) < o(y)$; $o(+0)=0$ and $o(-0)=-1$; and the next representable value above
any finite $x$ has ordered integer $o(x)+1$ (with $-0$ counted as the value just below $+0$).

*Proof.* The XOR mask depends only on the sign bit and does not change it, so applying the mask twice is the identity:
bijection. For $s=0$ the magnitude bits of a positive float increase with its value (the exponent field sits above the
mantissa), so $o=\operatorname{mag}$ is increasing on $[0, 2^{W-1}-1]$. For $s=1$ a larger magnitude is a smaller
value, and $o=-\operatorname{mag}-1$ is decreasing in the magnitude, on $[-2^{W-1}, -1]$. All negatives map below all
non-negatives. Adjacent magnitudes are adjacent floats, which gives the successor property. $\square$

Checked here: exhaustively for $W=16$ against the float16 value order; for float32 on 20 000 random values with
`numpy.nextafter`.

### 2.3 Why a difference of neighbouring values is a small integer

Let $r$ be finite with unit in the last place $\operatorname{ulp}(r) = 2^{e-p}$, where $e$ is its exponent and $p$
the number of mantissa bits (23, 10 or 7). If $t$ has the same sign and exponent as $r$,

$$o(t)-o(r) = \frac{t-r}{\operatorname{ulp}(r)}$$

exactly, for either sign: for positive values $o=\operatorname{mag}$ and the magnitudes differ by
$(t-r)/\operatorname{ulp}$; for negative values $o=-\operatorname{mag}-1$ and the magnitudes differ by
$-(t-r)/\operatorname{ulp}$. Across an exponent boundary the count of representable steps between $r$ and $t$ is
still $o(t)-o(r)$ by Proposition 1. Hence a relative change $\varepsilon$ of a value gives
$\lvert o(t)-o(r)\rvert \approx \lvert\varepsilon\rvert\, 2^{p}\, m$ with $m\in[1,2)$ the significand, and the bit
length of the difference is about $p + \log_2\lvert\varepsilon\rvert + 1$. An absolute change $\delta$ gives about
$\log_2(\lvert\delta\rvert / \operatorname{ulp}(r))$ bits, which depends on the exponent of $r$: this is why the
exponent class of the reference is the coding context (section 4).

A sign change is the one case that stays expensive in ordered integers: from $+a$ to $-a$ the difference is about
$2a/\operatorname{ulp}$ steps. Mode 13 (section 4.5) treats it separately.

### 2.4 float32 values that are really 16-bit numbers

**Problem.** Tensors saved as float32 often hold values that came from bfloat16 or float16. Coding them at 32 bits
wastes the 16 bits that are a function of the other 16.

**Three kinds** (`src_c/fdl4.c:214-230`, `269-289`):

| kind | condition on every float32 pattern $u$ | 16-bit value $h$ | inverse |
|---|---|---|---|
| 1 | $u \bmod 2^{16} = 0$ (a bfloat16 in the high half) | $u \gg 16$ | $h \ll 16$ |
| 3 | $\operatorname{mag}(u)=0$, or exponent field in $[113,142]$ and the low 13 mantissa bits zero (an IEEE half that is zero or normal) | $(s \ll 15) \mid ((\operatorname{mag}(u) \gg 13) - \mathtt{0x1C000})$, or the signed zero | $(s \ll 31) \mid ((\operatorname{mag}(h) + \mathtt{0x1C000}) \ll 13)$ |
| 2 | $u$ is exactly representable as an IEEE half, including subnormal halves (exponent field in $[103,112]$ with enough trailing zero bits), infinities and NaNs whose low 13 mantissa bits are zero | `f32_to_f16` (`fdl4.c:215-223`) | `f16_to_f32` (`fdl4.c:224-230`) |

The constant $\mathtt{0x1C000} = 112 \cdot 2^{10}$ is the difference of the exponent biases ($127-15$) placed at the
half's exponent position. Kind 3 is the vectorisable special case of kind 2.

**When it applies.** Per block, and only when *every* value of the block qualifies:

- without a reference: `enc_vals32` (`fdl4.c:445-464`); a sample (`scan32`, `fdl4.c:382-394`) decides which test to run
  on the whole block first;
- with a reference: `enc_delta` (`fdl4.c:616-628`) narrows only when every value of the target **and** of the
  reference block qualifies for the same kind;
- when only a part of the block qualifies, the mixed-width wrapper splits it (section 5.2).

The block then starts with the byte `0x80 | kind` and continues as a 16-bit block.

**Lossless.** For each kind the map $u \mapsto h$ restricted to the patterns that pass the test is injective, with
the inverse given in the table: kind 1 drops 16 zero bits; kinds 2 and 3 are the exact IEEE widening run backwards.
The encoder runs the test on all $n$ values before choosing the kind (`fdl4.c:451,454,455,457-458,461-464`), so the
decoder's inverse (`fdl4.c:604-612`, `633-644`) reproduces every pattern. Checked here: `f32_to_f16` equals the
inverse of numpy's float16 to float32 conversion on all 65 536 halves (NaNs excepted, where numpy may quieten the
payload), and its accept/reject decision equals "the value survives a float32 to float16 to float32 round trip" on
300 000 random patterns.

In the delta case the decoder narrows the reference without testing it (`fdl4.c:636-638`; a value that does not
convert becomes 0). If the reference is not the one used at encode time the block checksum fails (section 9).

**Limit.** The test is all-or-nothing per block (or per wrapper part). A single value with a non-zero low half sends
the block to the mixed-width wrapper or to the 32-bit coder.

### 2.5 A reference held in another float type

`mlcodec/__init__.py:98-120` (`_cast_bits`, `_cast_ref`) converts a *reference* to the target's float type before
coding; the conversion is recorded as `ref_cast` in the file footers. Widening is exact. Narrowing to float16 is
numpy's IEEE conversion. Narrowing to bfloat16 is integer arithmetic on the float32 pattern $b$
(`mlcodec/__init__.py:113`):

$$h = \begin{cases} b \gg 16 & \text{exponent field} = 255 \\ (b + \mathtt{0x7FFF} + ((b \gg 16) \bmod 2)) \gg 16 & \text{otherwise} \end{cases}$$

which is round-to-nearest, ties-to-even on the top 16 bits (checked here on 400 000 random patterns). This is a
*prediction*, not a transform of the target: the target is still coded exactly against the converted reference, so
a rounding choice affects size, never correctness, provided writer and reader compute the same bits. They do: the
bfloat16 formula is integer-only and the float16 path is one IEEE conversion.

---

## 3. Stream, blocks, block forms

### 3.1 Layout

`fdl4_encode3` (`src_c/fdl4.c:1013-1024`) writes

```text
header[24] = "FDL4" | W | 0x88 | version 1 | 0 | n (u64) | B (u64)
index[nblocks * 20] = per block: payload offset (u64), payload length (u32), checksum (u64)
block payloads in block order
```

with block size $B=\min(n, 2^{20})$ ($B=1$ for $n=0$) and $\lceil n/B \rceil$ blocks. The byte `0x88` is
`NL | NLF << 4` (8 rANS states, 8 fast bit streams; `fdl4.c:66,72,1019`); a decoder rejects any other value
(`fdl4.c:1034`). Blocks are coded independently.

### 3.2 Block forms

The first byte of a block payload selects the form (decoder dispatch: `fdl4.c:885-911`,
`src_c/fdl4_tpl.h:815-838`).

| first byte | name in this document | needs a reference | section |
|---|---|---|---|
| 0 | DELTA, rANS | yes | 4.1-4.3 |
| 1 | SINGLE, rANS | no | 4.4 |
| 2 | DELTA, prefix codes (32-bit only) | yes | 4.6 |
| 3 | SINGLE, prefix codes (32-bit only) | no | 4.6 |
| 6 | stored | no | 3.3 |
| 7 | 16-bit planes, SINGLE | no | 4.7 |
| 8 | 16-bit planes, DELTA | yes | 4.7 |
| 9 | zero wrapper | no | 5.1 |
| 10 | mixed-width wrapper (kinds 1, 3) and dictionary (kind 4) | no | 5.2, 5.3 |
| 11 | unchanged values marked ("same" when the count is 0, "changed" otherwise) | yes | 5.4 |
| 12 | small steps as bytes ("small") | yes | 5.5 |
| 13 | compact DELTA with the wider symbol | yes | 4.5 |
| `0x81..0x83` | narrowed to 16 bits, kind 1..3; a 16-bit block follows | either | 2.4 |

### 3.3 The stored block and the size bound

`enc_one` (`fdl4.c:850-855`): if the coded length exceeds the raw size $nW/8$, the payload is the byte 6 followed by
the raw values. Hence every block satisfies $\text{len} \le nW/8 + 1$ and a whole stream satisfies

$$\text{size} \le 24 + 20\lceil n/B\rceil + nW/8 + \lceil n/B\rceil .$$

`fdl4_bound` (`fdl4.c:1005-1008`) returns a much larger number: it is the buffer the encoder needs *while* a block is
being written (`blk_bound`, `fdl4.c:267`), not the bound on the result.

---

## 4. The delta coder and the single coder

### 4.1 DELTA: transform

For each value (`src_c/fdl4_tpl.h:717-721`):

$$d = o(t)-o(r) \in [-(2^W-1),\ 2^W-1], \qquad z=\zeta(d) \in [0,\ 2^{W+1}-1], \qquad L=\ell(z) \in [0,\ W+1].$$

The difference is taken in 64-bit integers, **not** modulo $2^W$; that is why the symbol alphabet has $W+2$ entries
(`NSDW` = 18 and 34, `src_c/fdl4.c:207,210`). The zigzag is computed as `((uint64_t)d << 1) ^ (uint64_t)(d >> 63)`.

- **Symbol:** $L$, entropy-coded.
- **Context:** $c = E(r)$, the exponent class of the reference value (256 classes). The `MAXOWN` = 63 most frequent
  classes of the block get a table of their own; all other classes share table number `ncls`
  (`fdl4_tpl.h:731-738`). The list of own classes is stored in the block.
- **Raw bits:** for $L \ge 1$ the $L-1$ bits of $z$ below its leading one, in value order, least significant bit
  first in a byte stream (`fdl4_tpl.h:748-756`). For $L \in \{0,1\}$ nothing.

Decoder (`fdl4_tpl.h:874-884`): $z = [L \ne 0]\cdot 2^{L-1} + \text{raw}$, $d=\zeta^{-1}(z)$,
$t = o^{-1}(o(r)+d)$.

### 4.2 DELTA: lossless

$z \mapsto (L, z \bmod 2^{L-1})$ is injective because $L$ fixes the position of the leading one. $\zeta$ is a
bijection $\mathbb{Z} \to \mathbb{N}$. $o$ is a bijection (Proposition 1), and the decoder has the same $r$, so
$o^{-1}(o(r) + (o(t)-o(r))) = t$. The context $E(r)$ is a function of the reference only, so the decoder can select
the table before it knows $t$. $\square$ (Checked here for $W=16,32$ on random pairs.)

### 4.3 DELTA: cost model

Let $h_c(L)$ be the count of symbol $L$ in class $c$ and $T_c=\sum_L h_c(L)$. The encoder's estimate
(`fdl4_tpl.h:723-726`, `src_c/fdl4.c:149-157`) is the empirical conditional entropy plus the raw bits:

$$\text{bits}_\Delta \approx \sum_c \sum_L h_c(L)\,\bigl(\log_2 T_c - \log_2 h_c(L)\bigr) \;+\; \sum_i \max(L_i-1,\,0).$$

The logarithm is `ilog2q` (`fdl4.c:143-148`), a 16.16 fixed-point $\log_2$ by repeated squaring: write
$v = 2^e x$ with $x\in[1,2)$; sixteen times square $x$, emit the bit "$x^2 \ge 2$" and halve $x$ if it was set.
All integer, so the estimate (and every choice built on it) is identical on every machine. Checked here: the result
never exceeds $\log_2 v$ and falls short by at most one unit of $2^{-16}$.

What the stream really costs on top: the tables (3 bytes per used symbol plus 3 per table, `fdl4_tpl.h:788-794`),
32 bytes of final rANS states, the loss from quantising probabilities to multiples of $1/2048$ (section 7.4), and
up to 7 padding bits.

### 4.4 SINGLE

Used when there is no reference, or when DELTA is estimated to be larger (`fdl4_tpl.h:728`). Each value is split as

- **symbol** $E(t)$ (8 bits, one table, no context);
- **raw field** of $W-8$ bits: the $SK=W-9$ low mantissa bits shifted left by one, with the sign in bit 0
  (`fdl4_tpl.h:23,776`); one byte for $W=16$, three bytes for $W=32$.

Inverse: $t = (\text{sign} \ll (W-1)) \mid (E \ll SK) \mid (\text{raw} \gg 1)$ (`fdl4_tpl.h:894`). The split is a
partition of the $W$ bits, hence a bijection.

Cost: $n\,H(E(t)) + n(W-8)$ bits. The mantissa and sign are assumed incompressible; FINDINGS.md section 0 reports
that this assumption holds for bfloat16 weights and fails for truncated or quantised data ("raw-plane skew", listed
there as missing).

**DELTA or SINGLE.** `fdl4_tpl.h:728` chooses DELTA iff

$$\Bigl\lfloor \tfrac{\text{cd}}{2^{16}} \Bigr\rfloor + \text{rawbits} \;\le\; 16\,\Bigl\lfloor \tfrac{\text{cs}}{2^{16}} \Bigr\rfloor + n\,(SK+1)$$

where cd is the DELTA table cost above and cs is the entropy of $E(t)$ measured on every 16th value
(`fdl4_tpl.h:722`), hence the factor 16.

### 4.5 Mode 13: sign flag, magnitude difference, two more bits

Compact profile, blocks of at least 4096 values (`fdl4_tpl.h:712`, `575-646`).

$$f = s(t) \oplus s(r), \qquad d' = \operatorname{mag}(t)-\operatorname{mag}(r), \qquad z=\zeta(d') < 2^{W}.$$

With $\text{sh} = \max(\ell(z)-3,\,0)$ (`61 - clzll(z | 4)`, `fdl4_tpl.h:592`) the symbol is

$$\sigma = \bigl(4\,\text{sh} + (z \gg \text{sh})\bigr) \;\mid\; (f \ll \text{XSH}), \qquad \text{XSH} = 6\ (W=16),\ 7\ (W=32).$$

For $z<4$ the low part is $z$ itself; for $z \ge 4$ it is $4(\ell(z)-2) + b$ where $b$ are the two bits below the
leading one. The remaining $\text{sh}$ low bits of $z$ are raw. The largest low part is $4\cdot14+3=59<64$ for
$W=16$ and $4\cdot30+3=123<128$ for $W=32$, so the flag bit never collides. Context: $E(r)$ with the same
own-classes rule as mode 0. Decoder (`fdl4_tpl.h:683-697`): rebuild $z$ from the symbol's leading bits and the raw
bits, then

$$t = \bigl((r \oplus (f \ll (W-1))) \wedge 2^{W-1}\bigr) \;\mid\; \bigl((\operatorname{mag}(r) + \zeta^{-1}(z)) \bmod 2^{W-1}\bigr).$$

*Lossless:* $(s(t), \operatorname{mag}(t)) \mapsto (f, d')$ is a bijection given $r$; $z \mapsto (\sigma_{\text{low}},
\text{raw})$ is injective as in 4.2. Checked here for both widths.

*Why.* A weight crossing zero changes $\operatorname{mag}$ little; in ordered integers the same move costs about
$\log_2(2\operatorname{mag})$ bits. The two extra bits are entropy-coded because they are far from uniform
(comment at `fdl4_tpl.h:575-580`).

*Table format.* Per table: class index, a kind byte (0: list of used symbols, 1: 256-bit map), then one 11-bit field
per used symbol holding $f-1$ (`fdl4_tpl.h:619-630`). Since $1 \le f \le 2048$ the field fits.

*Fallback.* If the estimate exceeds SINGLE (`fdl4_tpl.h:601`), the function returns 0 and the caller drops the
reference (`R = NULL`, `fdl4_tpl.h:712`). In the compact profile a block of at least 4096 values is therefore coded
as mode 13 or mode 1, never mode 0.

FINDINGS.md section 1 reports mode 13 as "the whole size gain since 0.2.9 (0.6-6 %)" and a decode cost of
"10-19 % slower than mode 0" (section 2 there).

### 4.6 Fast modes 2 and 3 (32-bit)

Same symbols as modes 0 and 1, but coded with prefix codes (section 8) of at most `HMAXD` = 8 bits (DELTA, one code
per class table) or `HMAXS` = 11 bits (SINGLE). Value $i$ goes to bit stream $i \bmod 8$; the code and the raw bits
of a value are written together as one field, code first (`fdl4_tpl.h:38-46`). The decoder keeps eight values in
flight (`fdl4_tpl.h:54-135`).

The fast mode is used only when (`fdl4_tpl.h:742`, `768`)

$$100\,(\text{prefix bits} + \text{rawbits}) \le 103\,(\text{entropy bits} + \text{rawbits})$$

(for SINGLE: $100\,\text{hb} \le 103\,\text{rb} + n$); otherwise the block falls through to rANS **even in the fast
profile**. So "fast" bounds the size loss against the compact coder by 3 % per block by construction.

### 4.7 16-bit planes: modes 7 and 8

For $W=16$ and any profile except compact (`fdl4_tpl.h:706-708`, `138-573`).

**Mode 7 (SINGLE).** Rotate $t$ left by one bit; the high byte (bits 7..14 of $t$, i.e. $E(t)$) is the coded byte,
the low byte (low 7 bits and the sign) is the raw byte (`fdl4_tpl.h:155-197`). Layout: `[7][raw plane, n bytes]
[codes section]`.

**Mode 8 (DELTA).** $z = \zeta(o(t)-o(r)) < 2^{17}$. Each class $c=E(r)$ has a shift $k_c \in [0,16]$. With
$q = z \gg k_c$:

- coded byte $= q$ if $q \le q_{\max}$, else the escape `PESC` = 64;
- raw plane: the low $k_c$ bits of $z$ for *every* value (also escaped ones), packed;
- side list: for each escaped value the whole $z$ in 17 bits.

Layout: `[8][k table, 256 bytes][side count u32][raw length u32][raw plane][side list][codes section]`
(`fdl4_tpl.h:518-520`). Decoder (`fdl4_tpl.h:310-321`, `549-571`): $z = q\,2^{k_c} + \text{raw}$, replaced by the
side-list entry where the coded byte is 64; then $t = o^{-1}(o(r)+\zeta^{-1}(z))$.

*Lossless:* for $q \le q_{\max} < 64$, $z = q\,2^{k} + (z \bmod 2^{k})$ is the division identity. Otherwise the full
$z$ is stored, and 17 bits suffice. $k_c$ depends on the reference only, so the decoder knows every raw bit position
before decoding any code.

*Choice of $k_c$* (`fdl4_tpl.h:443-476`), on a sample of every `step`-th value, `step` $=\min(32,\max(1,n/1024))$:
start with (mean bit length of $z$ in the class) $-1$, clamped to $[0,16]$ (classes with fewer than 8 samples take
the block mean); then twice, with one prefix table fitted to the current quotients, move each class's $k$ by $-1$,
$0$ or $+1$ to minimise $\sum (k + \text{code length}(q) + 17\,[q \ge 64])$. The cost function is the exact coded
size under the shared table, so each round is a coordinate-descent step; it is not a global optimum.

*The code table comes from the sample* (`fdl4_tpl.h:480-489`): every quotient up to the largest one seen gets a
count of at least 1, and the escape always has a code, so any value of the full block can be coded.

*Fallbacks.* The planes layout is abandoned for the block (return 0, the compact coder takes it) when prefix codes
would cost more than 3 % **and** more than a quarter bit per value above the entropy estimate
(`fdl4_tpl.h:494`, `531`), or when more than $n/64+16$ values escape (`fdl4_tpl.h:500,508`).

**Codes section** (used by modes 7, 8, 12 and by every bitmap; `src_c/fdl4.c:300-310`, `fdl4_tpl.h:327-437`): first
byte 1 = "every symbol is the next byte"; first byte 0 = (number of code lengths $-1$), the lengths, eight stream
lengths (u32), then eight bit streams, each holding one run of $\lceil n/8\rceil$ consecutive symbols. For blocks
of at least 32 768 symbols the decoder builds a table that returns up to four symbols per 11-bit lookup and uses it
when it yields at least 1.5 symbols per lookup on average (`fdl4_tpl.h:402-413`).

---

## 5. Wrappers and passes

### 5.1 Zero wrapper (first byte 9)

Layout: `[9][count of non-zero values u32][bitmap as a codes section][inner block of the non-zero values]`. A zero
is the all-zero pattern; $-0$ is an ordinary value. Used without a reference, for blocks of at least 256 values,
when (`src_c/fdl4.c:436`, `467`)

$$\#\text{zeros} \ge n/32 \ (W=16), \qquad \#\text{zeros} \ge n/48 \ (W=32).$$

The comments give the reasoning: a zero costs about 9 bits in the plain 16-bit coder and about 26 in the 32-bit
coder, against roughly $H_2(p)$ bits per value for the bitmap. Before the full count, 64 values of every 1024 are
examined with thresholds half as strict (`fdl4.c:371-394`); blocks under 16 384 values are always counted.

*Lossless:* the bitmap and the ordered list of non-zero values determine the block (`put_nz16/32`,
`fdl4.c:348-370`). The decoder checks that the bitmap's population count equals the stored count
(`fdl4.c:312-319`).

### 5.2 Mixed-width wrapper (first byte 10, kinds 1 and 3)

A 32-bit block in which some but not all values are 16-bit numbers of kind 1 or 3 (section 2.4). Used when
(`fdl4.c:493-494`) $\max(l, h)\cdot 26 \ge n$, where $l$ counts zero low halves and $h$ exact halves ("a 16-bit
value coded as 32-bit wastes about 13 bits"). Layout: `[10][kind][count u32][bitmap][length u32 of the 16-bit part]
[16-bit part][32-bit part]`. The decoder requires $1 \le \text{count} < n$ (`fdl4.c:575`).

### 5.3 Low halves from a dictionary (first byte 10, kind 4)

**Problem.** Weights that started as 16-bit numbers and were multiplied by one float32 factor for $N$ steps
(weight decay) are no longer 16-bit numbers, but their low halves take few distinct values (CHANGELOG.md, 0.2.11:
18 values on one embedding after 1100 steps).

**Dictionary** (`dict_build`, `fdl4.c:395-430`):

1. Look at about 4096 evenly spaced values and count repeats of low halves, `dup`. Continue only if
   $\text{dup} \ge c/32 + c^2/2^{16} + 4$ with $c$ the number looked at. For uniformly random low halves the
   expected number of repeats is about $\binom{c}{2}/2^{16} = c^2/2^{17}$, so the test asks for twice chance plus a
   margin.
2. Histogram of low halves over the 64-of-1024 sample (or all values of a small block). A low half is a candidate
   when its count is at least $\max(6,\ \text{sample}/2048)$.
3. Keep the 255 most frequent, sorted ascending.

**Used when** (`fdl4.c:475`, `483`) the dictionary covers at least $1/26$ of the sample and at least $1.25$ times
as many values as plain 16-bit numbers do, and the full block confirms the $1/26$.

**Layout:** `[10][4][count u32][bitmap][dictionary size 1..255][dictionary, u16 each][length u32][high halves as a
16-bit block][one index byte per value as a codes section][remaining values as a 32-bit block]`.

*Lossless:* a covered value is $(\text{high} \ll 16) \mid D[\text{index}]$ (`fdl4.c:569-572`); the bitmap says
which values are covered. The decoder rejects an index $\ge$ dictionary size (`fdl4.c:565-566`).

*Cost:* per covered value $\approx$ (16-bit coder on the high half) $+ H(\text{index})$ instead of 16 raw low bits
plus the high half.

### 5.4 "Same" and "changed" (first byte 11)

With a reference.

- **Same:** if the block equals its reference byte for byte, the payload is `[11][count = 0]`, five bytes
  (`fdl4.c:814`).
- **Changed:** `[11][count n1 of changed values][positions][inner block]`. The inner block holds only the changed
  values, coded against the reference values at the same positions; it is a mode-12 block or an ordinary delta
  block, never another mode 11 (`fdl4.c:902`).

Positions are either a bitmap (codes section) or, when $n_1 \le n/64$, a gap list: byte 2, a length (u32), and for
each changed position the gap to the previous one minus one (the first gap is the position itself) as a
little-endian base-128 number with a continuation bit (`put_gaps` / `get_gaps`, `fdl4.c:696-725`).

*Selection* (`enc_coded`, `fdl4.c:815-824`, `834-843`): a sample (64 of every 1024 values; `scan_same`,
`fdl4.c:726-732`) must show at least half unchanged, and then the full count must satisfy $n_1 \le n/2$.

*Lossless:* positions and changed values determine the block given the reference (`put_changed`,
`fdl4.c:680-690`). The decoder checks: exactly $n_1$ positions, strictly increasing, all below $n$, gap list of
exactly the stated length (`fdl4.c:712-725`).

*Cost:* bitmap $\approx n\,H_2(n_1/n)$ bits after its prefix coding (it is coded bytewise, so less efficient than
that for very sparse maps); gap list $\approx n_1 \lceil \log_2(n/n_1)/7 \rceil$ bytes.

### 5.5 "Small": steps as bytes (first byte 12)

With a reference (`fdl4.c:733-808`). Here the difference *is* taken modulo $2^W$:

$$d = (o(t)-o(r)) \bmod 2^W, \qquad z = \zeta_W(d).$$

If $z<255$ the symbol byte is $z$ (a step of at most 127 representable values either way); otherwise the symbol is
255 and the target value itself goes to a side list. Layout: `[12][side count u32][symbols as a codes section]
[side list]`.

Accepted only when at most $n/64$ values are in the side list and the prefix-coded symbols cost at most `maxbits`
bits per value: 2 in the fast profile; 6 in the compact profile, where the result is kept only if it is the
smallest form tried (`fdl4.c:766-796`, `826`, `832-833`). The comment at `fdl4.c:761-765` records why 2: the byte
code ignores the magnitude of the number, and above about two bits per value the exponent-context coders are
smaller (round 40).

*Lossless:* for $z<255$, $t=o^{-1}((o(r)+\zeta_W^{-1}(z)) \bmod 2^W)$ (`fdl4.c:749-757`); otherwise the value is
stored verbatim. The decoder checks that the number of symbols 255 equals the side count (`fdl4.c:804-805`).

### 5.6 Order of attempts

`enc_coded` (`fdl4.c:809-848`):

| situation | level 0 | level 1 | level 2 |
|---|---|---|---|
| no reference | zero wrapper, narrowing, dictionary, mixed widths, then the block coder | same | same |
| block equals reference | "same" (5 bytes) | "same" | "same" |
| sample shows at least half unchanged, $n \ge 256$ | "changed", inner = "small" (2 bits) or delta | delta coder first; "small" (6 bits) and "changed" + "small" tried, smallest kept | not tried |
| otherwise, $n \ge 256$ | "small" (2 bits) if accepted, else delta | as above | delta only |

Level 2 is documented as "same as 0" (`fdl4.c:1009`) but skips the mode 11 / 12 attempts, because those test
`S->level == 0` (`fdl4.c:815,825`). Checked here on 200 000 float32 values with 1 % changed: level 0 wrote mode 11
(7731 bytes), level 2 wrote mode 0 (6864 bytes), level 1 wrote mode 13 (6696 bytes). See DISCREPANCIES.md.

---

## 6. Profiles and the choice by storage throughput

| profile | Python `level` | 32-bit blocks | 16-bit blocks |
|---|---|---|---|
| default ("fast") | `0` | modes 2 / 3 when within 3 % of the entropy estimate, else 0 / 1; plus 11, 12 | planes 7 / 8, else 0 / 1; plus 11, 12 |
| compact | `1` | 13 (at least 4096 values with a reference) or 0 / 1; 11 and 12 only if smaller | same, no planes |
| storage-speed ("auto") | `"auto"`, `"auto:<MB/s>"`, `"auto:<MB/s>:<threads>"` | per block, whichever of the two above has the smaller estimated load time | same |

One decoder reads all of them; the profile is not stored.

**Auto** (`mlcodec/__init__.py:129-140`, `src_c/fdl4.c:856-884`). Let $S$ be the storage throughput in bytes per
second and $P$ the number of decoding threads. The load time of a block of coded length $\text{len}$ whose decode
costs $\tau$ thread-nanoseconds is $\text{len}/S + \tau/(10^9 P)$ seconds. Multiplying by $10^9 P$:

$$T = \text{len}\cdot k_b + \tau, \qquad k_b = \frac{10^9\,P}{S}\ \ \text{(thread-nanoseconds per stored byte)}.$$

Defaults: $S = 200$ MB/s, $P$ = the machine's CPU count. Each block is coded twice (fast into `out`, compact into
`alt`) and the compact result is kept iff $T_c < T_f$ (`fdl4.c:874-884`). $\tau$ is `dec_ns` (`fdl4.c:859-873`),
a fixed cost per value by block form:

| form | ns per value |
|---|---|
| stored (6) | 0.15 |
| 16-bit planes (7, 8) | 0.8 |
| prefix codes (2, 3) | 2.0 (32-bit), 1.2 (16-bit) |
| small steps (12) | 1.4 |
| mode 13 | 5.0 |
| rANS (0, 1) | 6.0 |
| mode 11 | $0.3\,n + 4.0\,n_1$ in total |
| wrappers 9, 10 | 3.0 |

The comment says these are rounded single-thread figures from Linux x86-64 runners (rounds 43-46) and that they
are constants so that the bytes written do not depend on the writing machine. Limits: the model ignores the
machine that will read; the constants are not re-measured; and the comparison is done in `double`
(`fdl4.c:881`) in a library built without `-ffp-contract=off` (`build_lib.py:66`), so a near-tie could in principle
resolve differently under a compiler that fuses the multiply-add. I did not observe this; it is noted in
DISCREPANCIES.md as unverified.

FINDINGS.md section 1: "auto never worse than the better profile by >1.9 %" (measured, rounds 48-55 per the
results folder).

---

## 7. rANS as implemented

Asymmetric numeral systems are due to Duda; the range variant with a power-of-two total and word renormalisation
is the form used here. Two instances exist: the one in `fdl4` described in this section, and the one in `fdli`
(section 15.5).

### 7.1 Parameters

`src_c/fdl4.c:76-78`: probability resolution `SCALE` = 11 bits, $M = 2^{11}$ = `TOT`; state lower bound
$R_L = 2^{15}$; renormalisation in 16-bit words. The state $x$ always satisfies

$$x \in [2^{15},\ 2^{31}).$$

A symbol $s$ has an integer frequency $f_s \ge 1$ and a start $c_s=\sum_{s'<s} f_{s'}$, with $\sum_s f_s = M$.

### 7.2 Encoding recurrence

`put16` (`fdl4.c:122-128`), for symbol $s$:

1. if $x \ge x_{\max}(s) = f_s \cdot 2^{20}$: output the low 16 bits of $x$ and set $x \leftarrow x \gg 16$;
2. $x \leftarrow \lfloor x/f_s \rfloor \cdot 2^{11} + (x \bmod f_s) + c_s$.

*Range invariant.* $x_{\max} = (R_L \gg \text{SCALE}) \cdot 2^{16} \cdot f_s$ (`fdl4.c:114`). After step 1,
$x < f_s 2^{20}$, so $\lfloor x/f_s\rfloor < 2^{20}$ and the new $x < 2^{31}$. If step 1 fired, the shifted
$x \ge f_s 2^{4}$, so $\lfloor x/f_s\rfloor \ge 2^4$ and the new $x \ge 2^{15}$; if it did not, $x\ge 2^{15}$ and
$f_s \le 2^{11}$ give the same bound. One shift always suffices because $2^{31}/2^{16} = 2^{15} \le f_s 2^{20}$:
**at most one word per symbol**, so the step has no loop and no data-dependent branch.

*Division by multiplication.* Step 2 is evaluated as $x + \text{bias} + q\cdot(M - f_s)$ with
$q = \bigl((x \cdot \text{rcp}) \gg 32\bigr) \gg \text{shift}$, where for $f_s \ge 2$:
$\text{sh} = \lceil \log_2 f_s\rceil$, $\text{rcp} = \lceil 2^{\text{sh}+31}/f_s \rceil$, shift $= \text{sh}-1$,
bias $= c_s$ (`fdl4.c:108-120`). Then $q=\lfloor x/f_s\rfloor$ for all $x<2^{31}$ and the expression equals
step 2, since $x - q f_s = x \bmod f_s$. For $f_s=1$ the code uses rcp $=2^{32}-1$, which gives $q = x-1$, and
bias $= c_s + M - 1$; the sum is again $xM + c_s$. Checked here: both identities hold on every symbol of 30 random
streams.

Symbols are encoded **in reverse order** and words are written backwards into a buffer
(`fdl4_tpl.h:633-642`, `797-806`), so the decoder reads forwards.

### 7.3 Decoding recurrence

`get16` (`fdl4.c:129-134`):

1. $m = x \bmod 2^{11}$; $s$ = the symbol with $c_s \le m < c_s + f_s$ (table `slot`);
2. $x \leftarrow f_s \cdot \lfloor x/2^{11} \rfloor + m - c_s$;
3. if $x < 2^{15}$: $x \leftarrow x\cdot 2^{16} + \text{next word}$.

*Inverse.* Let $x_0$ be the encoder's state before step 2 of 7.2 and $x_1$ after. Then $x_1 \bmod M = (x_0 \bmod
f_s) + c_s \in [c_s, c_s+f_s)$, which identifies $s$, and $f_s\lfloor x_1/M\rfloor + (x_1 \bmod M) - c_s =
f_s \lfloor x_0/f_s\rfloor + (x_0 \bmod f_s) = x_0$. If the encoder had shifted out a word then $x_0 < 2^{15}$
(shown above), otherwise $x_0 \ge 2^{15}$; so the test in step 3 reproduces the encoder's decision. $\square$

### 7.4 Frequency normalisation

`normalise` (`fdl4.c:94-107`) for counts $h_s$ with total $T$:

$$f_s = \max\Bigl(1,\ \Bigl\lfloor \frac{h_s M + \lfloor T/2\rfloor}{T} \Bigr\rfloor\Bigr) \quad (h_s>0), \qquad f_s = 0 \quad (h_s = 0),$$

then the sum is repaired: if it is too large, the excess is taken from the currently largest frequency (never below
1), repeatedly; if too small, the whole deficit is added to the largest. This is an approximation: it does not
minimise the coded size $\sum_s h_s \log_2(M/f_s)$. The excess over the entropy is the Kullback-Leibler divergence
between $h/T$ and $f/M$; symbols with $h_s/T < 1/2048$ are over-allocated (they cost 11 bits each), which is the
price of an 11-bit table.

### 7.5 Interleaving

`NL` = 8 states (`fdl4.c:66`). Symbol $i$ uses state $i \bmod 8$. All states share **one** word stream; the
encoder, running backwards, visits the states in the reverse of the decoder's order, so the words come out in the
order the decoder consumes them. The block stores the eight final encoder states (32 bytes), the word-stream
length (u32) and the words (`fdl4_tpl.h:640-642`). The decoder runs eight independent multiply-and-look-up chains
per iteration, which hides the latency of each (`fdl4_tpl.h:863-870`).

### 7.6 The merged one-load table

For SINGLE (one table), each of the 2048 slots $m$ holds (`fdl4.c:135-141`, built at `fdl4_tpl.h:850`)

$$e_m = s \;\mid\; (f_s \ll 8) \;\mid\; ((m - c_s) \ll 20),$$

so the decoder step is one load followed by $x \leftarrow ((e \gg 8) \wedge \mathtt{0xFFF}) \cdot (x \gg 11) + (e
\gg 20)$. $f_s \le 2048$ needs 12 bits and $m - c_s \le 2047$ needs 11, which fit the fields. The context-switched
DELTA decoder keeps the two-load form (`slot`, then `fc`).

### 7.7 Stream cost and decoder safety

Expected size: $\sum_i \log_2(M/f_{s_i})$ bits $+\ 8 \cdot 32$ bits of final states $+$ tables, within one word.
The decoder verifies that every table sums to exactly 2048 (`fdl4_tpl.h:666,849`), gives classes without a table a
harmless one-symbol table (`fdl4_tpl.h:671,854`), bounds every read by the word-stream end (`fdl4_tpl.h:678-682`,
`863-873`), and checks that the raw bits the decoded symbols call for are present before reading them
(`fdl4_tpl.h:689-690`, `876-877`). The final states are not checked against a known value in `fdl4` (they are in
`fdli`); integrity rests on the block checksum.

---

## 8. Length-limited prefix codes

### 8.1 Construction

`huff_lengths` (`src_c/fdl4.c:162-190`) is the package-merge algorithm of Larmore and Hirschberg. For symbols with
positive counts, sorted ascending (stable, so ties are broken by symbol order), and a length limit $\Lambda$:

- level 0 is the sorted list of leaves;
- level $j$ is the merge, by weight, of the leaves with the "packages" formed from consecutive pairs of level
  $j-1$ (a leaf wins a tie against a package);
- the code length of a symbol is the number of times it occurs among the first $2n-2$ items of level
  $\Lambda - 1$.

A single symbol gets length 1. Limits used: 8 for the DELTA class tables (decode tables of 256 entries), 11 for
SINGLE, byte sections and the planes (one table of 2048 entries) (`fdl4.c:74-75`).

Codes are canonical in (length, symbol) order, stored bit-reversed because the bit streams are read from the low
bit (`huff_codes`, `fdl4.c:191-198`; decode table `huff_table`, `fdl4.c:199-205`). Only the lengths are stored in
the stream.

### 8.2 What is optimal

Package-merge returns lengths that minimise $\sum_s h_s\,\ell_s$ among all prefix codes with $\ell_s \le \Lambda$.
Checked here: equal to a brute-force minimum over all Kraft-feasible length vectors for 300 random small alphabets,
and equal to the Huffman cost whenever the limit does not bind. Integer arithmetic and deterministic ties make the
lengths identical on every machine.

### 8.3 What is approximated

- A prefix code spends a whole number of bits per symbol: up to one bit more than the entropy per symbol in the
  worst case. The encoder controls this with the 3 % rule (sections 4.6, 4.7) against the entropy estimate of
  section 4.3; that estimate is itself an order-0 (per class) empirical entropy, not a bound on what a better
  model could reach.
- In mode 8 the table is fitted to a sample of the block with add-one smoothing on the quotients below the
  largest one seen (`fdl4_tpl.h:480-489`), so it is optimal for the smoothed sample, not for the block.
- The limit 8 for DELTA trades size for a 256-entry table per class.
- The comment above the function (`fdl4.c:159-161`) describes an older heuristic (start from
  $\lceil\log_2(T/h)\rceil$, clamp, repair); the code below it is package-merge. See DISCREPANCIES.md.

---

## 9. Checksums, index, robustness

### 9.1 The block checksum

`hash64` (`src_c/fdl4.c:246-265`). Let $\operatorname{fold}(a,b) = \operatorname{lo}_{64}(ab) \oplus
\operatorname{hi}_{64}(ab)$ for the 128-bit product, $K_0..K_7$ the constants `HXK`, and $\text{len}$ the byte
length. Eight lanes start at $S_k = K_k + \text{len}\cdot K_{(k+3) \bmod 8}$. For every full 128 bytes, with
$a_k, b_k$ the two little-endian 64-bit words of the $k$-th 16-byte piece:

$$S_k \leftarrow \operatorname{fold}(a_k \oplus K_k,\ b_k \oplus S_k).$$

Remaining 16-byte pieces go to lanes $0,1,\dots$ in turn with $K_{(k+5) \bmod 8}$; a final partial piece is
zero-padded and folded into lane 7 together with its length. Finalisation: $h = \text{len} \oplus K_6$; for
$k=0..7$: $h \leftarrow \operatorname{fold}(h \oplus K_k,\ S_k \oplus K_{(k+1) \bmod 8}) + S_k$; then
$h \leftarrow h \oplus (h \gg 32)$, $h \leftarrow h K_1$, $h \leftarrow h \oplus (h \gg 29)$.

The lane's previous state is a factor of the product, so the order of the data matters. Whole-number arithmetic,
little-endian reads: the same value on every machine; a known-answer test is built into the self-test program
(`fdl4.c:1112-1113`). It is **not** cryptographic and there is no proof of its collision behaviour in the
repository; "a damaged block is detected except with probability about $2^{-64}$" is the usual heuristic for a
well-mixed 64-bit hash, not a theorem about this function.

The checksum is taken over the **decoded values** of the block (`fdl4.c:968`, `992`), so it verifies the whole
chain payload + reference + decoder at once: a correct payload decoded against a wrong reference fails too.

### 9.2 Index

One 20-byte entry per block: payload offset, length, checksum (`fdl4.c:241-243`, `971`). Blocks are written in
block order regardless of thread timing (`fdl4.c:975-981`): a thread that finishes block $j$ waits until blocks
$0..j-1$ have been placed. So the stream is a function of (input, level, $k_b$) only. The index allows any block to
be decoded alone; the Python package does not expose block-level random access, only tensor-level access in the
container footers.

### 9.3 What the decoder guarantees

- **Memory safety on arbitrary input.** `fdl4_decode2` validates the header against the caller's $n$ and $W$
  (`fdl4.c:1031-1043`), every index entry against the input length (`fdl4.c:984`), and every block decoder bounds
  its reads; blocks within 64 bytes of the end of the input are decoded from a zero-padded copy (`fdl4.c:986-990`,
  `PADB`). CHANGELOG.md records sanitizer runs on damaged inputs (e.g. 0.2.7: 21 800 damaged inputs per system,
  no report). I did not re-run them.
- **Detection.** Return codes: 1 not an fdl4 stream of a known version, 2 value count or block size mismatch,
  3 width or index mismatch, 4 a block does not parse, 5 checksum mismatch (`fdl4.c:1027-1030`).

### 9.4 What a flipped byte can and cannot do

Checked here on a 3000-value float32 tensor (400 random single-bit flips per case; a spot check, not a study):

| where the bit is flipped | outcome |
|---|---|
| anywhere in a version-1 `fdl4` stream | 395 rejected, 5 harmless (identical values), 0 wrong |
| payload of a version-0 stream (no checksum; readers still accept version 0) | 392 silently wrong, 5 rejected, 3 harmless |
| the version byte (offset 6) of a one-block stream, 1 to 0 | decodes to the right values, but the checksum is no longer verified |

Consequences:

1. A single flipped byte in a version-1 stream cannot yield wrong tensor values except through a checksum
   collision. It can make the stream unreadable.
2. The protection is switched by one byte of the header. Two errors (version byte and payload) can pass. The
   Python layer accepts version 0 as well (`mlcodec/__init__.py:44,60`).
3. The JSON footers of `FDLS0001`, `FDLT0001`, `FDLT2CKP` and the JSON metadata blob of `FDLT2CKP` carry no
   checksum. Checked here: flipping one digit of a metadata value (`"step": 1000` to `1001`) is returned without
   error, and flipping one letter of a tensor name in an `FDLS0001` footer returns the tensor under the changed
   name. Offsets, lengths, dtypes and shapes are cross-checked against the payloads, so most footer damage is
   caught, but not all.
4. `FDL4STRM` stores block payloads without the index entry, so the fdl4 checksum is dropped; each payload and each
   reference block is covered by a BLAKE2b-128 digest instead (`mlcodec/__init__.py:335-336`, `420`, `433`), and
   the block is decoded through a version-0 header (`mlcodec/__init__.py:437-445`).
5. Raw (non-float) payloads carry a BLAKE2b-128 digest in the footer (`mlcodec/__init__.py:516`).
6. Other containers: `MLRSTEP1` and `MLCVERS1` protect their JSON header with a 64-bit BLAKE2b
   (`mlcodec/replay.py:147,163`; `mlcodec/versions.py:386,397`); `MLCVERS1` also digests each version's payload and
   verifies two position-weighted sums of the rebuilt weights; `FDLGGUF1` verifies the SHA-256 of every rebuilt
   file (`mlcodec/gguf_repo.py:734-739`); `FDLRULE1` has no checksum of its own, and its bit-packed integer
   streams (section 12.5) have none at all; `FDLI` (version 2) stores a 64-bit checksum of the original bytes and also
   checks the final rANS states (section 15.7).

---

## 10. Checkpoint prediction

### 10.1 Problem

Between two checkpoints, parts of the optimizer state and of the weights change by a known rule rather than by
noise. Coding the new tensor against *the rule applied to the old tensor* leaves a smaller residual than coding it
against the old tensor.

### 10.2 The Adam / AdamW update

With gradient $g_t$, learning rate $\eta$, decay rates $\beta_1,\beta_2$, weight decay $\lambda$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2,$$

$$\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1}(1-\eta\lambda) - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}\quad\text{(AdamW)}.$$

Where the gradient of an element is exactly zero for $K$ steps (rows of an embedding that the batches did not
touch):

- $v \leftarrow \beta_2 v$ each step: $K$ float32 multiplications;
- $m \leftarrow m - (1-\beta_1)\,m$ each step (PyTorch computes the first moment as a `lerp`, i.e. in this form);
- an element with $m=0$: $\theta \leftarrow \theta\cdot \operatorname{fl}_{32}(1-\eta\lambda)$ each step.

### 10.3 The three predictions

Record kinds in the footer and their definition (`src_c/fdl4.c:1046-1075`; NumPy definition
`mlcodec/torch_ckpt.py:468-497`). $x$ is a float32 reference value, $c \in (0,1)$.

| kind | reference used |
|---|---|
| `pow` | $\operatorname{fl}_{32}(\operatorname{fl}_{64}(x \cdot c))$, $c$ a float64 (typically $\beta^K$) |
| `mul32`, steps $K \le 256$ | $K$ times $x \leftarrow \operatorname{fl}_{32}(x \cdot c)$, $c$ a float32 value |
| `fma`, steps $K \le 64$ | $K$ times $x \leftarrow \operatorname{fl}_{32}(\operatorname{fl}_{64}(x - c\,x))$, $c$ a float32 value; a NaN result is stored as `0x7FC00000` |

then optionally $x \leftarrow \max(x, \text{floor})$ (Adamax keeps $\max(\beta_2 u, \epsilon)$).

In `fma` the product $c\,x$ of two float32 values has at most 48 significant bits and is exact in double; the
subtraction is rounded once in double and once more on conversion to float32. For decay constants such as
$1-\beta_1 = 0.1$ the difference $x - cx$ is itself exact in double, and the result equals a float32 fused
multiply-add $\operatorname{fma}(-c, x, x)$; I have not proved this for every $c$, and the code does not rely on
it. What it relies on is stated in the comment at `fdl4.c:1049-1051`: because the product is exact, fusing or not
fusing the two operations gives the same double, so the result does not depend on the compiler. `fdl4.c` is built
with `-O3` only.

### 10.4 Where candidates come from

1. **The optimizer's structure** (`_decay_plan`, `mlcodec/torch_ckpt.py:222-289`). For every object that looks like
   an optimizer state dict in both checkpoints, for each parameter whose step counts differ by $K \in
   [1, 10^6]$: `exp_avg_sq` with $\beta_2$, `square_avg` with `alpha`, `exp_avg` with $\beta_1$; candidates
   `pow` with $\beta^K$, `mul32` with $\operatorname{fl}_{32}(\beta)$ if $K \le 256$, and for `exp_avg` `fma` with
   $\operatorname{fl}_{32}(1-\beta_1)$ if $K \le 64$.
2. **The data** (`_find_rule`, `mlcodec/torch_ckpt.py:338-402`), for any float32 tensor of at least 65 536 values
   with a reference. On a sample of about 8192 values, take the ratios $q = a/r$ of values that changed and are
   non-zero on both sides, keep $0<q<1$, sort, and find the densest window of relative width
   $\max(10^{-5},\ 1.5\cdot10^{-7} K)$. If it holds at least $\max(64,\ 5\%)$ of the sample, its median $\rho$ gives
   a `pow` candidate; for $K$-step replay the float32 constant is searched among the 5 neighbours (two units in the
   last place either way) of $\rho^{1/K}$ (`mul32`) and of $1-\rho^{1/K}$ (`fma`), keeping the one that reproduces
   the most sampled values bit for bit, and only if that is at least 5 % of them. A `floor` is added when the
   smallest value is positive, common and shared by both checkpoints.

$K$ is the step gap read from the checkpoints when they state it (`_step_gap`, `torch_ckpt.py:292-332`), else 1.

### 10.5 Choosing, and what remains

`_choose_pred` (`torch_ckpt.py:500-521`) evaluates on a sample of about 32 768 values the proxy

$$\text{cost}(p) = \sum_i \log_2\bigl(\lvert o(a_i) - o(p_i)\rvert + 1\bigr)$$

and takes a candidate only if it is below $0.98$ of the plain reference's cost; a later candidate must be below
$0.95$ of the best so far (so one multiplication is preferred to a replay unless the replay is clearly better).

The **residual** is the ordinary fdl4 delta stream of the target against the predicted reference; the record
(`kind`, `c`, `steps`, `floor`) goes into the tensor's footer entry as `pred` (`torch_ckpt.py:577-581`). The reader
validates the record (`_check_pred`, `torch_ckpt.py:405-425`), recomputes the reference and decodes.

### 10.6 Lossless

Section 4.2 holds for *any* reference array, as long as writer and reader use the same bits. Each prediction is a
fixed sequence of IEEE-754 basic operations (multiplication, subtraction, conversion) on values taken from the
record and from the earlier tensor; these are correctly rounded and therefore machine-independent, the NaN case is
canonicalised, and the split of the array into chunks or threads does not matter because the operations are
elementwise (`fdl4.c:1053-1054`; threads split at multiples of 4096, `torch_ckpt.py:457-464`). If anything did
differ, the block checksum would fail rather than return wrong values. $\square$

### 10.7 Limits

float32 tensors only; the data rule needs 65 536 values; replay stops at 256 (64) steps; SGD stores no step count,
so its buffers get the one-multiplication form. STATUS.md lists "optimizer state predicted by the optimizer rule,
dense large pretraining (6.9B): no gain" as closed, and CHANGELOG.md (0.2.11) gives the time cost of the search.

---

## 11. Exact replay of an optimizer step

### 11.1 Problem and idea

A checkpoint after every step, coded as a delta of the previous one, costs several bytes per parameter because
every weight moved. But the new state is a deterministic function of the old state and the gradient. Store the
gradient; let the reader recompute the step; store only the correction between that recomputation and the state
the GPU actually produced (`mlcodec/replay.py:1-29`).

$$\text{state}_{t} = \operatorname{Dec}\bigl(\text{blob};\ \text{ref} = F(\text{state}_{t-1},\, g_t,\, \text{sc}_t)\bigr)$$

where $F$ is the C replay (`src_c/replay.c`), $\text{sc}_t$ the per-step scalars, and Dec the fdl4 delta decoder.

### 11.2 What is stored

Per tensor (`mlcodec/replay.py:118-147`):

- the gradient, losslessly: as bfloat16 (the high halves) **only if** every float32 gradient value has a zero low
  half (`_is_bf16_valued`, `replay.py:114-115`; this is the case under bfloat16 autocast), otherwise as float32;
- for each state part ($w$, $m$, $v$, or $w$, buf): the fdl4 stream of the real new value against the replayed
  one (the correction);

plus, per parameter group, the scalars as C99 hex strings, in a JSON header protected by a 64-bit BLAKE2b
(`replay.py:131`, `147`).

### 11.3 The recipes

All inputs and outputs are float32 arrays; $\otimes,\oplus,\ominus,\oslash$ denote correctly rounded float32
operations, $\operatorname{fma}(a,b,c)$ the correctly rounded $ab+c$, and a subscript 64 the same in double.

**`adamw_fused`** (`replay.c:31-46`), scalars in double: $\ell_w=\eta\lambda$, $\beta_1$, $c_1=1-\beta_1$,
$\beta_2$, $c_2=1-\beta_2$, $\epsilon$; in float: `bc2s` $=\sqrt{1-\beta_2^t}$ and `ss` $=\eta/(1-\beta_1^t)$.

$$p_1 = \operatorname{fl}_{32}\bigl(w \ominus_{64} (\ell_w \otimes_{64} w)\bigr)$$

$$m_1 = \operatorname{fl}_{32}\bigl(\operatorname{fma}_{64}(\beta_1, m,\ c_1 \otimes_{64} g)\bigr), \qquad v_1 = \operatorname{fl}_{32}\bigl(\operatorname{fma}_{64}(\beta_2, v,\ (c_2 \otimes_{64} g) \otimes_{64} g)\bigr)$$

$$\text{den} = \operatorname{fl}_{32}\bigl((\sqrt{v_1} \oslash \text{bc2s}) \oplus_{64} \epsilon\bigr), \qquad w' = p_1 \ominus \bigl((\text{ss} \otimes m_1) \oslash \text{den}\bigr).$$

**`adamw_fused32`** (`replay.c:48-63`), everything in float: $p_1 = \operatorname{fma}(-\ell_w, w, w)$,
$m_1 = \operatorname{fma}(\beta_1, m, c_1 \otimes g)$, $v_1 = \operatorname{fma}(\beta_2, v, c_2 \otimes (g
\otimes g))$, $\text{den} = (\sqrt{v_1} \oslash \text{bc2s}) \oplus \epsilon$, $w' = p_1 \ominus ((\text{ss}
\otimes m_1) \oslash \text{den})$.

**`adamw_foreach`** (`replay.c:65-78`): $p_1 = w \otimes (1-\eta\lambda)$; $m_1 = \operatorname{fma}(c_1, g
\ominus m, m)$ (a lerp); $v_1 = \operatorname{fma}(c_2, g \otimes g, v \otimes \beta_2)$; den as above;
$w' = \operatorname{fma}(\text{step}, m_1 \oslash \text{den}, p_1)$ with step $= -\eta/(1-\beta_1^t)$.

**`sgd_fused`** (`replay.c:80-96`, double) and **`sgd_foreach`** (`replay.c:98-112`, float): $g_w = \operatorname{fma}
(\lambda, w, g)$ if $\lambda \ne 0$; with momentum $\mu$: $b_1 = g_w$ on the first step, else
$\operatorname{fma}(\mu, b, (1-\text{damp}) g_w)$ (fused) or $\operatorname{fma}(1-\text{damp}, g_w, b \otimes
\mu)$ (foreach); the update direction is $b_1$, or $\operatorname{fma}(\mu, b_1, g_w)$ with Nesterov;
$w' = \operatorname{fma}(-\eta, \text{direction}, w)$.

Every output passes through `canon` (`replay.c:21-24`): a NaN becomes the one quiet NaN `0x7FC00000`.

The scalars are computed by the writer (`scalars`, `mlcodec/replay.py:62-82`) and stored; the reader never
evaluates a power.

### 11.4 Why the result is bit-exact

**Claim.** `load_step` returns exactly the state the optimizer produced, on any machine, whether or not $F$ matches
the GPU.

*Proof.* (a) $F$ is a pure function with the same value on every IEEE-754 machine: it consists only of the basic
operations $+,-,\times,\div,\sqrt{\ }$, fma and float/double conversions, each of which IEEE 754 defines to be
correctly rounded; the order of operations is fixed by the source; the compiler is forbidden to merge a
multiplication and an addition into an fma by `-ffp-contract=off` and to reorder by the absence of fast-math
(`build_lib.py:68`); the only fused operations are the explicit `__builtin_fma` calls, which are correctly rounded
by definition whether they compile to one instruction (`-mfma` on x86-64, always on ARM64) or to a library call;
no library function with implementation-defined last bits (`pow`, `exp`) is called, because the scalars are
stored; and the one place where machines legitimately differ, the payload bits of a generated NaN, is
canonicalised. (b) The gradient is stored losslessly and the scalars exactly (hex floats), so the reader evaluates
$F$ on the same inputs as the writer. (c) The correction is an fdl4 delta stream, which by section 4.2 returns the
target for any reference shared by both sides. $\square$

So the *recipe* only decides the size. When $F$ equals the GPU kernel's arithmetic the correction is "same"
blocks of five bytes; when it does not (another PyTorch version, another optimizer), the correction carries the
difference at a few bits per differing value.

**The role of fused multiply-add.** $\operatorname{fma}(a,b,c)$ rounds $ab+c$ once; $a\otimes b \oplus c$ rounds
twice, and the two differ in the last bit for a sizeable share of inputs. CUDA compilers contract `a*b+c` into
fma. A CPU replay that does not place the fma exactly where the kernel has it reproduces only part of the values
(CHANGELOG.md: replaying with torch's own CPU optimizer "matched only 54-89 % of the values"; with the recipes,
"100.0000 %" on the captures listed there). Conversely a compiler that contracted *other* expressions of
`replay.c` would change bits; hence `-ffp-contract=off`.

`TorchStepRecorder` chooses between `adamw_fused` and `adamw_fused32` on its first save by counting bit-exact hits
on a sample of the largest tensor (`choose_kind`, `replay.py:222-236`).

### 11.5 Cost and limits

Per step: the gradient (about 1.1 bytes per parameter in the raw result files) plus a correction that is near zero
when the recipe matches. Raw results in `research/ckpt-pub/fork/replay/full_replay_results.txt` (AdamW, matching
recipe): 1.11-1.13 bytes per parameter against 6.37-6.38 for a plain delta and 8.85-8.86 alone. STATUS.md and
CHANGELOG.md quoted 1.31 and 1.017 until 2026-12-03. Neither had a raw file; the shipped module on the ten stored GPU
captures measures 1.08-1.16 with corrections below 0.0003 (`research/finish/results/replay_shipped_results.txt`).

Limits (`replay.py:25-28`, CHANGELOG.md): float32 parameters; AdamW, Adam without weight decay, SGD; no amsgrad or
maximize; x86-64 builds need a CPU with FMA; each step file needs the state before it, so a chain starts from a
full checkpoint; the optimizer's step counter is not part of the state.

---

## 12. Whole-number rules

`mlcodec/rules.py`.

### 12.1 Problem and model

Much published float data is a whole number times a unit, possibly shifted: a packed weather field, a catalogue
angle, a counter divided by a window. For such an array $x$ of dtype $D \in \{\text{float32}, \text{float64}\}$
the model is

$$x_i = o^{-1}\Bigl(o\bigl(\operatorname{fl}_D(R + n_i s)\bigr) + d_i\Bigr)$$

with a reference $R$, a step $s>0$ (both float64), whole numbers $n_i \ge 0$ and a correction $d_i$ counted in
representable steps of $D$. In words: $x = \operatorname{fl}(R + ns) + d$ float steps. The product and the sum are
evaluated in float64 and then rounded to $D$ (`rules.py:129`, `356`). A second form with $R=0$,
$x = \operatorname{fl}_D(\operatorname{fl}_{64}(n s)) + d$, is tried as well (`rules.py:118-126`): for data that was
*computed* as a whole number times a unit it reproduces the stored value exactly, where a fitted offset would be
many units in the last place off.

### 12.2 How the step is found

`detect` (`rules.py:60-146`); $u$ = sorted distinct values, $g$ = their gaps.

1. **Gaps.** Ignore gaps below $10^{-9}\max\lvert u\rvert$ (float noise). First guess $s_0 = \operatorname{median}
   (\text{50 smallest remaining gaps})/k$ for $k=1,2,3,4$ in turn.
2. **Least squares over gaps.** With $\kappa_j = \operatorname{rint}(g_j/s_0)$ and the gaps having $1 \le \kappa_j
   \le 16$: $s = \dfrac{\sum_j g_j\kappa_j}{\sum_j \kappa_j^2}$, the minimiser of $\sum_j (g_j - s\kappa_j)^2$.
3. **Median anchor with doubling reach.** Let $A$ be the median of $u$ and $y=x-A$. For a reach $m = 64, 128,
   \dots$ (up to $2^{40}$): on the values with $\lvert y\rvert \le s\,m$ set $n=\operatorname{rint}(y/s)$ and refit
   $s = \dfrac{\sum y\,n}{\sum n^2}$; stop when the reach covers all values. Refining outward keeps
   $\lvert y/s - n\rvert$ below $1/2$ at each stage, because the error of $s$ shrinks as the lever arm grows; a
   one-shot estimate fails when $n$ reaches $10^7$ and more (docstring, `rules.py:16-24`).
4. **Grid test.** Reject unless $\max_i \lvert y_i/s - \operatorname{rint}(y_i/s)\rvert \le 0.25$.
5. **Joint refit.** Ordinary least squares of $x$ on $(n, 1)$ gives $(s, R)$; then $n = \operatorname{rint}((x-R)/s)$
   is shifted so that $\min n = 0$ and $R$ absorbs the shift. Reject if $n$ needs more than 40 bits.

### 12.3 The correction and the per-level table

$d_i = o(x_i) - o(\text{pred}_i)$ (`rules.py:130`). If $\max n + 1 \le 4\cdot\text{size}$ and $d$ turns out to be a
function of $n$ alone (every value on a level holds the same float, as in a packed field), the correction is kept
as a table $\text{tab}[n]$ of length $\max n + 1$ instead of one entry per value (`rules.py:131-136`). The form and
correction with the smaller estimate $(\ell(\max\lvert d\rvert)+1)\cdot\#\text{entries}$ win (`rules.py:141-143`).

### 12.4 Decode is exact

**Claim.** `decode(encode(a))` has the bytes of `a` for every finite float32 / float64 array for which `encode`
returns.

*Proof.* Rule path: `detect` returns a rule only after rebuilding the whole input from it and comparing bytes
(`rules.py:138-140`). `encode` stores $R$ and $s$ as float64, $n$ and the correction as integer streams that are
either fdl4 streams (exact, section 4) or bit-packed streams verified by an unpack before use, or `mlcodec.ints` streams (exact, section 15)
(`rules.py:257-264`). `decode` evaluates the same expression `(ref + n * step).astype(dtype)` (`rules.py:364`); for
the $R=0$ form the writer omitted the addition, and $0.0 + y = y$ bit for bit for every $y \ge +0$, which covers
all products $n s$ with $n\ge0$, $s>0$. Then it applies $o^{-1}(o(\text{pred}) + d)$, the inverse of how $d$ was
defined, with $o$ a bijection. The float64 product, sum and the conversion to $D$ are single correctly rounded
IEEE operations in numpy, hence the same on writer and reader. Fallback path (no rule): the ordered integers
$o(x)$ are coded as an integer stream and mapped back. $\square$

A caveat that the proof needs: numpy's float64 arithmetic must be IEEE double without extended intermediate
precision. That holds on the platforms the project runs on (x86-64 SSE2, ARM64); it would not on x87.

### 12.5 What is entropy-coded

Stream `FDLRULE1` (`rules.py:304-331`): the header (dtype, shape), a flag for "rule present", then $R$, $s$, and
two integer streams, $n$ (as is, or as first differences, whichever is smaller) and the correction (as is, or the
first difference of the table). Each integer stream is the smallest of (`_code`, `rules.py:241-269`):

- the 16- or 32-bit words through the fdl4 coder (a float coder: its contexts are exponent classes of words that
  are not floats);
- the zigzag values bit-packed at one width for the stream;
- the zigzag values bit-packed with one width per block of 256 values (one byte of width per block: 0.03 bits per
  value of overhead).
- since commit `abd076b`: the values as int32 or int64 through `mlcodec.ints` (stream code 201,
  `mlcodec/rules.py:265-268`), with the row length when the whole numbers of a grid are coded without
  differencing; this brings in the predictors, tokens and contexts of section 15. Rule streams that may hold it
  carry version 2; version 1 still decodes.

The first three have no adaptive or contextual model of the integers; STATUS.md section 5 and FINDINGS.md name
that as the reason the front end was "1.4-3.6 bits a value behind the study's own figure". With the fourth, the
package path measures 8.592 / 7.614 / 5.891 / 4.283 bits a value on four ERA5 fields against 11.384 / 10.558 /
9.855 / 6.229 before (`research/intcoder/era5_package.log`; laptop).

### 12.6 Limits

One grid per array (no per-column or per-row rules); at least 16 values and 8 distinct ones; all finite; a single
outlier off the grid by more than a quarter step rejects the rule; the level table is only tried when
$\max n + 1 \le 4\cdot$size; $n$ at most 40 bits. Observed here: an empty array raises a misleading `TypeError`
and a 0-d array comes back with shape `(1,)` (DISCREPANCIES.md). The bit-packed streams carry no checksum.

---

## 13. GGUF repo mode

`src_c/ggufq.c`, `mlcodec/_ggufq.py`, `mlcodec/gguf_repo.py`, `mlcodec/gguf_parse.py`.

### 13.1 Problem

A GGUF quantiser repository holds the same weights many times: once in float (F32 / F16 / BF16) and in a dozen
block-quantised forms. Each quantised tensor is, up to the quantiser's choices, a function of the float tensor.
Store the float tensor once and each quantised tensor as its difference from a prediction made from the float
tensor.

### 13.2 The block law

A quantised tensor is a sequence of fixed-size blocks of 32 or 256 weights. Each block holds *codes* (one small
integer per weight) and a few header fields that say how codes become values. This document calls those fields
the **law** of the block. For the affine types (`law`, `ggufq.c:175-236`)

$$\text{value}_w = a_w\, q_w + c_w,$$

with $(a_w, c_w)$ derived from the law, for example:

| type | law fields | $a_w$ | $c_w$ |
|---|---|---|---|
| Q8_0 | $d$ (fp16) | $d$ | $0$ |
| Q4_0, Q5_0 | $d$ | $d$ | $-8d$, $-16d$ |
| Q4_1, Q5_1 | $d$, $m$ | $d$ | $m$ |
| Q4_K, Q5_K | $d$, $d_{\min}$, 8 six-bit scales $\sigma_j$ and mins $\mu_j$ | $d\,\sigma_j$ | $-d_{\min}\mu_j$ |
| Q6_K | $d$, 16 int8 scales | $d\,\sigma_j$ | $-32\,d\,\sigma_j$ |
| Q3_K | $d$, 16 six-bit scales | $d(\sigma_j-32)$ | $-4a_w$ |
| Q2_K | $d$, $d_{\min}$, 16 four-bit scales and mins | $d\,\sigma_j$ | $-d_{\min}\mu_j$ |

IQ4_NL and IQ4_XS use a fixed non-linear table: value $= a_w \cdot \text{KV4}[q_w]$ (`ggufq.c:22`, `323`). IQ3_S
uses 256 sign bits and 64 nine-bit indices into a 512-row grid of 4-vectors (`ggufq.c:228-234`, `324-328`).

### 13.3 Predicting the codes

`predict` (`ggufq.c:264-293`), given the block's own law and the reference values $\rho_w$ (float32):

$$p_w = \operatorname{clamp}\Bigl(\operatorname{rint}\Bigl(\frac{\rho_w - c_w}{a_w}\Bigr),\ \text{lo},\ \text{hi}\Bigr) \quad (a_w \ne 0), \qquad p_w = 0 \text{ otherwise};$$

for the IQ4 types $p_w = \arg\min_k \lvert \rho_w - a_w\,\text{KV4}[k]\rvert$; for IQ3_S the sign bit is
$[\rho_w<0]$ and the grid index is looked up from the nearest odd lattice point of $\lvert\rho\rvert/a$ in a
precomputed table of nearest grid rows (`lut3`, `ggufq.c:238-253`).

**Residual stored:** $e_w = q_w - p_w$ (`gq_encode`, `ggufq.c:295-304`), zigzagged (`gq_zig`, `_ggufq.zig`;
folded $e \mapsto (e \ll 1) \oplus (e \gg 15)$ as 16-bit; `src_c/ggufq.c:791-800`), $n_{\text{blk}} \cdot n_c$
values in all ($n_c$ = codes per block, `nc`; `nc = wpb` except 320 for IQ3_S, `NCODE`), as bytes (or 16-bit words
when any folded value exceeds 255; segment `wide`), then coded by `_res_pack` (`mlcodec/gguf_repo.py`,
`_code_quant`; `_res_unpack` reads it back):

- the **integer coder** `mlcodec.ints.encode(..., stride=0, threads=..., copy=False)` (`fdli`, section 15;
  `copy=False`: no search for repeated runs and no longer pieces, section 15.10, 15.14; a residual stream has no
  repeats worth it and the search costs time);
- a stream **under $2^{20}$ values is coded both ways and the smaller kept**: integer coder vs zstd -9
  (`zc_plain`) of the raw stream; a stream at or above $2^{20}$ values keeps the integer-coder output unless
  zstd is smaller when `both` is set (the law case; `_res_pack` `both`); an empty stream, or the `fdli` library
  being unavailable, falls back to zstd (`_res_pack`);
- segment flag **`rc`** marks an integer-coder stream; a `q` segment **without `rc` reads as zstd** (containers
  written before this change read as before; `_res_unpack` reads `coded`; code residuals `uint8`, or `uint16`
  when `wide`, `s["wide"]`; `_res_unpack` dtype).

**Why the integer coder wins on code residuals:** fractional bits a symbol and contexts, where zstd's byte coder
has a floor near one bit a byte unless it finds matches. Measured on synthetic residual streams
(`research/packprof/res_coder.py`, laptop): at 95 % of codes exact **0.470** bits a weight against **0.747** for
zstd -9, encode **355** against **92** MB/s; at 99 % **0.124** against **0.206**; at 85 % **1.074** against
**1.524**. On the fake test files the code-residual part of a file fell **38-40 %** (**2.50 -> 1.55 %**,
**2.69 -> 1.61 %**, **1.57 -> 0.95 %** of the file; `tests/test_gguf_law.py`, fake files).

**Pack speed against a reference** (laptop, fake files of **38-55 MB**, `research/packprof/prof_pack2.py`):
Q6_K **20.6 -> 31.9** MB/s, Q4_K **12.1 -> 15.7** MB/s. Before: zstd -9 of the residuals **26 %** of pack time,
numpy passes over the residuals **31 %**, law prediction **35 %**. After: the law prediction (the scale search and
the full law prediction) is **48-60 %** of pack time — that is what is left.

STATUS.md: on the measured repositories the residual is zero for 94-100 % of the codes.

### 13.4 Predicting the law by re-running the quantiser's scale search

With codes at a fraction of a bit, the law bytes dominated (FINDINGS.md: "the block law is 86 % of what is left").
So the law itself is predicted: run ggml's own scale search on the *reference* values and store only the
difference (`ggufq.c:334-346`).

*Canonical law integers* (`nlaw`, `law_get`, `law_put`, `ggufq.c:347-467`): each law is unpacked to a vector of
uint16 (fp16 bit patterns of $d$, $d_{\min}$; the scale and min integers).

*The search* (`ggufq.c:469-581`), transcribed from ggml-quants.c, in float32 with a fixed order of operations.
For a sub-block $x_1..x_n$ with weights $w_i$ and $n_{\max}$ levels, `make_qkx2`:

- for each candidate inverse scale $\iota = (r_{\min} + r_\Delta\, k + n_{\max})/(\max - \min)$,
  $k = 0..n_{\text{step}}$: $l_i = \operatorname{clamp}(\operatorname{nearint}(\iota\,(x_i - \min)),\,0,\,n_{\max})$;
- weighted least squares for the scale and the minimum given the $l_i$:

$$D = \Sigma_w \Sigma_{wl^2} - \Sigma_{wl}^2, \qquad \text{scale} = \frac{\Sigma_w\Sigma_{wlx} - \Sigma_{wx}\Sigma_{wl}}{D}, \qquad \text{min} = \frac{\Sigma_{wl^2}\Sigma_{wx} - \Sigma_{wl}\Sigma_{wlx}}{D};$$

- keep the candidate with the smallest weighted error (squared, or absolute for Q2_K).

`make_qx` (Q6_K) and `make_q3_quants` (Q3_K) are the corresponding scale-only searches. `nearint` is ggml's
round-half-even through the constant $12582912 = 1.5\cdot 2^{23}$ (`ggufq.c:383-388`). The block's $d$ is then the
largest sub-block scale divided by the integer range, rounded to fp16 (`f2h`, `ggufq.c:360-377`), and each integer
scale is $\operatorname{nearint}(\text{range}\cdot\text{scale}_j/\text{scale}_{\max})$ (`law_pred`,
`ggufq.c:659-752`).

*Conditioning on the file's own $d$* (`law_cond`, `ggufq.c:618-657`; `_lawfull`,
`mlcodec/gguf_repo.py:199-213`). The first `nhead` law integers ($d$, and $d_{\min}$ where present) are predicted
and differenced on their own. For blocks where that head was predicted wrong, the scale integers are re-derived
against the head the file really holds, $\sigma_j = \operatorname{clamp}(\operatorname{nearint}(\text{scale}_j/d))$,
because one differing bit of $d$ otherwise moves every scale of the block. Both sides can compute which blocks
those are from the head alone, so the choice costs no bits.

**Law residual stored:** actual minus predicted law integers (int32 difference), zigzag (32-bit map
$d \mapsto (d \ll 1) \oplus (d \gg 31)$, truncated to 16 bits; `gguf_repo.py`, `_code_quant`), **one plane per
law integer** (`nl` planes, `nl * nblk` values; `nl` = `nlaw`, `gq_nlaw`, `_ggufq.nlaw`; 0 = law not predicted),
as bytes (or 16-bit words when the largest folded value exceeds 255; segment `lwide`; the attempt is made only
when that largest value is below $2^{16}$), then `_res_pack(..., both=True)`: **always coded both ways and the
smaller kept** — integer coder `mlcodec.ints.encode(..., stride=0, copy=False)` vs zstd -9; segment flag **`lc`**
marks an integer-coded law stream, a `q` segment without `lc` reads law residuals as zstd (`_res_unpack`;
containers written before read as before); or the **plain law bytes under zstd when that is smaller**
(segment `lawp` = 1 marks the law-residual form, 0 = plain law bytes); `_lawfull` conditioning (above) is
unchanged. (`gguf_repo.py`, `_code_quant`; `_res_pack`.)

**Why law residuals are always tried both ways, not decided by the integer coder alone.** The law residual stream
is several unlike components one after another, and the integer coder builds one set of tables per $2^{18}$
values, so on small tensors it mixes them; alone it was **up to 6x larger** than zstd there (**0.35 % -> 2.11 %**
of the file in `tests/test_gguf_law.py`, fake files); code residuals are one homogeneous stream. (`_res_pack`.)

### 13.5 Exact rebuild

**Claim.** `unpack` reproduces every file byte for byte.

*Proof sketch.* For a quantised tensor (`gguf_repo.py:683-717`): (1) the reader computes `lawpred(ref)`; adds the
stored differences of the head columns, obtaining the file's own head; (2) computes the same mask and the same
conditional re-derivation as the writer, since both depend only on (ref, head); adds the stored differences of the
remaining columns, obtaining the whole law, and writes it into the block (`law_put` is the inverse of `law_get` on
canonical integers); (3) computes $p$ from that law and the reference, exactly as the writer did, and sets
$q = p + e$; `put_codes` is the inverse of `get_codes`. Every step on the reader's side is the same C function on
the same inputs as on the writer's side, so a *wrong* prediction costs size, never exactness (`ggufq.c:338`). The
functions use only IEEE float32 operations in a fixed order and are built with `-ffp-contract=off` and no
fast-math (`build_lib.py:69`), so writer and reader may be different machines. Finally the SHA-256 of each rebuilt
file is compared with the stored one (`gguf_repo.py:734-739`), so a violation of any assumption is detected.
$\square$

I did not verify the transcription of ggml's search against ggml itself; that affects only how often the
prediction is right. Two things the determinism argument assumes and the code does not enforce: `rintf` rounds to
nearest-even only in the default rounding mode, and the lazy table `LUT3` must be initialised before threads start
(`gq_init`, `ggufq.c:255`; the Python wrapper calls it at load, `mlcodec/_ggufq.py:32`).

### 13.6 Seats, links, float files

`pack` (`mlcodec/gguf_repo.py:372-481`):

- **Seat.** Every tensor, identified by (name, element count), gets one reference seat: its finest occurrence
  anywhere in the repository, ranked by the table `FINE` (F32 above BF16 above F16 above Q8_0 above Q6_K ...),
  then float before quantised, then larger. A seat is stored on its own (a float seat as an fdl4 stream, a
  quantised seat under zstd) and never predicted, so references never chain. A seat per tensor rather than one
  reference file per repository handles repositories with several models or with no float file.
- **Link.** A tensor whose bytes equal (SHA-256) a tensor already stored is a pointer.
- **Float tensor against a float or quantised seat** (`fx`): the XOR of its bit pattern with the seat's values
  rounded to its type (`float_bits`, `gguf_repo.py:270-279`), under zstd; if fewer than half of the XOR words are
  zero and a plain fdl4 stream is smaller, that is used instead.
- **Quantised tensor against its seat** (`q`): sections 13.3-13.4; if fewer than half of the residuals are zero and
  plain zstd is smaller, plain zstd.
- **Repacked types** `Q4_0_4_4` etc. are de-interleaved to standard blocks first; the XOR constant (`0x88` or 0)
  the repacker applied is found by trying both (`gguf_repo.py:489-497`).
- **Everything else** (headers, metadata, padding, unknown types, files the strict parser rejects): zstd, with the
  first file's header as a raw dictionary for the other files' headers.

**Three-pass unpack** (`gguf_repo.py:609-746`): pass 1 writes every segment that is stored on its own, which
includes every seat; pass 2 writes dictionary-compressed gaps and every segment predicted from a seat (all seats
exist by now); pass 3 copies links (a link's target is never a link). Dependencies between files are closed
transitively before starting (`gguf_repo.py:623-632`). The manifest is validated as untrusted input
(`_validate`, `gguf_repo.py:565-606`).

### 13.7 Cost and limits

The entropy coder for residuals is the project's own integer coder `mlcodec.ints` (`fdli`, section 15,
`_res_pack`, section 13.3-13.4; `copy=False`), or zstd -9 when that is smaller; coded streams are marked `rc` /
`lc`, streams without those flags read as zstd. Everything else (header, metadata, padding, float XOR words,
plain law bytes, plain-zstd fallback tensors, seats stored on their own) is zstd.
Types with a code predictor: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K..Q6_K, IQ4_NL, IQ4_XS, IQ3_S; with a law
predictor: all of those except the three IQ types (`nlaw`, `ggufq.c:347-356`). A quantised seat cannot be finer
than itself: a repository without float files stores its finest quant at zstd size.

### 13.8 References from another repository (container version 6)

`pack(paths, out_path, ..., external=...)` (`mlcodec/gguf_repo.py`; `external`: paths of GGUF files that are **named
in the container but not stored in it**, or **`.safetensors` files** (section 13.9); entries already in `paths`
are dropped; file names (basenames) must be unique across `paths + external`, and an external file may not share
a name with a packed one) takes tensors from **another repository** as prediction references. A reference still never chains within the stored part (section
13.6); external files add reference sources, they do not take local seats.

**Manifest version.** `manifest["version"] = 6 if external else 5`, decided **after** dropping `external`
entries that are in `paths`. **With no external file, a version-5 container is written, unchanged.** `_validate`
reads `version` 5, 6 and 7 (anything else -> `ValueError`); `"ext"` / `k: "ext"` require version 6; version-7 segments
(`rc`, `lc`, `lawp` 2, `pm` / `pc`) require version 7.

**What is stored for an external file** (a manifest `files` entry after all packed files, in the order given):

| field | meaning |
|---|---|
| `name` | basename of the external file |
| `size` | file size in bytes |
| `sha256` | SHA-256 of the whole external file (`_sha` over it), hex |
| `"ext": 1` | marks the entry as external; the file is not in the container |
| `segs` | the segment layout of the external file, for locating tensors: `[{"k": "ext", "len": n}, ...]`, one segment per gap and per tensor, lengths adding to `size`. **No blobs are stored.** The **segment kind `"ext"`** marks bytes not stored in this container; `_validate` requires every segment of an `ext` entry to be `k: "ext"`, and `k: "ext"` nowhere in a stored file; a `link` may target a `k: "ext"` segment, and `_seat_bytes` size checks apply to it |

**What is not stored:** the external file's bytes. The reader supplies the external files at unpack time. The file
is read while packing (memory-mapped; tensors read from it as reference values; `FINE`-ranked like any local
tensor for `xseat`), but nothing of it is written into the container.

**The three ways a tensor of a packed file can use an external tensor** (`xseat`: per tensor `(name, n)`, the
**finest external occurrence**, `_seat_key` ranking as section 13.6; `xs`):

1. **A link (same bytes).** Tensor not already linked to a stored tensor, same type and byte length as the
   external tensor (`xs[1][1] == ty`, `xs[1][4] == nb`), and same SHA-256: `k = "link"`, `f` = external file
   index, `s` = external segment index; nothing is stored. A local `seen` match inside the container is tried
   first. (If the **local seat itself** is byte-identical to an external tensor of the same type and size, the
   local seat is coded against the external one rather than stored on its own, or plain zstd; and a same-type
   same-size external tensor is preferred for prediction over the local seat.)
2. **A seat coded against the external tensor.** A tensor that is itself the chosen local seat (`is_seat`) is
   first tried **against the external tensor** (`predicted(xs[0], xs[1], ..., "outside")`); if `predicted`
   succeeds it is **not stored as a plain seat on its own**: a quantised seat is `q`, a float seat `fx`,
   referencing the external tensor (`rf` / `rs` / `rt`, `rf` pointing at `ext` segments); a float seat can
   instead be `mlc` stored on its own when that is smaller (then it is a seat stored on its own, not external).
   `_validate` explicitly permits a seat stored on its own (`z`, `mlc`, `ext`) or a `q` / `fx` segment whose own
   `rf` points at an external file ("a seat must be stored on its own, or coded against an external file"). (A
   seat with no external match is still stored on its own, section 13.6.)
3. **A non-seat quant coded against the external tensor.** A quantised tensor that is **not** a seat (not
   `is_seat`, not the byte-identical-link case above; `k = "q"`, type in `BLOCK`, both external and local
   reference usable) can be coded against the **external** tensor instead of the local seat. `_validate`
   `outside(seat)` allows it; `_seat_bytes` checks seat size. **The rule that chooses between the external tensor
   and the local seat:** both are tried on a
   **sample from the middle** of the tensor — `m = min(nblk, max(64, (1 << 18) // wpb))` **blocks**
   (`m * wpb` weights; `m * nc` codes; at least 64 blocks; `2^18 // wpb` = blocks in 2^18 weights; `wpb` = weights
   per block; `nc` = codes per block; `i0 = (nblk - m) // 2`, i.e. `m` blocks starting in the middle; `nblk` =
   blocks in tensor) — re-coding the same sample blocks against each reference with `gq_encode` (`GQ.encode(ty,
   smp, ref, threads)`); **the reference that predicts more codes exactly wins** (count of zero residuals; strict
   `hx > hs`, tie keeps the local seat; `hs` = against local seat, `hx` = against external). Only when the external
   wins is the tensor coded against it. Both references must be usable (`FLOAT` or supported quant type).
   **Cause this rule repairs** (measured on the fake files of `tests/test_gguf_repo.py`, cases after
   "references from ANOTHER repository"): with an external float file and a local Q5_K seat, the Q4_K went through
   the Q5_K (**85.0 %** of codes exact) instead of the float (**99.6 %**); always preferring the external tensor,
   or always the local seat, picks wrong on one side or the other; comparing on the middle sample picks the better.

**Unpack** (`unpack(container, out_dir, names=None, ..., external=())`, `_validate`, three passes section 13.5):

- `want` excludes external entries; an external file **cannot be asked for as output** (`ValueError`, "an external
  file is not stored in the container and cannot be asked for"), and is not in the rebuilt output set.
- The reader supplies external files with `external=...`; they are matched by **basename**; a missing one is
  refused (`ValueError`, naming it, its size and sha256); **each is checked by `size` and `sha256` before use**
  (`os.path.getsize` + `_sha_file` against the manifest); a different file under the same name is refused.
- **An external file is never written** (pass 1 and pass 2 skip it; output files are created only for packed
  files; nothing is written inside it), **never deleted** (helper-file cleanup `os.remove` skips `ext`; it is
  the reader's own file, `_validate` requires its name to be a plain basename), **never modified**, and **not
  copied**. Rebuilt outputs are checked by SHA-256 (section 13.5). Helper (non-requested) **packed** files pulled
  in are removed afterwards.
- **Order of rebuilding.** `need` is closed transitively (links, `rf`, dictionary `d`); external files join
  `need`. Pass 1: segments stored on their own (externals skipped). Pass 2 **files coded against an external
  file first**: phase 0 writes dictionary-compressed gaps (`d`) and `q` / `fx` segments whose referenced file is
  external; phase 1 writes `q` / `fx` against local seats; segments within a file by segment index; externals are
  only read (`rmap`). Then pass 3 links (externals skipped). Chaining external -> local float -> quants is
  supported (`_validate`, `outside(seat)`; test "chain external -> local float -> quants").

**`rank_external(path, candidates, threads=None, tensors=8)`.** Which candidate file (of another repository) is
the nearest relative of the quantised GGUF `path`? `path` must be a GGUF file the strict parser accepts
(`ValueError` otherwise). For the `tensors` **largest quantised tensors** of `path` (`t[1] in BLOCK` and supported;
`key = -n_bytes`), each candidate is read and, per tensor, on a **sample from the middle** — `m =
min(nblk, max(64, (1 << 18) // wpb))` blocks, `i0 = (nblk - m) // 2`, `m * wpb` weights — **the share of codes
predicted exactly** (`gq_encode` `[1]`; `hit / max(tot, 1)`, `tot = sum(m * nc)`, `nc` codes per block) is
measured; **a tensor a candidate lacks counts as nothing predicted** (adds to `tot`, not `hit`); a candidate
tensor must be `FLOAT` or supported. Returns `[(share, candidate)]`, **best first** (`sorted`, key `-share`).
Candidates are separate files, read but not modified. (Only a few MB of each file is read.) Candidate files need
not be externals of any container; `rank_external` does not pack anything.

**Warning: a model card's `base_model` is not a reliable guide.** Measured (specification of this task; share of
codes predicted exactly, sample; a fine-tune of a QAT checkpoint **names the plain base** as `base_model`, but
against the plain base its file costs **72 %** of its size, against a sibling fine-tune of the same QAT base
**7 %**; see the docstring, and `tests/test_gguf_repo.py`, `rank_external`, cases after "references from ANOTHER
repository"). Use `rank_external` to pick, not the card.

**Numbers caveat.** The figures **7.13 % / 18.45 % / 21.47 % / 72.26 % / 74.06 %** (container size as % of target,
for **five references of HauhauCS Gemma4-12B-QAT-Uncensored Q4_K_M**; sibling uncensored fine-tune float; QAT
base K-quant; QAT base Q4_0; plain base float; plain base Q4_K_M) were **measured by packing the reference and
the file TOGETHER and subtracting** (a pair measurement, reference stored in the pair), **not** measured for this
version-6 feature. **The run with the reference named and not stored (container version 6) is in progress; these
numbers are not presented as measured for the new feature.** The version-6 tests in `tests/test_gguf_repo.py`
check byte-identical rebuilding, size reduction, and the choice rule, on small fake files; they do not establish
size on real files.

### 13.9 The model's ORIGINAL safetensors weights as an external reference (upstream weights)

**External safetensors.** An external reference (`pack(..., external=...)`, section 13.8) need not be a GGUF
file: `_is_st(path)` is true when the path string, lower-cased, ends in `.safetensors`, and such a file is read
by `_st_tensors` instead of the strict GGUF parser; it is **named, not stored**, checked by size and sha256 at
unpack time (section 13.8), and `docs/API.md` exposes it. A safetensors external file is **not** added to
`xseat` by name (`if _is_st(p): continue`); it is used **only** by content **pairing** (below).

**What `_st_tensors` reads.** A safetensors file: 8-byte little-endian u64 header length `n`, then `n` bytes of
JSON header. From the header it takes every entry that is a dict (`__metadata__` and non-dict entries are
skipped) with `dtype`, `shape`, `data_offsets`; **float tensors only — `F32`, `F16`, `BF16`** (`FLOAT`); other
dtypes (e.g. `F64`, `I64`, `I32`, `U8`, ...) are left out, **their bytes fall into gaps**. Each tensor is
returned in the `_tensors` form `(name, type, count, abs_offset, n_bytes, last dim)`, `count = prod(shape)`
(1 for a scalar / empty shape; `count <= 0` rejected), `abs_offset = 8 + n + data_offsets[0]`, `last dim =
shape[-1] if shape else 1`; output sorted by offset; data offset `8 + n + b <= size` required. (`_st_tensors`.)

**When it gives up** (`_st_tensors` returns `None`; `_tensors` returns `None`; the external file is then a single
opaque `ext` gap, **not** paired; an unreadable safetensors file is harmless — `pack` just finds no tensors;
`tests/test_gguf_repo.py`, "an unreadable safetensors file is harmless". If no entry is a kept float tensor,
`_st_tensors` returns an **empty list** — also not paired, also one `ext` gap):

- file shorter than 8 bytes;
- header length `n < 2` or `n > min(size - 8, 2^28)`;
- header bytes are not valid JSON;
- a tensor entry lacks `dtype` / `shape` / `data_offsets`, or they cannot be parsed (`KeyError`, `TypeError`,
  `ValueError`);
- for a kept float tensor: `count <= 0`; `data_offsets` length `!= count * (4 if F32 else 2)`; `a < 0`;
  `8 + n + b > size`;
- two kept tensors overlap (sorted by offset, `end > next start`).

**Pairing** (`_pair`, `mlcodec/gguf_repo.py`). Names differ between the two formats, so names are not used to
match. **Candidates:** upstream tensors of the same element count (`n`), from the safetensors external file(s)
(`pack`, `stx`, `bycount`; `_pair` `cands`); `first` / `rest` below. A tensor of a packed file is paired with an
upstream tensor of the same element count by a **measured sample**, then `xseat[(name, n)]` points at it
(`pack`; `_pair`):

- **order:** `num = re.findall(r"\d+", name)[:1]` (first number in the name); **tensors whose name has the same
  first number are tried first** (`first`, up to 32), **the others only if none of those passes** (`rest`, up to
  64) (`got is None` -> `rest`); on ties the first in order wins (`np.argmax`);
- **a float tensor** (`ty in FLOAT`): score = share of values **bit-equal after the cast** `float_bits(..., ty)
  == act`, on a sample of `m = min(n, 2^14)` values from the middle (`w0 = (n - m) // 2`, `w0..w0 + m`); **floor
  0.5**;
- **a quantised tensor** (`ty in BLOCK` and `GQ.supported(ty)`): score = share of **codes predicted exactly**
  (`GQ.encode(ty, act, ref, threads)[1] / (m * nc)`; count of zero residuals), on `m = min(nblk, max(16, 2^14 //
  wpb))` blocks from the middle (`i0 = (nblk - m) // 2`, `wpb` weights per block, `nc` codes per block, `nblk`
  blocks in tensor); **floor 0.3**; a tensor of another type is not paired (`_pair` returns `None`);
- a paired tensor is then coded against that upstream tensor exactly as section 13.8 prescribes (link, seat
  against external, non-seat quant against external; `rf` / `rs` / `rt`, plus `pm` / `pc` below); unpack needs no
  change: **every reference is a (file, segment, type) pointer in the manifest**.

**The cast** (`float_bits(ref32, ty)`, `mlcodec/gguf_repo.py`; upstream `_ref_values` yields float32; the
reference is converted to the tensor's own float type, raw bits, deterministic; reference output size 4 for F32,
2 for F16 / BF16):

- **F32:** kept — `ref32.view(uint32)`, unchanged bit pattern;
- **F16:** **round-to-nearest-even** — `ref32.astype(float16).view(uint16)`;
- **BF16:** `u = ref32.view(uint32)`, output `r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF` — **add
  0x7FFF plus the lowest kept bit** (bit 16, the least significant bit of the kept upper half) **and shift right
  16** (round-to-nearest-even; truncated to 16 bits); **NaN rule:** if `ref32` is NaN, output `(u >> 16) | 0x40`
  (keep the top half, set bit `0x40`, a quiet NaN) instead of `r`.

**A reference whose rows are in another order** (`_pair`, second half, from `c = t[5]`; `_ref_perm`; segment
keys `pm`, `pc`):

**When it is tried.** Only **after no candidate passed** (`got is None`, section above), for a **2-D tensor**,
with row length `c = t[5]` (GGUF `first_dim`; safetensors last dim; `t[5] != 0`), `n % c == 0`, number of rows
`rows = n // c` with **`1 < rows <= 2^16`**, and **`n <= 2^26`**.

**How the order is found.** Consider **48 evenly spaced columns** `cols = np.unique(np.linspace(0, c - 1,
min(c, 48)))`. Each row of the tensor (**dequantised if it is a quant**; converted to float32; `_ref_values`;
`mine`, float64) is matched to the **nearest upstream row in squared distance** (`theirs`, float64; upstream
float tensor). For row `i` of `mine`
and upstream row `j` of `theirs`, restricted to `cols`, in float64:

$$d(i, j) = \sum_{k \in cols} \bigl(\mathrm{mine}[i,k] - \mathrm{theirs}[j,k]\bigr)^2
    = m_2[i] + t_2[j] - 2\,\mathrm{mine}[i] \cdot \mathrm{theirs}[j],$$

with $m_2[i] = \sum_k \mathrm{mine}[i,k]^2$, $t_2[j] = \sum_k \mathrm{theirs}[j,k]^2$; `perm[i] = argmin_j
d(i, j)`; rows processed in blocks of 2048 (`np.argmin`, ties -> lowest index); candidate upstream tensors:
`(first or rest)[:8]`, upstream **float** type (`ct[1] in FLOAT`) with the **same row length `c`** and same
element count. If `perm == arange(rows)` (order already matches) the candidate is skipped; then the sample is
re-scored (`score`, the same floor 0.5 / 0.3 as above) with a synthetic reference `cand = ct[:6] + (perm,)`
(rows read in the order `perm`); **the order is accepted only if the sample then passes the same floor**.
(`mine = _ref_values(mm, t, 0, n).reshape(rows, c)[:, cols]`, `theirs = _ref_values(cm, ct, 0, n).reshape(rows,
c)[:, cols]`.)

**What is stored.** The order as **`rows * 4` bytes**: uint32 little-endian (`"<u4"`) `perm`, **zstd-compressed
(`zc_plain`, level 9)**, **once per reference tensor** (`pmblob`, key `(path, tensor offset)`); segment keys
**`pm`** = blob index and **`pc`** = row length `c` (`int(rtens[5])`), added to the `q` / `fx` segment's
reference. At unpack, `pm` is decompressed (`max_output_size` 4 MiB), `"<u4"`, `rinfo = (..., c, perm)`, applied
in `_ref_perm`, which **checks**:

- reference type is a float type (`ty in FLOAT`) and `c` (`not c` -> error);
- `perm.size == rows`, `rows * c * isz == nb`, `isz = 4 if F32 else 2`, `rows = nb // isz // c`;
- `perm.max() < rows` (when `rows` nonzero); (`perm` is uint32; `_ref_values` uses `_ref_perm` when
  `len(info) > 6 and info[6] is not None`.)

Applying it: `blk.reshape(rows, c)[perm[r0:r1]]` (`r0 = w0 // c`, `r1 = ceil(w1 / c)`, sliced back to `w0..w1`;
row `i` of the reference is upstream row `perm[i]`; the reference itself is read in full, `_ref_values(mm, t, 0,
n)`-equivalent). Rebuild is still byte-identical (SHA-256 checked, section 13.5).

**Why.** Converters of llama-architecture models **permute the rows of the attention q / k matrices**
(e.g. the measured SmolLM2-360M attention q matrices, 3.2 % equal, in the list below); without recovering the
order those tensors keep the old coding.

**Fake-file tests** (`tests/test_gguf_repo.py`, cases after "the model's ORIGINAL safetensors weights"; fake
files; rebuilds **byte-identical**):

- **external upstream (this subsection):** float file **0.20 %** of its size (container **229 937 -> 7 820
  bytes**); a **quant-only repository 74 041 -> 7 359 bytes**; **whole real repositories: not measured yet (a
  run is in progress)**;
- **rows in another order (this subsection):** float file **0.20 %** with permuted rows (**110 bytes more** than
  with rows in place); quant-only repository **74 041 -> 7 489 bytes**; **real files: not measured yet**.

**Measured, third-party conversions** (`research/codec_free/stref_probe.py`, laptop, probe by **range
requests**; header + slices; "equal after the cast" = `float_bits(upstream slice) == tensor bits`; figures as
specified):

- a third-party conversion (**bartowski Qwen2.5-0.5B-Instruct f16**) against the published weights: **24
  tensors sampled, 100.0000 % of values bit-equal after the cast**; **float file cost 0.00 % against 84.7 % with
  the float coder**;
- a **llama-architecture model (SmolLM2-360M)**: the same, **except the attention q matrices (3.2 % equal:
  rows permuted by the converter)** — recovered by row order (above);
- the **GGUF that Qwen itself publishes for the same model does NOT match the published weights** (layer
  matrices **correlate 0.90-0.99** but **differ by 33-74 % in size: another checkpoint**); **such tensors keep
  the old coding**.

### 13.10 Codebook quant types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M)

*Problem.* These types do not store one integer per weight. A block of 256 weights holds an fp16 scale $d$, a
small multiplier for each sub-block, signs, and for each *group* of $g$ weights (4 or 8) the index of a row of a
fixed codebook of magnitudes. Until 2026-12-03 only IQ3_S was predicted, and by a difference of indices; the
others were stored as they are. The survey of 299 repositories (57 TB) puts them at **12.7 % of the GGUF bytes**
(`research/codec_free/typeshare_results/SUMMARY.txt`).

*Layouts* (`src_c/ggufq.c`, table `CB`, `cb_get` / `cb_put`, `iq1_get` / `iq1_put`; `mlcodec/gguf_repo.py`, `BLOCK`,
`CBLAW`):

| type | block bytes | group $g$ | codebook rows | levels | signs | sub-blocks | step of a sub-block |
|---|---|---|---|---|---|---|---|
| IQ2_XXS | 66 | 8 | 256 | 8, 25, 43 | 7 stored for 8 | 8 of 32 | $d\,(0.5+m)\cdot 0.25$ |
| IQ2_XS | 74 | 8 | 512 | 8, 25, 43 | 7 stored for 8 | 16 of 16 | $d\,(0.5+m)\cdot 0.25$ |
| IQ2_S | 82 | 8 | 1024 | 8, 25, 43 | 8 | 16 of 16 | $d\,(0.5+m)\cdot 0.25$ |
| IQ3_XXS | 98 | 4 | 256 | 4, 12, ..., 52, 62 | 7 stored for 8 | 8 of 32 | $d\,(0.5+m)\cdot 0.5$ |
| IQ3_S | 110 | 4 | 512 | 1, 3, ..., 15 | 8 | 8 of 32 | $d\,(1+2m)$ |
| IQ1_S | 50 | 8 | 2048 (signed: $-1,0,1$) | - | in the row | 8 of 32 | $d\,(2m+1)$, shift $\pm 1/8$ a sub-block |
| IQ1_M | 56 | 8 | 2048 (signed) | - | in the row | 16 of 16 | $d\,(2m+1)$, shift $\pm 1/8$ a group |

$m$ is the 4-bit multiplier (3 bits for the IQ1 types). A weight is $s\cdot\text{step}\cdot G[r][j]$ with sign $s$ and
codebook row $r$; for the IQ1 types $\text{step}\cdot(G[r][j]+\delta)$, $\delta=\pm\tfrac18$.

*Sign codes.* The predicted sign of a weight is the sign of the reference $x$. Where 7 signs are stored for 8
weights the quantiser keeps the number of negatives even: if it is odd, it flips the weight of least weighted
$x^2$ (ggml-quants.c, `quantize_row_iq2_xxs_impl`). The prediction does the same with equal weights (`cb_psign`).
The code is stored sign XOR predicted sign; the 8th sign is not coded, it is the parity of the other seven.

*Rank codes.* For a group, with the block's own step $\Delta$ and the **stored** signs $s_j$:

$$y_j = \operatorname{clamp}\!\Big(\operatorname{rint}\big(f\cdot \tfrac{s_j x_j}{\Delta}\big)\Big),\qquad f\in\{16,64\},\ |y_j|<8192 .$$

$y$ is rounded to the lattice of the codebook's levels; a table (`cb_prepare`) gives, for each lattice point, the
$K$ rows nearest to it ($K=16$ for $g=4$, $32$ for $g=8$, $64$ for the IQ1 types), nearest first, ties by row
number. The code of the stored row $r$ is

$$c = \#\{\,i : D_i < D_r \ \text{or}\ (D_i = D_r,\ i \text{ before } r)\,\},\qquad D_i=\sum_j (y_j - f\,G[i][j])^2 ,$$

its rank among the $K$ candidates, or $K + r$ when $r$ is not among them. $D$ is an integer: per group, four
tables of squared differences are built and a row costs four lookups (`cb_point`, macro `CBD`).

*Why any block comes back.* Given the reference and the law, the map (signs, rows) $\to$ codes is a bijection: the
sign code is an XOR with a function of the reference only; $(D_i, i)$ is a strict total order of the candidates,
so ranks are a permutation of $0..K-1$; rows outside the candidates have their own codes. The decoder computes the
same order from the same integers. Nothing depends on the order of float operations beyond one division and one
rounding per weight, which IEEE fixes.

*IQ1 types.* No sign codes; instead one *shift code* per sub-block (IQ1_S) or group (IQ1_M): stored shift XOR
predicted shift, the predicted one being the $\delta$ that leaves the smaller squared rounding error of the unit on
the lattice $-1,0,1$ (`iq1_pshift`). The rank uses the stored shift.

*The law* (`_cb_lawpred`, `_cb_fit`, law coding 3). ggml starts the scale search of a sub-block at
$\max|x|/\text{levels}$, so $\text{step}\approx c\cdot\max|x|$ over the sub-block:

$$\hat m = \operatorname{clip}\!\Big(\operatorname{rint}\Big(\frac{c\,\max|x|/(d f) - a_0}{\mu}\Big),0,m_{\max}\Big),\qquad \hat d = \operatorname{fp16}\Big(\frac{c\,\max_{\text{block}}|x|}{(a_0+m_{\max}\mu)\,f}\Big),$$

with the constants $(f, a_0, \mu)$ of the step formula. $c$ is fitted per tensor (median of step$/\max|x|$ on the
first chunk) and kept in the segment. Stored: $d-\hat d$ modulo $2^{16}$, and $m-\hat m\in[-15,15]$.

*Measured.* Real fixtures (8192 blocks of four tensors a type; laptop), share of the type's own size:

| type | reference | cost |
|---|---|---|
| IQ3_XXS | float (unsloth) | **9.93 %** (before: stored, ~98 %) |
| IQ2_XXS | float | **14.82 %** |
| IQ2_S | float | **9.41 %** |
| IQ3_S | float | **8.64 %** (the older coding: **43.0 %**) |
| IQ2_XS | Q6_K values | **18.95 %** |
| IQ1_S / IQ1_M | Q6_K values | **20.58 % / 23.59 %** |

Whole files, free 4-core runners, every file byte-identical (**140 files**): UD-IQ2_XXS file **36.30 -> 5.66 %**;
Falcon-H1 i1 repository (24 files, seat Q6_K) **25.49 -> 14.66 %**; Qwen2.5-Coder-0.5B i1 with the upstream float
**3.85 -> 2.16 %** (`research/codec_free/PREDICTION_iqrepo.md`). Speed of whole cases: pack **24-82 MB/s**, rebuild
**44-180 MB/s**.

*Limits.* The row choice of the quantiser is made with importance weights and at its search scale; the nearest
row under equal weights is the stored one for **82-92 %** of groups only. This coding does not rebuild the quantiser's choice; 13.12 does, for all seven types, when the float
tensor (and the matrix) the quantiser read are at hand.

### 13.11 Exact re-quantisation: the importance matrix, fused arithmetic, the unrounded scale

*Problem.* Against the true float weights, the K-type tensors of importance-matrix files still cost **3-12 %** of
themselves, and static ones **0.2-6 %**. A quantised tensor is a deterministic function of (float tensor, importance
matrix, quantiser binary). Three properties of that function were not copied.

**(a) With a matrix ggml runs another search** (ggml-quants.c, `quantize_row_*_impl`). With $q_c$ the importance
of column $c$ (one number per input column, `imatrix.dat`: sum of squared activations divided by the number of
calls) and $\sigma^2$ a mean of squares:

| type | weights | search | block scale |
|---|---|---|---|
| Q4_K, Q5_K | $w_i = q_{c(i)}\sqrt{\sigma^2+x_i^2}$, $\sigma^2 = 2\sum_{256}x^2/256$ | `make_qkx3` $(-0.9,\,0.05,\,36)$ | `make_qp_quants` (weighted fit, weights $\sum w$) |
| Q2_K | same, $\sigma^2=\sum_{256}x^2/256$ | `make_qkx3` $(-0.9,0.05,36)$, 4 levels | `make_qp_quants`, 4 bits |
| Q3_K | same, $\sigma^2 = 2\sum x^2/256$ | `make_qx_quants` with $w$ | `make_qx_quants` on the 16 scales |
| Q6_K | $w_i = q_{c(i)}$ alone | `make_qx_quants` | $-128/\text{max scale}$ |
| IQ4_NL, IQ4_XS | $w_i = q_{c(i)}\sqrt{\sigma^2+x_i^2}$, $\sigma^2$ over the block | 16 inverse scales, weighted fit of the 16 table values | $-\text{max scale}/32$, 6-bit integers |
| Q4_0, Q5_0 | same, $\sigma^2=\sum_{\text{row}}x^2/\text{columns}$ | `make_qx_quants`; **the codes are its integers** | - |
| Q4_1, Q5_1 | same (row $\sigma^2$) | `make_qkx3`; **the codes are its integers** | - |

Without a matrix the `_ref` functions run (13.4); `llama-quantize` always uses the 15-candidate search for
IQ4_NL, also without a matrix. The matrix file is kept in the container (`pack(..., imatrix=path)`,
`mlcodec/imatrix.py`); it is **1-2 MB** for the models measured.

**(b) Fused multiply-adds.** Builds of ggml with contraction compute $a\cdot b + c$ with one rounding where the
compiler chose to fuse, also inside `nearest_int`, whose first step is an addition. Which products are fused is a
property of the build. It is represented as a 64-bit mask $\phi$, one bit per site (listed in `ggufq.c` above
`z_qkx`); every fused product is written as `fmaf`, so the library compiles with contraction off and gives the same
bits with every compiler. The mask of a build is found by a greedy search over the bits that maximises the number
of blocks whose whole law is reproduced, on two real tensors, and checked on two others
(`research/intcoder/fz/`). The packer tries the known masks on a tensor's first chunk; the mask is a field of the
segment (`fz`).

**(c) The unrounded scale.** For Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 without a matrix, ggml rounds the codes with its
float scale $\iota = 1/d$, $d=\max/(-8)$ etc., and stores $\operatorname{fp16}(d)$:
$q = \min(q_{\max}, \lfloor x\,\iota + h\rfloor)$ ($h = 8.5,\ 16.5,\ 0.5$), Q8_0: $q=\operatorname{roundf}(x\,\iota)$.
Where the scale recomputed from the reference gives exactly the stored law, the block's codes are predicted with
that arithmetic (`predict_q`, segment field `cq`); elsewhere as in 13.3.

*Measured: the whole law of a block reproduced* (real tensors; 32 768 blocks a type unless noted):

| | plain copy | matrix search | + mask of the build |
|---|---|---|---|
| Q4_K, matrix file (mradermacher) | 0.0 % | 95.10 % | **99.99 %** |
| Q5_K | 0.0 % | 94.81 % | **99.99 %** |
| Q6_K | 0.0 % | 99.74 % | **100.000 %** |
| Q3_K | 0.0 % | 99.16 % | **100.000 %** |
| IQ4_NL (262 144 blocks) / IQ4_XS | 1.5 % / 0.1 % | 99.945 % / 99.954 % | **100.000 %** |
| Q4_0 / Q5_0 / Q5_1 / Q4_1 (law; codes) | 0.01-1.4 %; 99.6-99.9 % | 99.3-99.9 %; 99.99 % | **100.000 %; 100.0000 %** |
| Q4_K / Q5_K, second uploader (bartowski) | 0.0 % | 95.86 % / 95.70 % | **100.000 %** (one site apart) |
| Q4_K / Q5_K / Q6_K, STATIC file | 93.42 / 69.58 / 99.79 % | - | **100.000 %** |

Codes with the unrounded scale, static file, 8.4 million codes a type: Q8_0 **99.2116 -> 100.0000 %**, Q5_1
**99.7066 -> 100.0000 %**, Q5_0 **99.8635 -> 100.0000 %** (with the fused $x\iota+16.5$).

*Measured: cost of a tensor through the whole container*, byte-identical, share of the tensor's size:

| | before | now |
|---|---|---|
| Q4_K / Q5_K / Q6_K / Q3_K, matrix file | 4.74 / 2.97 / 7.99 / 12.43 % | **0.04 / 0.03 / 0.03 / 0.06 %** |
| IQ4_NL / IQ4_XS, matrix file | 9.26 / 5.86 % | **0.07 / 0.49 %** |
| Q4_0 / Q5_0 / Q5_1 / Q4_1, matrix file | 6.33 / 4.91 / 7.43 / 10.58 % | **0.04 / 0.03 / 0.03 / 0.04 %** |
| Q4_K / Q5_K / Q3_K, static file | 0.18 / 0.41 / 6.24 % | **0.04 / 0.03 / 0.13 %** |
| IQ4_NL / IQ4_XS, static file | 9.27 / 5.89 % | **0.09 / 0.52 %** |
| Q5_0 / Q5_1, static file | 0.31 / 0.56 % | **0.03 / 0.03 %** |
| Q8_0, static file | (0.9 % for the Q8_0 tensors of an i1 repository, whole-file run) | **0.02 %** |

*An old defect found on the way.* The law difference was coded only when every difference of a tensor fitted 16
bits; one block whose $d$ has the other sign sent the whole tensor's law back to raw bytes. It is now taken modulo
$2^{16}$; the reader always added modulo $2^{16}$, so the format is unchanged (static Q3_K: **6.24 -> 0.13 %**).

*Limits.* Two uploaders' builds, three models of 0.5-1.7 B parameters, x86. Another build needs its mask found once
(seconds on two tensors). Both matrix formats are read: llama.cpp's legacy binary one and the GGUF one (sums and counts as tensors), which all 14 matrix files found in 48 recently changed repositories use (survey of 2026-12-03, `research/codec_free/imx_format_survey.py`). The
codebook types have matrix searches too: all seven are ported in 13.12. IQ4_XS codes are still predicted with the stored scale (0.5 %). The matrix search is
slower than the plain one: **22 against 30 MB/s** of quant bytes for the Q4_K law on 4 laptop threads, after
skipping search steps whose rounding did not change (bit-identical results).

Notes with the predictions written before each run: `research/codec_free/PREDICTION_imxlaw.md`,
`PREDICTION_iqrepo.md`, `PREDICTION_iqprobe.md`, `PREDICTION_iqlaw.md`, `PREDICTION_imatrix.md`.

### 13.12 Codebook types re-quantised exactly (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M)

*Problem.* With the float weights at hand a codebook tensor still cost **10-18 %** of itself (13.10): the quantiser
chooses its rows with importance weights and at its own search scale, which the rank code can only approximate. The
block is nevertheless a deterministic function of the 256 float weights, the 256 importance values and the build of
the quantiser. If that function is computed again, nothing of the block needs storing.

*The quantiser, for one sub-block* (16 or 32 weights $x_i$, importance $q_i$; ggml's `quantize_row_iq2_*_impl`,
`quantize_row_iq3_*_impl`). With $\sigma^2 = c\,\frac{1}{256}\sum x^2$ over the block ($c = 1$ for IQ2_XXS and
IQ2_XS, $2$ for the others):

$$w_i = q_i\sqrt{\sigma^2 + x_i^2}, \qquad \tilde w_i = \sqrt{w_i}, \qquad \hat x_i = |x_i|.$$

For the types that store 7 signs for 8 weights, a group with an odd number of negatives has the weight of smallest
$w_i x_i^2$ flipped: its $\hat x_i$ becomes negative. Then for the scales $s_k = d_0 / (2K - 1 + k\,\delta)$,
$k = -n \dots n$ ($K$ = number of levels, $d_0$ = the largest $\hat x$, or three times the scale of
`make_qp_quants` for IQ2_XXS; $(n, \delta)$ = (6, 0.1), (9, 0.1), (9, 0.1), (15, 0.2), (9, 0.2) for the five types):

1. round every weight to a level, $l_i = \mathrm{clamp}(\mathrm{round}(\tfrac12(\hat x_i / s_k - 1)), 0, K - 1)$;
2. a group whose levels are not a row of the codebook takes the row $r$, among the rows of the nearest two or three
   lattice distances, of smallest $\sum_i \tilde w_i\,(s_k (2 r_i + 1) - \hat x_i)^2$ (the first on a tie);
3. the candidate's score is $(\sum w \hat x\, g)^2 / \sum w g^2$ with $g_i = 2 l_i + 1$; the best candidate and its
   least-squares scale $\sum w \hat x g / \sum w g^2$ are kept.

A last pass rounds once more at the kept scale (all groups, or only those that were off the codebook, by type) and
refits the scale. The block's $d$ is the largest sub-block scale over 31 (times 0.9875, 1.0125 or 1.033 for IQ2_S,
IQ3_XXS, IQ3_S), and each sub-block stores $\mathrm{clamp}(\mathrm{round}(\tfrac12(s / d - 1)), 0, 15)$.
Without a matrix (llama-quantize allows it for IQ3_XXS and IQ3_S) the weights are $w_i = x_i^2$.

*IQ1_S and IQ1_M* (`quantize_row_iq1_s_impl`, `quantize_row_iq1_m_impl`) search differently. The 32 (16) weights of a
sub-block are sorted; every split of the sorted list into three runs gets the levels $-1, 0, +1$, shifted by
$\pm\tfrac18$ (IQ1_M: one shift for each half, four combinations), and is scored by
$(\sum w x g)^2 / \sum w g^2$; the best split gives the levels and the scale. Groups that are not codebook rows take
the neighbour row of smallest $\sum w (s g - x)^2$, and the scale is refitted. ggml sorts with `qsort` on the values
alone; equal values are kept in their first order here (what glibc's merge sort does) - on the real tensors that
reproduces every block. For IQ1_M the sums of a split are accumulated weight by weight in sorted order; the port
keeps the running sums of the first two runs between splits, which performs the same additions in the same order.

*IQ4_NL and IQ4_XS* take the same road, though they are not codebook types. Their law was already re-computed (13.11);
the codes were predicted with the stored fp16 scale, while the quantiser rounds each weight to the table value nearest
to $x / (d\,l)$ with its unrounded $d$ (IQ4_NL: $x / s$). Re-computing the whole block removes the difference:
**0 of 262 080** (IQ4_NL) and **0 of 32 756** (IQ4_XS) real blocks missed, for matrix-made files and for static files
(no matrix needed); tensor 0.49 -> **0.01 %** (IQ4_XS, with matrix), 0.52 -> 0.01 % (static), IQ4_NL 0.07-0.09 -> 0.00 %;
41-54 MB/s on 8 laptop threads.

*What is stored.* The segment names the search (`cx`: 1 with the container's matrix, 2 without), the build
(`fz`, `gz`, below) and whether the floats pass through fp16 (`h16`). Its only blob is a patch list: the number
$m$ of blocks where the re-computed bytes differ from the file, their indices, and for each the XOR of stored and
re-computed bytes. The reader re-computes every block and applies the patches, so any file is rebuilt exactly; a
wrong guess of the build costs bytes, never exactness. Each block is computed from its own weights alone, so the
split of the work among threads cannot change a byte.

*Three things had to be copied before the bytes agreed* (each found by tracing blocks that missed; 32 756 real
blocks a type, mradermacher's importance-matrix files of Qwen2.5-Coder-0.5B against the upstream float tensors):

| whole blocks byte-identical | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S |
|---|---|---|---|---|---|
| the routine as written, levels of the starting-scale search as int | 99.805 % | | | | |
| levels as unsigned bytes | 100.000 % | 100.000 % | 99.966 % | 99.997 % | 99.982 % |
| and the float tensor read through fp16 | 100.000 % | 100.000 % | 100.000 % | 100.000 % | 100.000 % |
| the same without any fused product | 99.979 % | 98.96 % | 98.10 % | 99.30 % | 99.90 % |

IQ1_S and IQ1_M: **100.000 %** of 32 756 blocks each with the fused build's sites (99.98 % without any fused
product). The two sums of an IQ1_S split, $a x_0 + b x_1 + c x_2$, are fused as
$\mathrm{fma}(c, x_2, \mathrm{fma}(b, x_1, a x_0))$ in that build - found by the search over the sites, not guessed.

1. *Unsigned levels.* `make_qp_quants` keeps its levels in `uint8_t`. The flipped weight of a group is negative, its
   level $-1$ is read back as 255, the starting error is inflated and another starting scale wins. In the missed
   blocks the file held a candidate that the first port scored 0.05-0.7 % lower: an input of the search differed,
   not a rounding.
2. *Fused products* of the build, as in 13.11. The routines have 13 fusable sites of their own (mask `gz`); the
   build measured on these tensors fuses all of them.
3. *Which float file the quantiser read.* The uploader quantised an F16 conversion of the model. A weight near
   $10^{-8}$ is $-0$ there, and $x \ge 0$ gives the sign "plus". The reference is therefore taken as
   $\mathrm{f32}(\mathrm{f16}(x))$ when that reproduces more blocks (0.02 % of the weights change).

One shortcut is *not* exact and is not used: skipping a candidate equal to the one of the step before without
comparing which of its groups were on the codebook changed **1-3 %** of the blocks (those flags decide the last pass).

*The neighbour search, faster, with the same bytes.* Step 2 costs most of the time. For a lattice point the sums
$Q_r = \sum \tilde w (2 r_i + 1)^2$ and $P_r = \sum \tilde w (2 r_i + 1) \hat x_i$ do not depend on the scale, and

$$\sum_i \tilde w_i\,(s\,(2 r_i + 1) - \hat x_i)^2 = s^2 Q_r - 2 s P_r + \mathrm{const}.$$

They are kept in double for the group's current lattice point. The float value ggml computes differs from the exact
one by at most $2^{-20} S$, $S = \sum \tilde w_i (s (2K - 1) + |\hat x_i|)^2$ (three rounded operations a term, eight
additions, all on numbers no larger than $S$). A neighbour more than $2^{-14} S$ above the smallest exact value can
therefore neither win nor tie in float. If one neighbour is left it is the answer; otherwise ggml's float sum is
computed for those left, in list order. Outside $10^{-18} < S < 10^{30}$ the plain search runs. Checked against
the plain search: **0 of 1 103 340** blocks differ (real tensors with three masks, random, heavy-tailed, tied, tiny,
huge and sparse inputs; the comparison is part of the tests).

*Measured, through the whole container, byte-identical* (% of the tensor; real tensors as above):

| | codebook coding of 13.10 | re-quantised |
|---|---|---|
| IQ2_XXS | 18.13 % | **0.01 %** |
| IQ3_XXS | 13.34 % | **0.01 %** |
| IQ2_S | 10.84 % | **0.01 %** |
| IQ3_S | 9.98 % | **0.01 %** |
| IQ2_XS | 17.28 % | **0.01 %** |
| IQ1_S | 20.45 % | **0.02 %** |
| IQ1_M | 23.49 % | **0.01 %** |

*Speed.* The quantiser runs again, at packing and at rebuilding: **5.0-10.5 MB/s** of the quant file on 8 laptop
threads (IQ2_XXS 6.6, IQ2_XS 5.0, IQ2_S 10.5, IQ3_XXS 5.0, IQ3_S 8.7; IQ1_S 4.6, IQ1_M 3.1), **1.1-3.0 MB/s** on one. The coding of
13.10 rebuilds the same files at 14-24 MB/s. `laws="fast"` does not use the re-quantiser. The expectation that the
kept coefficients would give a factor 3 failed (1.1-1.4): the neighbour lists are short (8-59 rows), so the fixed
work of a search is as large as what was saved.

*How the packer decides.* On the first 2048 blocks of a tensor it tries the builds (`fz`, `gz`) with and without
the matrix, with the reference as it is and through fp16; if at least 90 % of the blocks come back whole the tensor
is re-quantised, else it is coded as in 13.10. The fp16 question is asked again on the whole first chunk.

*Limits.* The IQ1 searches sort with `qsort`, whose order of equal values depends on the C library; a quantiser
built on another C library may order ties differently (those blocks then go to the patch list). Two model families,
three builds (two uploaders, 2024 and 2026), x86. A tensor quantised from another float than
the reference (a fine-tune, another conversion) is not reproduced and falls back to 13.10.

Notes: `research/codec_free/PREDICTION_imxlaw.md` (sections "Codebook types re-quantised exactly" and "Speed of the
exact re-quantiser"); probes in `research/intcoder/cbx/`.

---

## 14. The versions ladder

`mlcodec/versions.py`.

### 14.1 Problem

Keep many fine-tunes of one base model on one GPU and switch between them in place, bit-exactly, without an
entropy decoder on the GPU.

### 14.2 Difference and the identity that makes it exact

All 16-bit parameters of the base live in one flat int16 buffer. For a version, per element
(`versions.py:306`):

$$\delta = \bigl(o_{16}(\text{ver}) - o_{16}(\text{base})\bigr) \bmod 2^{16},$$

stored as an int16, where $o_{16}$ here is the unsigned involution $u \oplus (s(u)\cdot \mathtt{0x7FFF})$
(`versions.py:41-42`). The switch (`versions.py:167-171`, `209-213`) computes

$$u' = o_{16}\bigl((o_{16}(u) + \text{sign}\cdot\delta) \bmod 2^{16}\bigr), \qquad \text{sign} = \pm 1 .$$

**Identity.** In $\mathbb{Z}/2^{16}$: $o(\text{base}) + (o(\text{ver}) - o(\text{base})) = o(\text{ver})$ and
$o(\text{ver}) - (o(\text{ver}) - o(\text{base})) = o(\text{base})$, whatever the size of the difference, because
addition modulo $2^{16}$ is a group and $o_{16}$ is an involution. So switching to a version and back restores the
base exactly, including across sign changes and for differences that overflow int16. Checked here on 300 000
random pairs. A version that is not a fine-tune of the base still round-trips; it only fails to compress.

### 14.3 The ladder of fixed-width streams

$\delta$ (as a signed number) is packed into a ladder of streams of width 1, 2, 4, 8 bits, then 16
(`_pack_level`, `versions.py:62-87`; the ladder is any increasing non-empty subset of $\{1,2,4,8\}$, 15 choices):

| width | holds | codes |
|---|---|---|
| 1 | $\delta = 0$ | 0 = zero, 1 = escape |
| 2 | $\lvert\delta\rvert \le 1$ | 0 = 0, 1 = $+1$, 2 = $-1$, 3 = escape |
| 4 | $\lvert\delta\rvert \le 7$ | $\delta + 7 \in 0..14$, 15 = escape |
| 8 | $\lvert\delta\rvert \le 127$ | int8, $-128$ = escape |
| 16 | everything | the value |

A value that does not fit a stream writes the escape code there and takes **the next entry of the next wider
stream, in order**; no positions are stored. So stream $j+1$ has exactly as many entries as stream $j$ has
escapes. For every block of 1024 values of a stream, one int32 gives the number of escapes before the block, so a
GPU kernel can decode each block alone: within the block the rank of an escape is a prefix sum of the escape mask
(`level_kernel`, `versions.py:128-146`: `rank = cumsum(esc) - 1`, `nxt[base + rank]`).

*Lossless:* by induction from the widest stream down; stream $j$'s values are its direct codes with the escapes
replaced, in order, by the values of stream $j+1$.

**Kernels** (Triton; `versions.py:119-184`): `level_kernel` expands one stream into an int16 array given the next;
`apply_kernel` expands the first stream and applies the identity of 14.2 in place; `whole_kernel` applies a
version stored whole. Without Triton the same arithmetic runs as torch operations (`versions.py:187-244`).

### 14.4 Cost model and choice of ladder

With $N_w$ the number of values a $w$-bit stream cannot hold (`_cost`, `versions.py:49-55`), a ladder
$w_1<\dots<w_k$ costs, in bytes,

$$\sum_{j=1}^{k} \Bigl(\frac{L_j w_j}{8} + 4\Bigl\lceil \frac{L_j}{1024}\Bigr\rceil\Bigr) + 2N_{w_k}, \qquad L_1 = n,\ L_{j+1} = N_{w_j}.$$

The cheapest of the 15 ladders is used; if it costs at least $2n$ bytes the version is stored whole as its 16-bit
difference, "100 % of a copy, never more" (`versions.py:316-320`). The streams are fixed-width, not entropy-coded:
that is the price of decoding with plain tensor arithmetic.

### 14.5 Verification and limits

After adding or loading a version the store switches to it and back and compares two sums over the flat buffer,
$\sum u_i$ and $\sum u_i\,((i \bmod 251)+1)$, with those of the source (`versions.py:99-114`, `337-352`). This is a
weak, non-cryptographic check. `_parse` recomputes every block offset from the codes before a file's data reaches
the kernel (`versions.py:417-453`). Limits: bfloat16 / float16 parameters on one device; parameters of other
types are kept as full copies per version when they differ; escapes are limited to $2^{31}$.

---

## 15. The integer coder `fdli`

**Revision documented:** `src_c/fdli.c`, **23 403 bytes, modified 2026-12-02 17:00:42, committed as `3f7391a` at
17:04** (stream format version 2). This file changed twice while these documents were written: I first read an
untracked draft of 19 839 bytes (16:32); commit `abd076b` (16:53) added a 20 625-byte version together with
`mlcodec/ints.py`, a build entry and tests; commit `3f7391a` replaced it with the present one (state range,
reciprocal division, one-load decode table, predictor sampling, version byte 1 to 2). Everything below describes
the 23 403-byte revision, re-read at the end and unchanged at 17:10. Line numbers are of that file.

Checked here against this revision: the rANS recurrences with its parameters (Python transcription); a round trip
of five small arrays through `mlcodec.ints` with the library as built at 17:03 (int64 grid, int32 ramp, bool grid,
int8, empty), all exact; 300 single-bit flips of one stream, all rejected.

### 15.1 Problem

Integer streams (a checkpoint's integer tensors, the whole numbers of section 12, quantisation residuals of
section 13) were going through the float coder or a bit packer and lost to generic coders. `fdli` is the integer
path. It is used by `mlcodec.ints`, by `torch_save` for integer and boolean tensors (entry kind `fdli`,
`mlcodec/torch_ckpt.py:181-184`) and by `mlcodec.rules` (stream code 201, `mlcodec/rules.py:265-268`). The GGUF
container still uses zstd.

### 15.2 Stream

`fdli_encode` (`fdli.c:432-475`). Values of width 1, 2, 4 or 8 bytes are sign- or zero-extended to 64 bits.
Header, 48 bytes (`fdli.c:44`, `457-460`): `"FDLI"`, version 2, width, signedness, predictor id, $n$ (u64), row
length `stride` (u64), minimum (u64), block count (u32), 4 zero bytes, **checksum of the original bytes** (u64).
Then one u32 length per block, then the blocks of $2^{18}$ values. If any block would push the total to the raw
size or beyond, the whole stream is stored raw (predictor id 255) with the same header. So
$\text{size} \le 48 + n\cdot\text{width}$.

`mlcodec.ints` (`mlcodec/ints.py`, `encode` / `decode`) wraps this for arrays: magic `FDLJ`, $n$, piece size, piece
count, one length per piece, then the pieces. An array is cut into pieces of $2^{20}$ values (rounded down to whole
rows; $2^{22}$ values when repeats are present, section 15.14), each piece is coded independently as a plain `FDLI`
stream, a copy piece `FDLZ` or a rank piece `FDLR` (section 15.10), and pieces are coded on parallel threads.
Predictors therefore do not see across a piece boundary.

### 15.3 Prediction over $\mathbb{Z}/2^{64}$

One predictor for the whole stream (`fdli.c:49-50`, `360-389`). Let $L$ be the shift by one position and $U$ the
shift by one row (`stride` positions) on the flat sequence, with zeros before the start. All arithmetic is 64-bit
wrapping.

| id | residual $e$ | needs rows |
|---|---|---|
| 0 | $x - \min x$ | no |
| 1 | $(1-L)\,x$ | no |
| 2 | $(1-L)^2 x$ | no |
| 3 | $(1-L)(1-U)\,x$ | yes |
| 4 | $(1-L)^2(1-U)\,x$ | yes |
| 5 | $x - \operatorname{med}(a, b, a+b-c)$, $a$ = left, $b$ = up, $c$ = up-left (LOCO-I / JPEG-LS) | yes |
| 6 | $(1-U)\,x$ | yes |

The general form is $(1-L)^{k_h}(1-U)^{k_v}$ with $(k_h, k_v)$ from the tables `KH`, `KV`. The median predictor
(`med`, `fdli.c:350-356`) with signed comparisons: $\min(a,b)$ if $c \ge \max(a,b)$, $\max(a,b)$ if
$c \le \min(a,b)$, else $a+b-c$; for the first row it is the left neighbour; $c=0$ at the first position of the
second row.

$L$ acts on the flat sequence: the first value of a row is predicted from the last value of the previous row.
The operator is applied in place as $k_h$ backward passes of $x_i \leftarrow x_i - x_{i-1}$ and then $k_v$ of
$x_i \leftarrow x_i - x_{i-s}$; the median residual is also computed in place, from the last index down, so that
every step reads only values at lower indices, which are still original (`fdli.c:361-374`).

*Inverse and proof.* $L$ and $U$ are commuting shift operators on sequences over the ring $\mathbb{Z}/2^{64}$ with
zero history, so $1-L$ is invertible with inverse the prefix sum $\sum_{j\ge0} L^j$, and likewise $1-U$ with the
prefix sum along columns. `rebuild` (`fdli.c:376-389`) applies the $k_v$ column sums and then the $k_h$ running
sums; because the operators commute, the order does not matter. For the median, the decoder forms the same
prediction from already-rebuilt values (causal neighbours only) and adds it. Predictor 0 adds the stored minimum.
Checked here (on the first revision's logic, which is unchanged): all six inverses on random 64-bit data, and
$(1-L)^2(1-U)$ against its expansion $x_i - 2x_{i-1} + x_{i-2} - x_{i-s} + 2x_{i-s-1} - x_{i-s-2}$.

*Zigzag.* For predictors 1-6 the residual is folded: $z = (e \ll 1) \oplus (e \gg_{\text{arith}} 63)$, inverse
$(z \gg 1) \oplus -(z \wedge 1)$ (`fdli.c:357-358`). Predictor 0's residual is already non-negative.

*Choice of the predictor* (`sample_cost`, `fdli.c:413-430`; loop at `fdli.c:450-454`). Each admissible predictor
is costed (15.6) on up to 4 windows: the first $2^{16}$ values of 4 evenly spaced blocks. Each window is preceded
by as many values as the predictor looks back ($k_h + k_v\cdot$stride, or stride $+1$ for the median), so the
residuals inside the window are exactly those of the whole stream. The cheapest predictor wins. This is a sample:
on a stream whose character changes outside the sampled windows the choice can be suboptimal, never incorrect.

### 15.4 The token rule

`tokenise` (`fdli.c:112-126`), for an unsigned value $v$:

- $v < 16$: token $= v$, no raw bits;
- $v \ge 16$: with $n = \lfloor\log_2 v\rfloor \ge 4$ and $b$ the two bits after the leading one,
  token $= 16 + 4(n-4) + b$, followed by the $n-2$ remaining low bits written raw.

For $n = 63$ and $b = 3$ the token is 255: **256 tokens cover all 64-bit values**. Decoder (`fdli.c:338-343`):
for a token $\tau \ge 16$, $n = 4 + \lfloor(\tau-16)/4\rfloor$ and
$v = 2^n + ((\tau - 16) \bmod 4)\cdot 2^{n-2} + \text{raw}$. Checked here: exact inverse on 270 000 values
including the extremes, and every token 0..255 occurs.

**Direct mode.** If every value of a block is below 256, the value itself may be used as the token (no raw bits):
an exact order-0 (or order-1 by context) code of the values (`fdli.c:162-165`, `327-332`).

### 15.5 Contexts, tables, rANS

**Context** (`ctx_of`, `fdli.c:129-134`), chosen per block. Let $\lambda(v) = \min(\ell(v), 15)$.

| mode | context of value $i$ |
|---|---|
| 0 | none |
| 1 | $\lambda(v_{i-1})$ |
| 2 | $\lfloor(\lambda(v_{i-1}) + \lambda(v_{i-\text{stride}}) + 1)/2\rfloor$, the upper term 0 in the first row |

Indices are block-local; position 0 has context 0. At most 16 contexts. The context depends only on values
already decoded, so the decoder can form it; it gets $\lambda$ of a token from the 256-entry table `NBT`
(`fdli.c:62`, `83-86`) without rebuilding the value first.

**Tables.** Static, per block and context: 12-bit frequencies summing to $2^{12}$ (`normalise`, `fdli.c:91-110`:
$f = \max(1, \lfloor 4096\,h/T\rfloor)$, any deficit added to the most frequent symbol, any excess taken from the
currently largest frequencies). Serialised in a bit stream (`fdli.c:240-245`): per used context the index of the
last used symbol (8 bits), then per symbol up to it one presence bit and, if present, the bit length $\ell(f)$ in
4 bits and the $\ell(f)-1$ bits below the leading one. A 16-bit mask says which contexts have a table.

**rANS** (`fdli.c:268-277`, `288-297`): four interleaved states (value $i$ uses state $i \bmod 4$), 16-bit words,
encoding backwards, with

$$M = 2^{12}, \qquad x \in [2^{15},\ 2^{31}).$$

- encode: if $x \ge f \cdot 2^{19}$, output the low 16 bits and shift; then
  $x \leftarrow \lfloor x/f\rfloor 2^{12} + (x \bmod f) + c$, evaluated with the same reciprocal as `fdl4`
  (section 7.2; `fdli.c:246-253`);
- decode: one table load $t = D[k][x \bmod 2^{12}]$ holding the symbol, $f-1$ (12 bits) and the offset
  $(x \bmod 2^{12}) - c$ (12 bits); $x \leftarrow f\,\lfloor x/2^{12}\rfloor + \text{offset}$; if $x < 2^{15}$,
  $x \leftarrow x\,2^{16} + \text{word}$.

*Invariant.* The threshold is $(2^{15} \gg 12)\cdot 2^{16}\cdot f = f\,2^{19}$. After the test $x < f\,2^{19}$, so
the new $x < 2^{19}\cdot 2^{12} = 2^{31}$. If a word was shifted out, $x \ge 8f$ and the new $x \ge 8\cdot 2^{12}
= 2^{15}$; if not, $x \ge 2^{15}$ and $f \le 2^{12}$ give $\lfloor x/f\rfloor \ge 8$ and the same bound. One shift
suffices because $2^{31}/2^{16} = 2^{15} \le f\,2^{19}$. The inverse argument is that of section 7.3. Keeping the
state below $2^{31}$ is what makes the 32-bit reciprocal exact. Checked here: on 40 random streams the reciprocal
form equals $\lfloor x/f\rfloor 2^{12} + (x \bmod f) + c$, every state stays in range, and decoding returns the
symbols.

*End check.* The encoder starts every state at $2^{15}$; the decoder requires that after the last symbol **all
four states equal $2^{15}$ and the word stream is exactly consumed** (`fdli.c:346`). A context that the mask says
is unused has an all-zero table and decodes to symbol 0 (`fdli.c:308`); a damaged stream that reaches one is
caught by the end check or the checksum.

Block layout: `cfg` (context mode, bit 2 = direct), context mask (u16), bit-stream length (u32), rANS length (u32);
the bit stream (tables, then the raw bits of all values in order); the four final states and the words
(`fdli.c:224-286`).

### 15.6 The encoder's choices and the fixed-point $\log_2$

`ilog2fix` (`fdli.c:68-77`) is the same repeated-squaring $\log_2$ as in section 4.3, in 16.16 fixed point; a table
`LG[1..4096]` is filled once. `tables_cost` (`fdli.c:137-155`) returns, in units of $2^{-16}$ bit, the coded size
of a set of token counts under their own normalised tables,

$$\sum_{k}\sum_{s} h_k(s)\,\bigl(12 - \log_2 f_k(s)\bigr) \;+\; \text{table bits},$$

and `choose_block` (`fdli.c:159-184`) gathers, in one pass over the block, the counts of all six configurations
(context mode 0 / 1 / 2, token or direct), adds the raw bits and the 11-byte block header, and takes the cheapest.
Because the cost uses the *normalised* frequencies and the real table format, it is the size the rANS coder will
produce up to its flush, not an entropy estimate. All integer: the same choices on every compiler and CPU
(header comment, `fdli.c:21-22`). `fdli` is built with `-O3` and uses no floating point.

### 15.7 Checksum and robustness

`hash64` (`fdli.c:216-222`): $h = \mathtt{0x9E3779B97F4A7C15} \oplus \text{len}$; for every 8 input bytes $v$:
$h \leftarrow (h \oplus v)\cdot\mathtt{0x9E3779B97F4A7C15}$, $h \leftarrow h \oplus (h \gg 29)$; the last partial
word is zero-padded and mixed with two more multiplications and shifts. It is taken over the **original bytes**
and compared after decoding (`fdli.c:486`, `510`; decoder code $-7$). It is a different, simpler function than
the `fdl4` block checksum; like that one it is not cryptographic and has no stated collision analysis.

Decoder return codes (`fdli.c:476-514`): $-1$ header does not match the caller's $n$, width or the version; $-2$
raw size; $-3$ inconsistent header fields; $-4$ out of memory; $-5$ a block does not decode; $-6$ trailing or
missing bytes; $-7$ checksum mismatch.

Measured (laptop, `research/intcoder/test_fdli.log`, last line): 3000 damaged streams, 2999 refused, 1 decoded
to the right values, 0 decoded to wrong values without an error. Checked here: 300 single-bit flips, 300
refused.

Version 1 streams (written by the revision of commit `abd076b`, which was current for eleven minutes) are refused
by this revision:
the decoder requires the version byte to equal 2 (`fdli.c:480`). CHANGELOG.md says of checkpoints "files written
before still load"; that is true of files written with the older word-view path, not of version-1 `fdli` entries.

### 15.8 Numbers

**Measured** on the laptop, bit-exact round trips, `research/intcoder/test_fdli.log` (dated 17:04, after the last
source edit), percent of raw, 4 M values each:

| tensor | fdli | lzma, same machine | package before (float path) |
|---|---|---|---|
| int64 token ids | 19.62 | 22.44 | 32.4 |
| int32 token ids | 39.24 | 44.44 | 64.0 |
| uint16 ids | 74.91 | 81.26 | 82.9 |
| int32 indices 0..255 | 25.01 | 26.16 | 50.5 |
| 0/1 mask in int32 | 3.13 | 3.66 | 15.8 |
| int64 arange | 0.00 | 3.07 | - |
| bool lower triangle 2048x2048 | 0.05 | 0.07 | - |
| int8 weights, normal sd 20 | 79.82 | 81.12 | - |

Speeds in that log: encode 59-546 MB/s, decode 94-862 MB/s (one laptop; not a benchmark of record). ERA5 surface
fields, whole numbers recovered by `mlcodec.rules`, bits per value, first sample of each field: fdli 8.537 /
7.598 / 5.920 / 4.245; median + pcodec as in the study 8.815 / 7.985 / 6.231 / 5.073; through the package
(`research/intcoder/era5_package.log`) 8.592 / 7.614 / 5.891 / 4.283 against 11.384 / 10.558 / 9.855 / 6.229
before. Not measured: other machines, real token-id text (commit message of `abd076b`).

**Computed before the C was written** (ideal code lengths, no coder; `research/intcoder/cost_model.log`, the same
file as `C:\tmp\ckpt-pub\intcoder\cost_model.log`): 19.62 / 39.25 / 74.93 / 25.00 / 3.13 % on the first five
tensors, and on the ERA5 fields with the median predictor and the best contexts 8.873 / 7.883 / 6.526 / 4.244
bits. `postmortem1.log` then compared predictors on paper: with contexts, $(1-L)^2(1-U)$ gave 8.553 and 5.893 on
the first and third field, $(1-L)^2$ 7.618 on the second, the median 4.244 on the fourth. That comparison is what
added predictors 2-4 and 6, which `PREDICTION_int1.md` (written first) did not list. Computed and measured agree
to within 0.03 bit on those four fields and to 0.02 points on the tensors.

### 15.9 Limits of the documented revision

One predictor per stream (per piece of $2^{20}$ values, $2^{22}$ with repeats, section 15.14, through `mlcodec.ints`), chosen on a sample; the C call is
single-threaded and holds $8(n+1)$ bytes for the values plus about 4 MB of block buffers and tables; `tabs_init` fills two
static tables on first use without a lock (concurrent first calls write identical values); little-endian hosts
only; no reference input, so it cannot code an integer tensor as a delta of an earlier one; the revisions of
commits `abd076b` and `3f7391a` write different stream versions. I did not run `tests/test_ints.py`.

### 15.10 The three kinds of piece, and how one is chosen

`mlcodec.ints` cuts an array into pieces (section 15.2). Each piece is stored in exactly one of three forms, told
apart by a 4-byte magic at the start of the piece:

| magic | kind | what follows |
|---|---|---|
| `FDLI` | **plain piece** | one `fdli` stream, section 15.2-15.8 (`fdli_encode`, version 2); also the form of an old blob written before copy and rank pieces existed |
| `FDLZ` | **copy piece** | a LITERAL / COPY parse; section 15.11. Written by `mlcodec.ints` as `LZ`, `mlcodec/ints.py:78` |
| `FDLR` | **rank piece** | the values renumbered by frequency plus a dictionary; section 15.13. Written by `mlcodec.ints` as `RK`, `mlcodec/ints.py:79` |

The decoder does not need to be told which kind a piece is: it reads the magic (`_part_decode`, `mlcodec/ints.py`).
A plain `FDLI` piece is always accepted, so **a blob written before copy and rank pieces existed still decodes**;
`decode`'s signature and the `FDLJ` container are unchanged.

**Choice per piece** (`_piece`, `mlcodec/ints.py`). Let $n$ be the piece size in values.

1. `plain = _plain(a, signed, stride)` (`_plain`): the plain coder `_one`, **or** the rank form `_rank`, whichever
   byte length is smaller; tie goes to the plain form. `plain` is the baseline every other form must beat. (The
   rank form itself is always tried; only **copy** is disabled by `copy=False`, `encode(..., copy=...)`.)
2. **Skip copy** when `copy=False`, or when $n < 64$, or when `plain` is already shorter than half a bit per
   value ($16\cdot|\text{plain}| < n$, i.e. $8|\text{plain}|/n < \tfrac12$): return `plain`. (No rank piece is
   ever considered for $n < 4096$, section 15.13.)
3. **Probe** `_worth_copy(a, plain_bits)`, with `plain_bits = 8 * len(plain) / n`, the piece's current coded rate
   in bits per value. If the probe is false, return `plain`. The probe is **greedy, not optimal**: it runs
   `fdli_lz_parse` (section 15.11) on up to three windows and estimates; it does not run `fdli_lz_parse_opt`.
   - window size $m = \min(2^{15}, n)$ (`PROBE`), $m$ values contiguous; windows start at $0$, $\max(0,(n-m)//2)$,
     $\max(0, n-m)$, duplicates removed (so one window when $n \le m$);
   - for each window, greedily parse; let `nl` = number of literals, `nm` = number of matches;
   - estimate: $\text{est} \mathrel{+}= \text{nl}\cdot\text{plain\_bits} + \text{nm}\cdot 20.0$,
     $\text{raw} \mathrel{+}= (\text{window size})\cdot\text{plain\_bits}$;
   - return `est < 0.85 * raw`: the copy description is likely **at least 15 % smaller** than the plain one;
   - if `fdli_lz_parse` runs out of memory on any window, return false.
4. **Build the copy piece** `_copy(a, signed)` with the optimal parse `fdli_lz_parse_opt` (section 15.12). Return
   `None` (fall back to `plain`) when there is no match (`nm == 0`), on failure (`(size_t)-1`), or when literals
   are more than 90 % of the piece ($\text{nl} > 0.9\,n$).
5. **Smallest coded size wins:** return the copy piece only if its byte length is strictly smaller than `plain`;
   otherwise return `plain`. The rank form was already applied inside `plain`, and inside the literal stream
   (section 15.13).

The same `_worth_copy` probe decides whether a plain sequence is cut into longer pieces at all
(`_worth_copy(flat, 12.0)`, section 15.14; `if copy and not stride and n > PIECE ...`, `mlcodec/ints.py`): there
`plain_bits` is fixed at 12.0, not measured from a coding; `copy=False` disables longer pieces as well as copy
pieces.

### 15.11 Copy pieces (`FDLZ`): the LITERAL / COPY parse

A **match** (copy) says: the next $L$ values equal $L$ values $d$ positions back, inside the piece. A **literal**
is a value stored as it is. The parse divides the piece into a stream of literals and a list of matches; the
minimum match length is `LZ_MIN = 3`, matches never cross the piece boundary, and $d \ge 1$.

**Header.** `FDLZ`, then seven u32 little-endian (`struct.pack("<IIIIIII", ...)`, `mlcodec/ints.py`):

| field | meaning |
|---|---|
| `nl` | number of literal values |
| `nm` | number of matches |
| `crc` | CRC-32 (`zlib.crc32`, `& 0xFFFFFFFF`) of the original piece's raw bytes; **still written; the decoder does not check it** (see below) |
| `l0` | byte length of the literal stream |
| `l1` | byte length of the literal-run-length stream |
| `l2` | byte length of the match-length stream |
| `l3` | byte length of the distance stream |

**Four streams**, in this order after the header; `l0 + l1 + l2 + l3` plus the 32-byte header equals the piece
length; every stream array has room for $n$ entries:

1. **literals** — the `nl` literal values in original order. Coded by `_plain` (plain `FDLI`, or rank form `FDLR`
   when smaller, section 15.13; `stride = 0`); `_uncopy` accepts any piece kind for this stream. Inside it, values
   keep the array's element type and signedness.
2. **literal run lengths** — for each match, the number of literals before it (`litrun[k]`); `nm` u32 values; coded
   by `_one`, plain `FDLI`, unsigned, `stride = 0`. `litrun[0]` counts literals before the first match; a match may
   be preceded by 0 literals; total literals = `nl`.
3. **match lengths** — `nm` u32 values, **stored as $L - 3$** (`LZ_MIN` subtracted); $L = \text{len}[k] + 3$ on
   decode; coded by `_one`, plain `FDLI`, unsigned.
4. **distances** — `nm` u32 values, distance in **values** (not bytes); **distance code 0 means "the same distance
   as the previous match"**; the previous match's distance `last` starts at 0; coded by `_one`, plain `FDLI`,
   unsigned.

**Decoder rule, exactly as `fdli_lz_expand` implements it** (`src_c/fdli.c`, `LZ_MIN = 3`, element width $w$ bytes,
output `dst`, total $n$ values; returns 0, else -1). `pos` = output position in
values, `lp` = literals consumed, `last` = distance of the previous match. Let $D$ be the output array of $n$ values
being built. `_uncopy` checks header size `32 + l0 + l1 + l2 + l3`, `nl <= n`, `nm <= n`. Then:

```text
pos = 0; lp = 0; last = 0
for k in 0 .. nm-1:
    lr = litrun[k]; L = len[k] + 3; dd = dist[k] != 0 ? dist[k] : last
    if (lr > nl - lp || lr > n - pos) return -1
    copy lr literals from lit[lp .. lp+lr) to D[pos ..); pos += lr; lp += lr
    if (dd == 0 || dd > pos || L > n - pos) return -1      // a match may not read before the start, nor past the end
    for b in 0 .. L*w - 1: D[pos*w + b] = D[pos*w + b - dd*w]   // byte-wise, forward
    pos += L; last = dd
if (nl - lp != n - pos) return -1                          // all remaining literals fill the tail
copy (nl - lp) literals from lit[lp ..) to D[pos ..); return 0
```

The match copy is **byte-wise, reading bytes as it writes them**: source and destination may overlap; when
$dd < L$ the copied region repeats with period $dd$ values. `dist[k] = 0` is resolved to `dd = last`; `last` is
updated to `dd` after each match. On any bounds failure `fdli_lz_expand` returns -1.

**No outer CRC-32 on a copy piece.** The `crc` field is written (`zlib.crc32`, `& 0xFFFFFFFF`, of the original
piece's raw bytes) but **not checked on decode** (`_uncopy`; `src_c/fdli.c`, `fdli_lz_expand`; `mlcodec/ints.py`).
A single flipped bit anywhere in a `FDLZ` piece can no longer produce decoder code -7 from the outer checksum.
**Why no protection is lost:** every sub-stream is itself a plain `FDLI` stream whose 48-byte header carries a
checksum `hash64` of its **decoded** values (`fdli_encode`, `fdli_decode`, section 15.7; `hash64`, decoder code
$-7$). The match streams are plain `FDLI` (`_one`); the literal stream is `FDLI` or a `FDLR` rank piece
(section 15.13; `_plain`), either way its inner `FDLI` streams are checksummed; `_part_decode`. The expansion
(`fdli_lz_expand`) is a **deterministic function** of those four streams' decoded values, so a bit of damage
either makes a sub-stream refuse (`fdli_decode` $-1..-7$, `_uncopy` `-1`, `_part_decode` nonzero -> `_uncopy`
returns it, `decode` raises `ValueError`, `mlcodec.ints`) or leaves the four streams' values, hence the rebuilt
piece, unchanged. Measured (`research/intcoder/fuzz_copy.py`, laptop): **12 000 single-bit damages** of copy /
rank streams (three dtypes), every one **either refused or decoded exactly, none decoded to wrong values**.

**Four streams on threads (`par`).** A single copy piece, when it is the only piece being decoded (`k == 1`,
`decode`), decodes its **four streams on four threads** when threads are enabled (`par` in `_uncopy`;
`_threads(threads) > 1`; `ThreadPoolExecutor(4)`), used when `nl + 3*nm > 2^17`; otherwise in order. Streams are
checked and the expansion runs after all four are ready. Measured on **2.96 M real GPT-2 token ids** (laptop;
`research/intcoder/prof_dec.py`, best of 5): decode **851 -> 1413 MB/s with all threads, 876 -> 1195 MB/s with
one**; before the change the **CRC-32 was 30 % of decode time** and the four streams decoded in turn **another
30 %**. (Section 15.14's measured piece-size effect is separate.)

**The greedy parser `fdli_lz_parse`** (not used for the stored piece; `_worth_copy` probes with it). Same output
streams; `LZ_MIN = 3`; a hash table of $2^{17}$ slots (`LZ_HB = 17`) keyed by a hash of 3 values; per position,
with `start` = first unconsumed literal and `last` = last distance: take the hash-chain candidate $j$ if
`lz_len(j, i) >= 3`; then, if `last != 0` and $i \ge$ `last`, the **same-distance** candidate `i - last`, kept when
its length `k >= 3` and `k + 1 >= best`; then **one step of lazy matching**: if $3 \le$ `best` $< 32$ and
$i + 4 \le n$, drop the match when a candidate at $i + 1$ is longer than `best + 1`. Emit match
(`litrun = i - start`, `len = best - 3`, `dist = d == last ? 0 : d`, `last = d`), insert table entries inside the
match, `i += best`, `start = i`. Trailing values are literals. `fdli_lz_parse` returns `(size_t)-1` on out of
memory.

### 15.12 The price-optimal parse `fdli_lz_parse_opt`

`_copy` builds the copy piece with `fdli_lz_parse_opt(src, n, w, lit, litrun, lens, dist, nlit)` (`src_c/fdli.c`):
the cheapest LITERAL / COPY description of the piece under a price model. It returns `nm`, or `(size_t)-1` on out
of memory. `fdli_lz_parse_opt` emits the same four streams (section 15.11; `lens[k] = L - 3`; distance 0
re-encoded against the previous match). Its prices are estimates for the real coder; the actual coded size is then
measured and the copy form is kept only if strictly smaller (section 15.10).

**Shortest path.** Positions $0..n$; `cost[0] = 0`, `cost[i] = \infty` for $i \ge 1$ (implementation:
`0xFFFFFFFF`); all prices in **integer units of 1/16 bit**. For $i = 0..n-1$, let $C_i$ = `cost[i]`, $r_i$ =
`rep[i]` (the repeat distance carried on the cheapest path into $i$; $r_0 = 0$; a literal edge carries $r_i$
forward, a match edge sets $r_{i+\ell} = d$). The recurrence solved is:

$$
\begin{aligned}
C_{i+1} &= \min\bigl(C_{i+1},\; C_i + \lambda_i\bigr) &&\text{literal edge: emit } x_i \text{ as a literal} \\
C_{i+\ell} &= \min\bigl(C_{i+\ell},\; C_i + \mu(\ell, d, \rho)\bigr) &&\text{match edge}
\end{aligned}
$$

where the match edge runs over every candidate $j < i$ with distance $d = i - j$, length

$$L = \operatorname{lz\_len}(j, i) = \max\{k \ge 0 : x[j \ldots j+k) = x[i \ldots i+k),\ i + k \le n\},$$

match length $\ell$ with `LZ_MIN = 3` $\le \ell \le L$, $\rho = [\,d = r_i\,]$. `cost[n]` is the estimated total;
**literal or match price = edge cost**, both in estimated bits (1/16-bit units).

**Match price** `lz_mprice` ($\mu(\ell, d, \rho)$, `src_c/fdli.c`; integer output, in 1/16-bit units):

$$\mu = 64 + \underbrace{16 + 2\,\operatorname{lg16}(\ell - \text{LZ\_MIN} + 1)}_{\text{length price}} +
\underbrace{\rho\ ?\ 24\ :\ 48 + \operatorname{lg16}(d)}_{\text{distance price}},$$

with $\operatorname{lg16}(x) = \lfloor 16 \log_2 x \rfloor$ (`ilog2fix(x) >> 12`; `ilog2fix` computes floor($\log_2 x$
$\cdot$ $2^{16}$) with integers only, section 15.6), $\ell - \text{LZ\_MIN} + 1 = \ell - 2 \ge 1$, $d \ge 1$. The base
64 = **4 bits for the literal-run entry**; `rep` (distance code 0, same distance as previous match, $\rho$) costs 24
(1.5 bits) instead of $48 + \operatorname{lg16}(d)$ (3 bits + $\log_2 d$); $\mu$ = 4 + 1 + 2·$\log_2(\ell-2)$ +
(1.5 | 3 + $\log_2 d$) bits. All arithmetic is integer; no floating point.

**Literal price** $\lambda_i$ (`lp`, `src_c/fdli.c`; 1/16-bit units), from the piece's own value frequencies:

$$\lambda_i = \min(500,\; \operatorname{lg16}(n) - \operatorname{lg16}(c_i) + 8), \qquad c_i = \#\{k : x_k = x_i\},$$

i.e. order-0 $-\log_2(\text{share of } x_i)$ + 0.5 bit; `ln = lg16(n)` with $n \ge 1$; $c_i$ counts $x_i$ in the whole
piece; price capped at 500. Counting uses a table of $2^{18}$ slots (`LZ_VB = 18`), keyed
`x * 0x9E3779B97F4A7C15 >> 46`, linear probing; if the table would become more than half full the counting stops
and **every value gets the mean price** `16 * 12 = 192`. `lp` stores $\lambda_i$ as u16. No table bits for literals
are included in the literal price (the literal stream itself is coded by `_plain` afterwards, section 15.10).

**Candidate depth** `LZ_DEPTH = 12` (`src_c/fdli.c`): per position $i$, at most **12 match candidates** are
examined; every output array must hold $n$ entries. Order:

1. `depth = -1`: the **repeat-distance candidate first**: $d = r_i$, $j = i - d$, if $r_i \ne 0$ and $r_i \le i$;
2. then chained-hash candidates (`LZ_HB = 17`-bit hash of 3 values; chain `prev`; `head`), `depth = 0..LZ_DEPTH-1`;
   stop when the chain is empty (`c == 0`); skip $d = r_i$ (already tried);
3. quick reject: skip a candidate when `bestlen != 0` and `x[j + bestlen] != x[i + bestlen]` (it cannot beat the
   longest match so far); only $L \ge$ `LZ_MIN` produces edges; `bestlen` = longest $L$ seen over all candidates;
4. stop at $L \ge$ `LZ_LONG`.

**Length choices.** `covered` starts at `LZ_MIN - 1 = 2`. A candidate produces lengths only `if (isrep || L > covered)`:
`from = isrep ? LZ_MIN : covered + 1`, `to = min(L, LZ_LONG)`, every integer $\ell \in [\text{from}, \text{to}]$;
`covered` becomes `max(covered, L)`. A candidate longer than `LZ_LONG = 48` adds one further edge at **full length
$\ell = L$**. **Long-match shortcut** `LZ_LONG = 48`: if `bestlen > LZ_LONG`, the search jumps over the match:
positions $q = i+1 \ldots i + \text{bestlen} - 1$ are inserted into the hash table, a literal edge at $q$ is still
relaxed (`cost[q] + lp[q] < cost[q+1]`) when `cost[q]` is reachable, and $i$ continues at $i + \text{bestlen}$. (The
comment in the code: a long match is taken whole, and ends the search at its position; the positions inside cost a
literal each.) `LZ_LONG = 48`, `LZ_MIN = 3`, `LZ_DEPTH = 12`, `LZ_VB = 18`, `LZ_HB = 17` are the limits it applies.

**Traceback.** From `pos = n`, follow `flen` backwards (a `flen[pos] != 0` step is a match of that length, else one
literal), rebuild the four streams in reverse then reorder, then scan forward re-encoding distance:
`dist[k] = d == lastd ? 0 : d`, `lastd = d`, `lastd` starting at 0. (`fdli_lz_parse`, the greedy parser, does the
same `d == last ? 0 : d`.)

### 15.13 Rank pieces (`FDLR`): values renumbered by frequency

A **rank piece** stores the same values with every value replaced by its **rank: most frequent value -> 0**. `_rank`
(`mlcodec/ints.py`, called by `_plain`) returns `None` (no rank form) when it cannot pay; `_plain` keeps the rank
piece only when its byte length is strictly smaller than the plain form. `_rank` is called on every piece, inside
copy pieces on the literal stream, and `_unrank` (`_part_decode`, magic `FDLR`) decodes it.

**Renumbering.** `vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)`: `vals` = sorted distinct
values; `nv = vals.size`. `order = np.lexsort((vals, -cnt))`: primary key `-cnt` ascending (**counts descending**),
tie broken by `vals` ascending; `rank_of[order] = 0..nv-1`; stored stream = `rank_of[inv]` as u32, length $n$.
Rank 0 = most frequent value. The decoder rebuilds the rank order by the same `np.lexsort((vals, -cnt))`, then
`out = vals[order][rk]`, and checks `rk.max() < nv`, `nv >= 1`, `nv <= n`, `24 + len0 + len1 + len2 == piece
length`, `ln >= 24`. **The `crc` field is still written; the decoder does not check it** (`_unrank`; no outer
CRC-32 check; decoder code -7 can still come from a damaged inner `FDLI` stream).

**No outer CRC-32 on a rank piece.** The header field `crc` (CRC-32, `zlib.crc32`, `& 0xFFFFFFFF`, of the
original piece's raw bytes) is **still written** (`_rank`, `struct.pack("<IIIII", nv, crc, ...)`) **but not
checked on decode** (`_unrank`, `mlcodec/ints.py`; change: the outer CRC-32 is no longer recomputed). **Why no
protection is lost:** each of the three sub-streams is a plain `FDLI` stream whose header carries `hash64`, a
checksum of its **decoded** values, **checked in `fdli_decode`** (section 15.7, decoder code $-7$); `_unrank`
propagates a nonzero code. The renumbering is **deterministic**: `np.lexsort((vals, -cnt))` on the checksummed
`vals` / `cnt`, then `np.take(vals[order], rk, out=out)` (`np.take`; `rk.max() < nv` checked), so a bit of
damage either makes a sub-stream refuse or leaves its decoded values, hence the rebuilt piece, unchanged.
Measured (`research/intcoder/fuzz_copy.py`, laptop): **12 000 single-bit damages** of copy /
rank streams (three dtypes), every one **either refused or decoded exactly, none decoded to wrong values**.

**Dictionary stored.** `FDLR`, then five u32 (`struct.pack("<IIIII", nv, crc, len0, len1, len2)`), then three
streams, each **plain `FDLI`, unsigned where shown, `stride = 0`** (`_one`, not `_plain`; not rank-coded themselves;
not copy-coded), total `24 + len0 + len1 + len2` bytes:

| order | stream | contents |
|---|---|---|
| `len0` | values | `nv` values of the array's element type and signedness, **sorted ascending** (`np.unique` order) |
| `len1` | counts | `nv` u32 counts, **aligned with the sorted values, not with rank order** |
| `len2` | ranks | $n$ u32 ranks, one per input value, in input order |

**When rank form is tried** (`_rank`). Piece size $n \ge 4096$. On a subsample `s = a[::max(1, n // 65536)][:65536]`
(up to $2^{16}$ values, strided), with `c` = counts of distinct values in `s`: **skip** if `c.size > 0.7 * s.size`
(too many distinct in the sample), or if `8.0 * len(plain) / n - H < 1.0`, where `H = -(c * log2(c/s.size)).sum() /
s.size` is the order-0 entropy in bits per value of the sample, and `len(plain)` is the byte length of the plain
coding: rank form is tried only when plain coding saves at least **1 bit per value** against order-0 entropy. (The
choice itself is then made on exact output byte length, section 15.10.) The ranked streams are coded with
`stride = 0`.

**Why this helps.** The plain coder's token rule (section 15.4) gives short codes to **small** values: a value
below 16 is its own token, and above 16 the token grows with the bit length. Token ids in real text are frequent
or rare regardless of their size, so a frequent large id pays for its bit length on every occurrence. Renumbering
by frequency makes frequent values small; the dictionary and the rank stream are the price. **Measured cause**
(specification of this task; laptop, 2.96 M GPT-2 tokens): before renumbering, literals cost **12.49 bits a token**
against an **order-0 entropy of 10.28**. (End-to-end measured numbers: `docs/RESULTS.md`, "Integer coder on real
token-id streams".)

### 15.14 Why pieces are longer when repeats are present

A piece is **$2^{20}$ values by default** (`PIECE`, `mlcodec/ints.py`; rounded down to whole rows when `stride`
splits it: `PIECE - PIECE % stride`, and `stride >= PIECE` keeps $2^{20}$). When `copy` is true (`encode(...,
copy=True)`, default; `copy=False`, section 15.10, disables longer pieces as well as copy pieces), the piece is
a **plain sequence** (`stride = 0`, no row length) **and** $n > 2^{20}$ **and** `_worth_copy(flat, 12.0)`
(section 15.10, greedy probe on the whole array with `plain_bits = 12.0`, not the measured rate) returns true,
the piece is **$2^{22}$ values instead** (`PIECE_COPY`, `mlcodec/ints.py`; `piece = PIECE_COPY`; `if copy and
not stride and n > PIECE ...`). The longer window gives the LITERAL / COPY parse more repeats to find inside one
piece. This applies only when `stride = 0`; a strided grid keeps $2^{20}$-value pieces. (The `FDLJ` container
stores the piece size used; `decode` reads it back, section 15.2.)

**Why.** Repeats that cross a $2^{20}$-value boundary would otherwise be cut. **Measured** (specification of this
task; same stream; one piece): pieces of $2^{20}$ cut the repeats, **2.967 -> 2.401 bits per token** with one
piece. **The price.** One piece is not split across pieces (`k == 1`, `decode`; pieces are otherwise processed
in parallel across pieces, `ThreadPoolExecutor`, `mlcodec.ints`; a single copy piece then splits its four
streams across four threads `par`, section 15.11, when `nl + 3*nm > 2^17`), so decode speed halves: **1146-1427
MB/s -> 486-626 MB/s** (measured; 4-core Linux runner; a $2^{22}$-piece run decodes at 486-626 MB/s against
1146-1427 with $2^{20}$ pieces; see `docs/RESULTS.md`, "Integer coder on real token-id streams"; figures measured
before the CRC-32 removal, section 15.11, which leaves piece sizing unchanged). A copy piece must be inside one
piece, so repeats are only found within $2^{22}$ (or $2^{20}$) values. **No outer CRC-32 is checked on a copy
piece (section 15.11); `crc` is still written.**
