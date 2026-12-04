# Hidden whole numbers in floating-point data

Many tables of floating-point numbers were never measured as floats. They were computed from whole numbers: a star
position stored in radians was typed in as whole units of 0.001 s of time; a weather field was packed as
`reference + n x step` before someone unpacked it to float32; a survey image is detector counts times a calibration.
`mlcodec.rules` finds those whole numbers from the floats alone, stores them, and rebuilds every float bit for bit.
On such data a general float coder spends 20-40 bits a value on digits that carry no information.

Author: Sofia Budman. Code: `mlcodec/rules.py`, `mlcodec/_tables.py`, `src_c/fdlr.c` (C library `fdlr`); formats
`FDLRULE1`, `FDLRSET1`, `FDLRREC1`, `FDLRCAL1` (SPEC.md; frozen as format version 1).

## The measured standing

All numbers below are measured on free GitHub runners (4 logical CPUs), with a bit-exact round trip checked on every
run. Speeds are on one thread unless stated, and are only compared inside one job (runner CPUs differ by up to 2x).

### 1. Silesia `sao`: the file OpenZL (Meta) uses to show its structured compression

Star catalogue, 7,251,944 bytes, 258,997 records of 28 bytes. One job, AMD EPYC 9V45, one thread:

| coder | bytes | decode | encode |
|---|---|---|---|
| **mlcodec.rules** | **2,085,613** | **647 MB/s** | not measured in this job (27 MB/s on the previous tree) |
| OpenZL 0.3.0, compressor trained on this file (`zli train`, 9.2 min) | 2,210,422 | 583-593 MB/s | 76-89 MB/s |
| OpenZL, `--profile sao --level 9` | 2,358,130 | 571-608 MB/s | 34 MB/s |
| OpenZL, `--profile sao` default (the published figure) | 3,513,048 | 692-708 MB/s | 307 MB/s |
| pcodec 1.1.0, auto, level 12 (another job: Xeon 6975P-C) | 3,849,556 | 2,048 MB/s | 23 MB/s |
| pcodec, best mode per column when GIVEN our step (same job) | 2,098,410 | 1,587 MB/s | 22 MB/s |
| xz -9e / zstd -19 (same job) | 4,425,664 / 5,000,572 | 56 / 847 MB/s | 3.1 / 5.0 MB/s |

So: 5.6 % smaller than OpenZL trained, and about 9 % faster to decode on the same machine; no training. pcodec decodes
3-4 times faster; it reaches our size only when it is told the step.

Where our bits go (bits a record): RA whole numbers 14.3 and their rounding corrections 2.4; Dec 21.8 and 2.5; the
two proper motions 15.2; magnitude 4.9; spectral type 4.1. OpenZL's trained compressor, read from its own trace,
splits the record into the same six fields and spends 18.3 on RA and 26.9 on Dec: our whole lead is the step on
those two fields (about 4.3 bits a record).

### 2. ERA5 weather reanalysis (ARCO-ERA5, float32 fields of 721 x 1440)

| set | fields | as stored | pcodec auto | best pcodec form per field | **mlcodec.rules** |
|---|---|---|---|---|---|
| 23 surface variables x 12 hours, 1950-2022 | 276 | 16.07 bits a value | 11.68 | 8.69 | **5.58** (-35.8 %) |
| 6 pressure-level variables x 2 hours x 37 levels | 444 | 21.27 | 12.62 | 9.50 | **5.76** (-39.4 %) |

Smaller than the best pcodec form on all 29 variables (by 20-72 %). Encode 12.6-18.7 MB/s, decode 173-306 MB/s on one
thread (EPYC 7763 / 9V74; older integer coder); pcodec auto decodes 1,136-1,797 MB/s. The 36 fields that hold `nan`
(sea surface, waves, sea ice) have no step rule and are coded as ranks (below).

### 3. SDSS survey images (11 calibrated frames, 7 runs, bands g r i z, 33.5 megapixels)

The calibration is reversed to the whole detector counts; the image is rebuilt bit for bit from the counts and the
calibration (which the archive ships next to each frame). AMD EPYC 9V45:

| coder | bits a pixel | encode / decode |
|---|---|---|
| **mlcodec.rules** (counts; + the calibration: 4.859) | **4.640** | 263 / 844 MB/s |
| as archived (bzip2 of the FITS file) | 8.92 | - |
| bzip2 -9 / xz -9e / zstd -19 of the image | 8.62 / 8.56 / 10.14 | 22 / 2.5 / 3.4 encode |
| pcodec on the floats | 10.45 | 245 / 3,024 MB/s |
| FITS RICE_1 (fpack) on OUR recovered counts | 5.54 | 277 / 444 MB/s |
| JPEG-XL lossless effort 7 on OUR recovered counts | 4.90 | 7.9 / 136 MB/s |

0 pixels of 33.5 million left as exceptions, including 3 frames never looked at before the run.

## How it works

1. **The step.** The smallest gaps between neighbouring sorted values are small whole multiples of the step. A least
   squares fit on those gaps gives a first step; the fit then widens to larger values only as far as its current error
   cannot flip a rounding, and refits. This keeps the step exact for whole numbers near 1e8 (sao's right ascension
   runs to 8.6e7 steps). Two forms: `float(n x step)` with n of either sign, and `float(reference + n x step)`.
2. **The corrections.** Rebuilding `n x step` in double precision lands within a step or two of the stored value; the
   difference is stored in units of float steps (ordered bit patterns), once per level where a level always gets the
   same correction, otherwise per value.
3. **Other forms, the shortest kept:** a decimal grid `(base + m x g) / M`; ranks (each value's place in the sorted
   list of distinct values: the form that takes `nan` and uneven levels); an exception list for the few values that
   follow no rule. Whole numbers go to the package's integer coder (`fdli`).
4. **Calibrated images:** `counts -> float32((counts - sky) x calibration)` with the low mantissa bits dropped as the
   survey pipeline does; the counts are found per pixel and checked by rebuilding.

## What was there before (prior art), and what differs

- **pcodec FloatMult** (Loncaric et al.) already models a float as a whole multiple of a base and finds the base itself
  (powers of ten, trailing zeros, an approximate Euclidean gcd on pairs). On sao it does not take the mode: traced
  with a transcription of its code, the Euclidean base is 1.3e-3 to 2.9e-3 off (5 samples), its one-shot centring
  keeps the wrong multiples, and the mode is rejected (41.9 bits a value for RA; 16.5 with the exact base). The
  outward refinement above, started from pcodec's own estimate, reaches the exact base in 2-3 rounds. pcodec has no
  reference (offset) form, which packed weather data needs.
- **OpenZL** trains a graph of field splits, tokenisation, deltas and entropy coders; it has no step node.
- **GRIB / CF packing** (`add_offset + n x scale_factor`) is exactly what ERA5 floats hide; recovering it from the
  unpacked float32 copy was not found in the search.
- **SDSS documents** that its frames' calibration and sky subtraction "can be backed out". Using that for bit-exact
  lossless storage of the float frames was not found (thin search: 2 queries).
- **Ranks** are what image coding calls histogram packing: not new.
- Searched on 2026-12-03 (web, pcodec source read); no patent search.

## Limits

- Where the floats hide no whole numbers, this is level with pcodec and OpenZL, not better (a Hubble calibrated frame
  without its calibration: 24.8 bits a pixel against pcodec's 24.4).
- Decoding is 3-4 times slower than pcodec; encoding is slower than OpenZL's trained compressor.
- The cause of sao's rounding corrections (4.9 bits a record) is not known; 192 formula variants were tried.
- SDSS needs the calibration at decode time (shipped by the archive, not stored by us).

## Reproduce

Runner jobs in `research/rules_c/runner/` (`launch.sh '[ids]'`, `fetch.sh <run> <dir>`): 16 = sao against OpenZL
trained on one machine; 1 = sao against pcodec, zstd, xz; 4 and 5 = ERA5 other years and levels; 10 = SDSS. Every
prediction made before a run and its outcome: `research/rules_c/PREDICTIONS.md`; raw outputs:
`research/rules_c/results/`. Locally:

```python
import numpy as np, mlcodec.rules as rules
dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
data = open("sao", "rb").read()                      # Silesia corpus
blob = rules.encode_records(data, dt, 28)            # 28-byte header kept as is
assert rules.decode_records(blob) == data
print(len(blob))
```
