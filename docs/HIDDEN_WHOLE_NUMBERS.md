# Hidden whole numbers in floating-point data

A star catalogue may store positions in radians even though its source used integer time ticks.
A weather field may contain float32 values unpacked from a grid of `reference + n × step`.
For these arrays, [`mlcodec.rules`](../mlcodec/rules.py) can infer a grid and store the integer
indices plus rounding corrections. The SDSS example also requires the original calibration data.

See the [scientific data guide](scientific-data.md) for a short example and the
[format specification](../SPEC.md) for `FDLRULE1`, `FDLRSET1`, `FDLRREC1` and `FDLRCAL1`.
The [table routines](../mlcodec/_tables.py) and [C implementation](../src_c/fdlr.c)
support these formats. Author Sofia Budman.

## What does the step search itself save?

A dictionary works well when the same value occurs many times. A step can still be useful when almost
every value is different. The following experiment changes only the allowed representations in
`rules.encode`, using one thread and the same backend for each column. It measures the two coordinates
of all 258,997 stars in catalogue order. The rest of the record is excluded.

| Column | Distinct values | Inferred step | Plain or ranks allowed (bytes) | Automatic (bytes) |
|---|---:|---:|---:|---:|
| Right ascension | 258,579 | 0.015 arcsec | 1,383,068 | 539,851 |
| Declination | 258,303 | 0.010 arcsec | 1,701,154 | 793,733 |
| Both columns | | | 3,084,222 | 1,333,584 |

With this many distinct values, `rules.ranks` declines to build a dictionary. Allowing only ranks
therefore falls back to the same representation as `forms=()`. Automatic selection took **56.76% fewer
bytes**. Allowing only the step rule gave the same sizes as automatic selection on these columns.
This comparison is internal to MLCodec. The table below for the complete file uses a different scope.

After installing MLCodec, run [the example](../examples/sao_steps.py) from the checkout.

```sh
curl -fLO https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2
python examples/sao_steps.py sao.bz2
```

The script verifies the unpacked file digest, infers both steps in radians, converts them to arcseconds
for display and checks all six decodes byte for byte. The scales are never supplied to the detector.
For a high-repetition comparison see [robot actions and states](robotics.md). There, automatic selection
saved **1.96%** over ranks alone. The [synthetic tests](../tests/test_step_recovery.py) cover large indices,
a nonzero origin and signed joint angles.

### Can another compressor use the result?

Keep the encoder and its compression level fixed. Pass the output of `rules.detect` to
[pcodec](https://github.com/pcodec/pcodec) as a FloatMult hint. Both runs use pcodec 1.1.0, level 8.
The hinted encoder receives one inferred scale per column, with no catalogue constants in the code.

```sh
python -m pip install pcodec==1.1.0
python examples/sao_steps.py sao.bz2 --pcodec
```

| Column | Automatic pcodec (bytes) | pcodec with inferred step (bytes) |
|---|---:|---:|
| Right ascension | 1,355,760 | 534,349 |
| Declination | 1,703,970 | 809,110 |
| Both | 3,059,730 | 1,343,459 |

The two compressed columns take **56.09% fewer bytes**. Each pcodec stream decodes on its own
and matches the original bytes. The comparison measures stored bytes only. Detection requires an
extra pass and working memory. It does not demonstrate a speedup or an advantage on arbitrary floats.

### Interpreting a recovered step

Suppose the real step is `s` and the provisional estimate is `s × (1 + e)`. Dividing an exact value
`n × s` by that estimate gives `n / (1 + e)`. At 86 million steps, even a relative error of one part
per million shifts the estimated count by about 86. Rounding all the counts at that point would lock
in bad assignments. MLCodec starts with short gaps, refits near a central value, then doubles the
range as it recomputes the assignments. It also checks whether a fit through zero reduces the corrections.

This produces a useful numerical description. A single observed grid cannot uniquely identify the sensor
or its original resolution. For instance, recording only even ticks makes a grid twice as coarse plausible.
The byte comparison verifies reversibility. Physical interpretation needs separate evidence.

### How much of the column does detection need?

Run `python examples/sao_steps.py sao.bz2 --samples`. For each column the script draws 20 samples
without replacement at each size, using NumPy seeds 0 through 19. It compares the sampled steps with
the full-column fit at relative tolerance 1e-12. This diagnostic runs separately from the size comparison.

| Rows sampled | Right ascension matches | Declination matches |
|---:|---:|---:|
| 1,024 | 1/20 | 2/20 |
| 6,484 | 19/20 | 20/20 |
| 16,384 | 20/20 | 20/20 |
| 32,768 | 20/20 | 19/20 |

With 32,768 declinations, seed 6 produced **half** the full-column step. In that sample all fitted
indices were even. Halving the indices and doubling the step produced identical predicted float64
bits, so the same rounding corrections work. The other misses in this run returned no fit.

Extending the experiment with `--samples --trials 200` gave 189 direct matches and 11 such half-steps
for 32,768 declinations. At 16,384 rows all 200 samples matched for each column. These results
illustrate why a scale estimate and a check of the occupied integer levels are both useful.
These are observations on two columns, so the table cannot establish a universal sample size.
The example uses the full-column estimates for the pcodec runs.

## Benchmark results

The project checked bit-exact round trips on GitHub-hosted runners with four logical CPUs.
Speeds refer to original data in MB/s on one thread unless specified. Compare timings within
a single job because the runner CPUs vary.

### 1. Silesia `sao`: the file OpenZL (Meta) uses to show its structured compression

Star catalogue, 7,251,944 bytes, 258,997 records of 28 bytes.
The [OpenZL comparison](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/rules_c/results/runV/result-16/result.txt)
ran on an AMD EPYC 9V45. A [separate comparison](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/rules_c/results/runS2/result-1/rules_results_sao.txt)
on an Intel Xeon 6975P-C covers pcodec, xz and Zstd.

| coder | bytes | decode | encode |
|---|---|---|---|
| **mlcodec.rules** | **2,085,613** | **647 MB/s** | not measured in this job (27 MB/s on the previous tree) |
| OpenZL 0.3.0, compressor trained on this file (`zli train`, 9.2 min) | 2,210,422 | 583-593 MB/s | 76-89 MB/s |
| OpenZL, `--profile sao --level 9` | 2,358,130 | 571-608 MB/s | 34 MB/s |
| OpenZL, `--profile sao` default (the published figure) | 3,513,048 | 692-708 MB/s | 307 MB/s |
| pcodec 1.1.0, auto, level 12 (another job: Xeon 6975P-C) | 3,849,556 | 2,048 MB/s | 23 MB/s |
| pcodec, best mode per column when GIVEN our step (same job) | 2,098,410 | 1,587 MB/s | 22 MB/s |
| xz -9e / zstd -19 (same job) | 4,425,664 / 5,000,572 | 56 / 847 MB/s | 3.1 / 5.0 MB/s |

On this catalogue MLCodec produced a 5.6% smaller file than trained OpenZL, decoding at
647 MB/s versus 583–593 MB/s in the same job. The pcodec result with the exact step
supplied was close in size.

Where our bits go (bits a record): RA whole numbers 14.3 and their rounding corrections 2.4; Dec 21.8 and 2.5; the
two proper motions 15.2; magnitude 4.9; spectral type 4.1. OpenZL's trained compressor, read from its own trace,
splits the record into the same six fields and spends 18.3 on RA and 26.9 on Dec: our whole lead is the step on
those two fields (about 4.3 bits a record).

### 2. ERA5 weather reanalysis (ARCO-ERA5, float32 fields of 721 x 1440)

Raw outputs for [surface fields](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/rules_c/results/runB/rules_results_era5new.txt)
and [pressure levels](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/rules_c/results/runB/rules_results_era5lev.txt) report bits per value.

| set | fields | as stored | pcodec auto | best pcodec form per field | **mlcodec.rules** |
|---|---|---|---|---|---|
| 23 surface variables x 12 hours, 1950-2022 | 276 | 16.07 bits a value | 11.68 | 8.69 | **5.58** (-35.8 %) |
| 6 pressure-level variables x 2 hours x 37 levels | 444 | 21.27 | 12.62 | 9.50 | **5.76** (-39.4 %) |

Smaller than the best pcodec form on all 29 variables (by 20-72 %). Encode 12.6-18.7 MB/s, decode 173-306 MB/s on one
thread (EPYC 7763 / 9V74; older integer coder); pcodec auto decodes 1,136-1,797 MB/s. The 36 fields that hold `nan`
(sea surface, waves, sea ice) have no step rule and are coded as ranks (below).

### 3. SDSS survey images (11 calibrated frames, 7 runs, bands g r i z, 33.5 megapixels)

The [SDSS run](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/rules_c/results/runH/rules_results_calib.txt)
on an AMD EPYC 9V45 used 4.640 bits per pixel for detector counts. Including calibration
brings the total to 4.859. Decoding requires the calibration supplied with each frame.

| coder | bits a pixel | encode / decode |
|---|---|---|
| **mlcodec.rules** (counts only) | **4.640** | 263 / 844 MB/s |
| as archived (bzip2 of the FITS file) | 8.92 | - |
| bzip2 -9 / xz -9e / zstd -19 of the image | 8.62 / 8.56 / 10.14 | 22 / 2.5 / 3.4 encode |
| pcodec on the floats | 10.45 | 245 / 3,024 MB/s |
| FITS RICE_1 (fpack) on recovered counts | 5.54 | 277 / 444 MB/s |
| JPEG-XL lossless effort 7 on recovered counts | 4.90 | 7.9 / 136 MB/s |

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

- [**pcodec FloatMult**](https://github.com/pcodec/pcodec/blob/main/pco/src/mode/float_mult.rs) already models a float as a whole multiple of a base and finds the base itself
  (powers of ten, trailing zeros, an approximate Euclidean gcd on pairs). On [sao with pcodec 1.1.0](https://github.com/pcodec/pcodec/issues/435) it did not take the mode. Traced
  with a transcription of its code, the Euclidean base is 1.3e-3 to 2.9e-3 off (5 samples), its one-shot centring
  keeps the wrong multiples, and the mode is rejected (41.9 bits a value for RA; 16.5 with the exact base). The
  outward refinement above, started from pcodec's own estimate, reaches the exact base in 2-3 rounds. pcodec has no
  reference (offset) form, which packed weather data needs.
- [**ALP**](https://github.com/cwida/ALP) maps decimal data to integers using powers of ten. An angular step such as 2π/4096 need not be a decimal power.
- **OpenZL** trains a graph of field splits, tokenisation, deltas and entropy coders; it has no step node.
- **GRIB / CF packing** (`add_offset + n x scale_factor`) is exactly what ERA5 floats hide; recovering it from the
  unpacked float32 copy was not found in the search.
- **SDSS documents** that its frames' calibration and sky subtraction "can be backed out". Using that for bit-exact
  lossless storage of the float frames was not found (thin search: 2 queries).
- **Ranks** are what image coding calls histogram packing: not new.
- Searched on 2026-12-03 (web, pcodec source read); no patent search.

## Limits

- Without a grid, the result can be larger than competing formats. On a Hubble frame
  without calibration, MLCodec used 24.8 bits per pixel versus 24.4 for pcodec.
- A smaller file can cost more CPU time. On the SDSS frames pcodec decoded faster.
- The cause of sao's rounding corrections (4.9 bits a record) is not known; 192 formula variants were tried.
- SDSS needs the calibration at decode time (shipped by the archive, not stored by us).

## Reproduce the catalogue round trip

The v0.2.12 archive contains the [experiment notes](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/rules_c/RESULTS.md),
[predictions](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/rules_c/PREDICTIONS.md), [raw outputs](https://github.com/sofffik/mlcodec/tree/v0.2.12/research/rules_c/results)
and [runner scripts](https://github.com/sofffik/mlcodec/tree/v0.2.12/research/rules_c/runner). Jobs 16 and 1 cover the catalogue, 4 and 5
cover ERA5 and 10 covers SDSS.

For a local check, install `python -m pip install mlcodec` with a C compiler available.
Run this example outside the source checkout alongside the uncompressed `sao` file
from the Silesia corpus (7,251,944 bytes).

```python
from pathlib import Path

import numpy as np
from mlcodec import rules

dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
data = Path("sao").read_bytes()
blob = rules.encode_records(data, dt, 28)            # 28-byte header kept as is
assert rules.decode_records(blob) == data
print(len(blob))
```
