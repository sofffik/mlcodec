# Whole-number rules in C: results (2026-12-03)

What was asked: port the whole-number front end (`mlcodec.rules`) to C, measure its speed on servers against pcodec,
zstd -19, xz -9e and OpenZL, and put more than one data set behind each claim. This file is the record: every number
with its machine and its raw file, every prediction with its outcome, every loss.

Code: `src_c/fdlr.c` (library `fdlr`), `mlcodec/_fdlr.py`, `mlcodec/rules.py`, `mlcodec/_tables.py`. Tests:
`tests/test_rules_c.py`, `tests/test_rules_damage.py`, `tests/ref_rules.py`. Jobs: `rules_job.py`, `runner/`.
Predictions, written before each run: `PREDICTIONS.md`. Raw output of every run: `results/`.

All speeds are megabytes of ORIGINAL data per second on free GitHub runners with 4 logical CPUs (the CPU model is
named per table: the runner pool is mixed, and it changes speeds by up to 2x). Every row was decoded and compared with
its input; sizes do not depend on the machine.

## 1. What changed in the method while porting

| change | why (measured) |
|---|---|
| plain form `value = n * step` takes whole numbers of either sign and gets its own step, fitted through the origin | the package refused the plain form for signed columns and reused the step of the offset fit: sao declination cost 31.0 bits a record, 25.0 after |
| compensated sums in the step search | a plain running sum over 260,000 products left the step 1.7e-13 off: a thousand float steps |
| step moved to the neighbouring double with the smallest corrections | fitted step is a few float steps from the unit the data was computed with |
| candidates from the smallest gaps over 1..8 | a table sparse on its grid (20,000 angles over 86 million units) had no rule |
| decimal grid refused for float32 unless the whole numbers stay under 2^22 | every float32 near 280 equals float32(n / 100000): real 2 m temperature cost 10.4 bits instead of 7.6 |
| decimal grid judged on the whole number; -0.0 in rate columns | -0.0 was rebuilt as +0.0 (the study's `grid()` has the same defect; a real export holds 53,505 of them) |
| **ranks** (new body 3): each value as its rank among the distinct values | shorter than the rule on 596 of 720 real ERA5 fields; needs no step; takes nan |
| **exceptions** (new body 4): nan, infinities and up to 3 % of values off the grid are listed, the rule holds for the rest | a monitoring column with 7 nan and 1 % of stray values had no rule at all |
| a "rule" whose whole numbers plus corrections are as wide as the float is refused | a fit through near-grid data with corrections of a billion float steps was accepted |
| a table column equal to an earlier one is a reference | 29 of 90 columns of a real network table are copies |
| streams over 4096 values go to the integer coder alone | it won every such stream; the other candidates took 15-25x its time |
| data on no grid is given up after one reach | a catalogue of computed positions took 0.2 s a column to refuse |

The idea that failed: looking for the catalogue's exact conversion formula (12 hour-minute-second forms): the best
hits 22.7 % of the values exactly and saves 5-17 KB of 2.2 MB. Closed.

## 2. Same bytes, same whole numbers

- The C code returns the same whole numbers as the numpy reference and as the study's own scripts (`sao2.py`,
  `era1.py`, `metrics2.py`) on synthetic data and on the real files: Silesia `sao` (4 float columns), four ERA5 fields,
  one Westermo server month (window, 8 counter and 4 float-counter columns). `tests/test_rules_c.py` passes on Windows
  (zig) and on the runner (Linux, cc).
- Streams written on Windows / Intel and on Linux / AMD are byte-identical: 8 of 8 hashes
  (`results/runA1/hashes_windows_zig.txt` against `rules_results_tests.txt`).
- Damaged streams: 5,282 + 2,400 damaged copies of every container and body kind: refused or decoded exactly, none
  returned other values. With the checksums switched off the same test fails on all four containers (the check checks).
- Where the C code deliberately differs from the study's scripts: it cuts a double at 16 decimals exactly (the study cut
  the text `%.25f`, which rounds up through nine 9s: `1e-16` gives 1 unit there, 0 here), and it refuses `-0.0` on a
  decimal grid.

## 3. Results

### 3.1 Silesia `sao` (7,251,944 bytes, 258,997 records) - AMD EPYC 7763; OpenZL on AMD EPYC 9V74

| coder | bytes | encode MB/s, 1 / 4 threads | decode MB/s, 1 / 4 threads | source |
|---|---|---|---|---|
| **ours** (`rules.encode_records`, default) | **2,138,160** | 18.7 / 44.9 | 205 / 338 | `results/runA1/rules_results_sao.txt` |
| ours, effort 0 | 2,155,972 | 25.9 / 57.7 | 226 / 412 | same |
| pcodec 1.1.0 per column, auto, level 8 | 3,866,796 | 150 / 347 | 1691 / 2457 | same |
| pcodec, auto, level 12 | 3,849,556 | 20.4 / 41.5 | 1536 / 2483 | same |
| pcodec GIVEN our step (FloatMult forced), best mode per column | 2,098,410 | 20.2 / 40.4 | 1174 / 2233 | same |
| zstd -19 | 5,000,572 | 3.7 / 3.4 | 731 | same |
| xz -9e | 4,425,664 | 2.7 | 52 | same |
| **OpenZL 0.3.0, `--profile sao`, default level** (= the published 3,516,649) | 3,513,048 | 236 | 566 | `results/runA1/rules_results_openzl.txt` |
| **OpenZL, `--profile sao --level 9`** | 2,358,130 | 29.2 | 500 | same |
| **OpenZL, trained on the file** (`zli train`, 11.5 minutes; a second training gave 2,214,809) | **2,210,365** | 66 | 485 | same and `results/runD/rules_results_openzl.txt` |

Reading: against OpenZL as it can be run today we are 3.3 % smaller than its trained result and 9.3 % smaller than
level 9 - **not 40 %**. The 40 % was against the published figure, which is OpenZL's DEFAULT level. pcodec does not find
the step by itself (3.87 MB); given our step it is 1.9 % smaller than us and decodes 6 times faster. On this file the
asset is the step search, not the coder. OpenZL's speeds are its own report (three runs each in the second job, within
3 % of each other); its tool has no thread option.

### 3.2 ERA5 (ARCO-ERA5, float32, 721 x 1440 per field)

The study's sample, hours 1000000..1000002 - AMD EPYC 9V74 (`results/runB/rules_results_era5lab.txt`); bits a value:

| variable | as stored (Blosc-lz4) | **ours** | pcodec auto 8 / 12 | pcodec FloatMult with our step | pcodec Dict | zstd -19 | xz -9e | ours vs the best pcodec form |
|---|---|---|---|---|---|---|---|---|
| 10 m wind (u) | 25.67 | **8.58** | 20.82 / 18.00 | 13.67 | 17.45 | 17.62 | 15.50 | -37 % |
| 2 m temperature | 18.15 | **7.35** | 12.39 / 10.61 | 9.50 | 16.67 | 16.27 | 14.14 | -23 % |
| sea-level pressure | 16.70 | **5.42** | 8.88 / 8.17 | 6.78 | 15.46 | 14.76 | 12.83 | -20 % |
| precipitation | 14.41 | **4.12** | 9.36 / 7.78 | 11.40 | 6.06 | 6.32 | 5.62 | -32 % (xz is the nearest: -27 %) |
| temperature, 37 levels | 17.75 | **5.36** | 10.44 / 9.15 | 7.51 | 16.82 | 16.47 | 14.29 | -29 % |

Speed there: ours 15.7-18.7 MB/s encode on 1 thread (22-29 at effort 0), 37-53 on 4; decode 248-303 on 1, 504-743 on
4. pcodec auto level 8: 152-208 encode, 1136-1797 decode on 1 thread.

Other years and variables - AMD EPYC 7763 / 9V74 (`results/runB/rules_results_era5new.txt`, `..._era5lev.txt`):

| set | fields | step rule found | stored | pcodec auto | best pcodec form per field | **ours** | vs stored | vs best pcodec |
|---|---|---|---|---|---|---|---|---|
| 23 surface variables x 12 hours, 1950-2022 | 276 | 240 of the 240 fields without nan | 16.07 | 11.68 | 8.69 | **5.58** | -65.3 % | -35.8 % |
| 6 pressure-level variables x 2 hours x 37 levels | 444 | 444 of 444 | 21.27 | 12.62 | 9.50 | **5.76** | -72.9 % | -39.4 % |

Per variable ours is smaller than the best pcodec form on all 29 variables, by 20.1 % (2 m dew point) to 72.4 % (solar
radiation at the top of the atmosphere), and smaller than the archive's storage by 54-89 %. The 36 fields with nan (sea
surface temperature, wave height, sea ice) have no rule and are coded as ranks: 38-55 % under the best pcodec form.
Ranks were the kept form on 596 of the 720 fields; the rule alone would give 0.02-0.75 bit more on most variables and
is shorter only on surface geopotential. Encode 12.6-18.0 MB/s, decode 173-306 MB/s on one thread.

### 3.3 Server monitoring

Westermo, 18 held-out servers, 35.5 M values - Intel Xeon 6975P-C (`results/runB/rules_results_westermo.txt`):

| coder | bits a value | encode MB/s, 1 / 4 | decode MB/s, 1 / 4 |
|---|---|---|---|
| **ours** (`rules.encode_table`) | **5.338** | 70.8 / 115.8 | 327 / 590 |
| pcodec per column, auto 8 / 12 | 7.837 / 7.752 | 324 / 799 | 1688 / 5726 |
| zstd -19 | 7.551 | 5.5 / 12.0 | 1304 |
| **xz -9e** | **6.120** | 3.0 | 217 |
| Parquet + zstd | 9.275 | 336 | 1301 / 3654 |

Ours is 31.9 % under pcodec (the study: 27.6 % with the audio prototype as back end) and 12.8 % under xz -9e, which
the study had not run.

Other exports, after the fixes of section 1 - AMD EPYC 7763 (`results/runD/rules_results_rates2.txt`; the first run,
before the fixes, is `results/runC/`):

| table | **ours** | pcodec auto 8 / 12 | zstd -19 | xz -9e | Parquet + zstd | ours vs pcodec | ours vs xz |
|---|---|---|---|---|---|---|---|
| TimeTrack network throughput, 41,362 x 90 | 5.918 | 6.209 / 6.059 | 7.200 | **5.849** | 9.249 | -4.7 % | **+1.2 % (xz smaller)** |
| TimeTrack compute and disk, 41,362 x 55 | 15.458 | 19.824 / 19.083 | 16.292 | **13.845** | 25.598 | -22.0 % | **+11.7 % (xz smaller)** |
| Exathlon Spark trace, 2,682 x 2,284 (decimals) | 2.129 | **2.020** / 1.992 | 2.400 | 1.996 | 4.920 | **+5.4 % (pcodec smaller)** | +6.7 % |

Reading: the shared-window rate model that carries the Westermo result applies to no column outside Westermo. On
TimeTrack the values are whole numbers over 900 with gaps and strays; the general rule with listed exceptions brings
us level with pcodec, whose own FloatMult search finds such a unit. xz -9e is the smallest on both TimeTrack tables.

### 3.4 More tables of the `sao` kind - AMD EPYC 9V45 (`results/runC/rules_results_tables.txt`)

Six other catalogues in the same binary format from the Telescope Data Center, and SAO from that server as a control.

| catalogue | records | rule on RA / Dec | **ours** | pcodec auto 8 / 12 | pcodec given our step | xz -9e | ours vs pcodec 12 |
|---|---|---|---|---|---|---|---|
| SAO (big-endian control) | 258,997 | yes | 2,138,160 (29.5 %) | 3,866,796 / 3,849,556 | 2,098,409 | 4,401,056 | -44.5 % |
| SKY2000 | 299,167 | yes | 3,863,085 (34.0 %) | 5,731,239 / 5,704,389 | 3,857,663 | 7,062,004 | **-32.3 %** |
| BSC5 | 9,110 | yes | 79,396 (27.2 %) | 116,154 / 115,890 | 79,691 | 185,220 | **-31.5 %** |
| IRAS | 245,889 | yes | 1,803,278 (24.4 %) | 1,923,835 / 1,835,670 | 1,798,074 | 4,019,992 | -1.8 % (pcodec finds it too) |
| Hipparcos | 118,218 | **no** | 2,720,360 (60.6 %) | 2,839,340 / 2,751,376 | 2,630,637 | 3,327,140 | -1.1 % |
| PPM | 378,910 | **no** | 7,605,363 (71.7 %) | 7,546,644 / 7,524,245 | 7,523,690 | 8,448,512 | **+1.1 % (pcodec smaller)** |
| Hipparcos Input Catalogue | 118,209 | **no** | 2,560,973 (77.4 %) | 2,505,591 / 2,496,407 | 2,496,247 | 2,847,724 | **+2.6 % (pcodec smaller)** |

OpenZL itself on the two other catalogues with the 28-byte record, rewritten into the little-endian layout its `sao`
profile reads (the rewrite of SAO gives the Silesia file byte for byte) - AMD EPYC 9V74 (`results/runD/rules_results_openzl.txt`):

| catalogue | ours | pcodec auto 12 | OpenZL default | OpenZL level 9 | OpenZL trained on sao | OpenZL trained on the file |
|---|---|---|---|---|---|---|
| PPM | 7,605,363 | 7,524,245 | 7,690,981 | 8,135,946 | 7,935,000 | **7,495,015** (training 317 s) |
| Hipparcos Input Catalogue | 2,560,973 | 2,496,407 | 2,548,832 | 2,631,657 | 2,651,191 | **2,495,205** (training 82 s) |

Where there are no whole numbers to recover, all three land within 3 % of each other and OpenZL trained is the
smallest; its level 9 is WORSE than its default there, and a compressor trained on sao does not carry over.

The `sao` win repeats on SKY2000 and BSC5 only. PPM holds positions that are on no grid at all (measured on its first
100,000 records: the distance to the nearest grid point is uniform, median 0.25 of a unit, at the sao unit and at a
tenth and a hundredth of it; the proper motions have 99,960 distinct values in 100,000): there is nothing to recover.
Hipparcos and the Input Catalogue were not examined beyond the detector's answer. All six tables come from one
converter. Speed where a rule is found: 32-50 MB/s encode, 328-440 MB/s decode on one thread (EPYC 9V45). That run's
encode speed on the three tables without a rule, 3-10 MB/s, was a defect (forty doublings before giving up); after the
fix, on a slower machine (EPYC 7763, `results/runD/rules_results_tables.txt`): PPM 10.4, Hipparcos 19.2, Input Catalogue
14.1 MB/s, with SAO at 25.8 on the same machine.

NCEP/NCAR reanalysis (float32 unpacked from packed integers by another producer; one year, 1460 x 73 x 144):

| file | netCDF-4 deflate file | **ours**, one rule per time step | ours, one rule for the year | pcodec auto 8 | xz -9e | ours vs pcodec |
|---|---|---|---|---|---|---|
| air.sig995.2023 | 22,084,338 | **10,077,033** | 10,938,918 | 12,548,166 | 13,010,000 | -19.7 % |
| air.sig995.2022 | 22,041,061 | **10,019,913** | 10,882,918 | 12,509,395 | 12,996,324 | -19.9 % |
| slp.2023 | 19,363,980 | 9,277,158 | **8,588,888** | 9,604,425 | 12,760,584 | -10.6 % |

### 3.5 `sao`: where the bits go, and what was found about the cause (local; sizes do not depend on the machine)

Bits a record (258,997 records), ours | pcodec level 12 on the same whole numbers | order-0 entropy
(`research/sao_budget/budget.py`):

| stream | ours | pcodec 12 | order-0 |
|---|---|---|---|
| RA, differences of the whole numbers | 14.270 | 13.906 | 13.716 |
| RA rounding correction | 2.403 | 2.473 | 2.468 |
| Dec whole numbers (block minimum of 1024 taken out) | 21.815 | 21.781 | (uniform in a zone: 21.78) |
| Dec rounding correction | 2.467 | | |
| pm RA / pm Dec whole numbers | 7.494 / 7.468 | 7.125 / 6.995 | 7.093 / 6.967 |
| pm corrections | 0.196 / 0.083 | | |
| magnitude / spectral type | 4.898 / 4.063 | | |

- The file IS sorted (RA ascending in 78 runs = declination zones, 99.97 % of steps) and that order is already used.
  The whole numbers cost 36.76 bits a record against 37.07 for the pair as an unordered SET: there is nothing left
  in the ordering.
- pcodec's 1.9 % lead once it is given our step sits in three streams (RA gaps, pm RA, pm Dec), where our integer
  coder is 0.36-0.47 bit above order-0. That is the integer coder (`fdli`, owned by the ints-speed session; the
  streams were handed over as a test case).
- The 4.87 bits of rounding corrections behave as Gaussian noise of sigma about 1.34 float steps, independent of the
  hour, minute, second, magnitude and neighbours. 192 formula variants for the conversion (degree / radian / hour
  orders, single precision steps) reproduce at most 20.7 % exactly; degree <-> radian round trips at most 20.2 %.
  The cause of the noise was NOT found.
- Size work done: block-minimum coding of whole numbers (`kind 2`) 2,138,160 -> 2,119,749; keeping the undivided
  magnitude when it is shorter -> **2,112,620** (S1 predicted 2,114,000-2,120,000: held). pcodec given our step:
  2,098,410 (0.7 % under ours). OpenZL trained on the file: 2,210,198-2,214,809 (three trainings).

### 3.6 Catalogues on no grid: the published whole numbers through the inverse transform (runs T, T2)

The three catalogues that had "no rule" (3.4) hold a coordinate TRANSFORM of published whole numbers. Recovering
those numbers and storing only the residual against the forward transform gives (exact round trip, prototype in
numpy, one thread; `research/catxf/`, `results/runT2/result-12/catxf_results.txt`, Xeon 6973P-C):

| catalogue | transform found | **ours** | bits a record | ours before | pcodec 12 | OpenZL trained on the file | vs best other |
|---|---|---|---|---|---|---|---|
| PPM (378,910) | WCSTools fk425 back to J2000; grid 0.001 s, 0.01", 0.0001 s/yr, 0.001"/yr | **4,252,909** | 89.79 | 7,605,363 | 7,524,245 | 7,495,015 | **-43.3 %** |
| Hipparcos Input Catalogue (118,209) | the same fk425; pm RA in 0.001"/yr | **1,479,386** | 100.12 | 2,560,973 | 2,496,407 | 2,495,205 | **-40.7 %** |
| Hipparcos (118,218, 38-byte records) | epoch J1991.25 -> J2000 with the stored rates; 1e-8 degree, pm RA x cos Dec in 0.01 mas/yr | **1,934,224** | 130.89 | 2,720,302 | 2,751,376 | not run (its sao profile reads 28-byte records) | **-29.7 %** |

Speed (prototype, numpy): PPM 7.3-10.2 MB/s encode, 36-58 MB/s decode; Input Catalogue 7.9 / 42.5; Hipparcos
40.5 / 172. Where the bits go: PPM whole numbers 49.8, position residuals 27.8 (median 1,256 and 3,697 float steps:
our fk425/fk524 is not the arithmetic that wrote the file, so the last 1e-12 radian stays unexplained), pm residuals
2.8, other columns 9.4. Hipparcos: residuals only 3.7 bits (all within 3 float steps), other columns 43.5 bits, of which
the four magnitudes of each star 37.9, star number 0.4, spectral type 5.2 (run O, `results/runO/result-12/`). PROTOTYPE LIMIT: the forward transform uses the machine's sin / cos / atan2, so a stream decodes
on the machine that wrote it; a format needs its own trigonometry (or the residual taken against a fixed-point
transform). The first run found the Input Catalogue at -9.7 % only: its pm RA unit is 0.001"/yr, not 0.0001 s/yr, and
with wrong whole numbers the fitted correction failed (residual median 1.4e8 steps). Found by a unit search, not guessed.

### 3.7 Calibrated survey images back to whole counts (run H, AMD EPYC 9V45, `results/runH/rules_results_calib.txt`)

`rules.encode_calibrated` (C: `fdlr_cal_fwd` / `fdlr_cal_inv`). The calibration is not stored (the archives ship it);
the CRC refuses a wrong calibration. One thread.

| data | **ours** bits a pixel | ours bytes | as archived | gzip -9 | bzip2 -9 | xz -9e | pcodec on floats | RICE_1 on our counts | JPEG-XL e7 on our counts | pcodec on our counts |
|---|---|---|---|---|---|---|---|---|---|---|
| SDSS, 11 frames, 7 runs, g r i z (33.5 Mpx) | **4.640** (4.859 with the calibration) | 19,455,393 | 37,401,324 (bzip2 FITS) | 53,314,080 | 36,150,043 | 35,875,852 | 43,816,251 | 23,231,003 | 20,557,656 | 19,939,665 |
| GALEX intensity, 5 tile bands (73.7 Mpx) | **1.058** | 9,750,906 | 62,970,154 (gzip) | 62,498,649 | 33,220,515 | 34,528,736 | 61,308,962 | 13,507,200 | 9,354,912 | 12,588,161 |
| GALEX count maps (general coder) | **1.073** | 9,885,061 | 18,464,967 | | | 10,762,060 | 13,052,310 | | | |
| GALEX exposure maps (general coder) | **1.022** | 9,417,570 | 40,900,725 | | | 19,029,128 | 17,260,970 | | | |
| HST ACS flt, calibration not at hand (control) | 24.778 | 25,981,296 | | 29,592,432 | | | 25,602,439 | | | |

Speeds (MB/s of float32 image, one thread): SDSS ours 263 encode / 844 decode, pcodec 245 / 3024, xz 2.5 / 134,
JPEG-XL e7 7.9 / 136; GALEX ours 317 / 726, JPEG-XL 75 / 190. 0 pixels left over on all 11 SDSS frames (3 never seen
before) and on all 5 GALEX tile bands; GALEX counts equal the archive's own count map on every pixel with exposure.
Losses: JPEG-XL on our counts is 4.1 % smaller on GALEX (we are 5.4 % under it on SDSS); pcodec on our counts is
2.5 % larger on SDSS. The gain is the recovery; the coder after it is level with the good ones.

### 3.8 Second row: channel-graph coder for multichannel recordings (runs F and C1-C3 on AMD EPYC 7763, F2 on AMD EPYC 9V74: speeds of the two runs are not comparable)

Bits a sample (int16). chg = 8 own taps + 4 neighbours; `CHG3` (run F2, `results/runF2/result-9/chg_results.txt`) codes
a channel as ranks in its own list of distinct values when it uses under 80 % of its value range, and ends with a
32-bit sample check. Real-time factor = recording time / coding time.

| recording | **chg F2** | chg run F | FLAC 12 | TTA | WavPack -hh | mtscomp | zstd -19 | xz -9e | chg F2 vs best other | real time, 4 threads (enc / dec) |
|---|---|---|---|---|---|---|---|---|---|---|
| Allen spike band 1 (384 ch, 30 kHz, 10 s) | **7.169** | 8.406 | 8.505 | 8.486 | 8.455 | 9.254 | 9.375 | | -15.2 % | 1.45 / 1.79 |
| Allen spike band 2 | **5.848** | 8.051 | 8.135 | 8.140 | 8.082 | 7.683 | 7.314 | | -20.0 % | 1.61 / 1.96 |
| Allen spike band 3 | **4.370** | 7.295 | 6.208 | 7.602 | 6.627 | 5.427 | 5.250 | | -16.8 % | 1.74 / 2.17 |
| Allen LFP band (2.5 kHz, 60 s) | **3.997** | 8.748 | 9.860 | 9.453 | 9.253 | 7.139 | 7.862 | 7.010 | -43.0 % | 20.9 / 26.2 |
| EEG CHB-MIT (23 ch, 1 h), 1 group | **5.727** | 5.715 | 6.888 | 6.550 | 6.503 | 9.439 | 10.048 | 8.698 | -11.9 % | 1502 / 1515 (1 thread) |
| EEG Motor Movement (64 ch), 1 group | **4.813** | 4.730 | 6.603 | 6.331 | 6.302 | 8.992 | 8.514 | 7.622 | -23.6 % | 933 / 1033 (1 thread) |

How the Neuropixels loss of run F was found (each step a prediction, `PREDICTIONS.md` C1-C3): the "12 x level" idea
from a 0.1 s sample was wrong for 2 of 3 recordings (C1 failed); there are no exact repeats (C2 failed); but the samples
have LOWER order-0 entropy than their differences (white in time) and sit on 136-505 distinct values a channel, so a
predictor spreads them over every integer. Ranks per channel fix it (C3), now inside chg.c (F2). One thread is not real
time at 384 x 30 kHz (0.59-0.69x encode). The neighbour graph adds 0.8 % (spike band) to 8 % (LFP) and 18 % (Motor Movement EEG).

### 3.9 Second row: depth-camera coder "same as neighbour" (run G, AMD EPYC 7763, `results/runG/result-11/depth_results.txt`)

`research/depthpwc/pwc.c` (written by OpenCode from a spec; same bytes as the numba prototype on 12 real frames).
120 frames of 1280 x 720 a clip; bits a pixel; JPEG-XL effort 9 on the first 24 frames only (too slow for more).

| clip (Intel RealSense samples) | **ours**, groups of 8 | JPEG-XL e7 | JPEG-XL e9 (24 fr) | PNG 16 | zstd -19 | ours enc / dec Mpx/s (1 thread) |
|---|---|---|---|---|---|---|
| stairs (the study's clip) | **1.488** | 1.678 | 1.544 | 3.098 | 2.770 | 19.2 / 23.3 |
| outdoors | 1.033 | 0.978 | **0.895** | 2.692 | 1.886 | 18.9 / 23.4 |
| depth under water | 1.358 | 1.330 | **1.207** | 2.494 | 2.525 | 18.6 / 24.0 |
| D435i walk around | 1.589 | 1.310 | **1.225** | 3.353 | 2.984 | 17.2 / 19.9 |
| D435i walking | 1.518 | 1.266 | **1.184** | 4.006 | 2.898 | 18.0 / 20.7 |

The depth coder wins on its own clip only (-3.6 % against JPEG-XL e9, -11 % against e7) and loses on the four others
(+12 to +30 % against e9). It is 8-12x faster than JPEG-XL e7 to encode and level to decode (4 threads: 22-28 / 42-50
Mpx/s). It stays a one-clip result. Cause not found: temporal repeats are rare on every clip (6-17 % of valid pixels,
the winning clip 10 %), and no repeat statistic orders the clips by our loss (run G2).

## 4. Predictions and their outcomes

| run | prediction | outcome |
|---|---|---|
| baseline | the package as it was gives 2.15-2.35 MB on sao | **failed**: 2,378,704. Cause: the plain form was refused for signed columns and used the offset fit's step (measured: declination 31.0 -> 25.9 bits with its own step) |
| pcodec check | pcodec FloatMult with our step: 18-21 / 27-29 bits on sao RA / Dec | **failed**: 16.39 / 24.96, level with ours. pcodec's coder is as good as ours on these streams |
| pcodec check | pcodec Dict 8.3-9.5 bits on 2 m temperature | **failed**: 16.67. Cause measured: its dictionary is not ordered by value (the same coder on value-ordered ranks gives 7.75). This is where the rank transform came from |
| rank check | ranks + dictionary within 0.2 bit of the rule on 4 ERA5 fields | held for wind; better than predicted on the other three (0.27-0.51 bit under the rule) |
| A | tests pass on Linux; 8 hashes equal Windows | held |
| A | sao speeds 8-14 / 55-95 MB/s | **failed, in our favour**: 18.7 / 205. Cause: the runner is about twice as fast as the laptop was while it ran other jobs; pcodec moved by the same factor (predicted 60-100 / 600-1100, measured 150 / 1691) |
| A | ERA5 sample within 0.1 bit of hour 1000000; temperature levels 5.6-6.4 | held for 3 of 4 (precipitation 4.12 against 3.79: another hour's weather); levels 5.36, better |
| A | Westermo: ours 5.20-5.45, pcodec 7.6-8.0, zstd 7.3-7.7, Parquet 9.1-9.6, xz 6.6-7.4 | held, except xz: 6.12 - a stronger competitor than expected |
| A | OpenZL trained 3.45-3.60 MB | **failed by 1.3 MB**: 2,210,365. Cause: the published figure is the default level, not a trained one; the summary's "OpenZL trained 3,516,649" was a mislabel |
| B | rule found on 95 % of fields without nan; ours under stored by 55-80 % on 20 of 23; under the best pcodec form on 20 of 23 | held: 100 %; 20 of 23 in the band (3 outside, one of them better); 23 of 23 |
| B | ranks kept on 80 % of fields | held: 596 of 720 (77 % of surface fields, 86 % of level fields) |
| C | plain rule on RA / Dec in 5 of 6 catalogues; 25 % over pcodec on 5 of 6 | **failed**: 3 of 6 and 2 of 6. Cause: three of the catalogues hold computed positions on no grid (measured for PPM) |
| C | SAO from the server gives the Silesia result | held: 2,138,160 |
| C | reanalysis files 10-40 % under pcodec | held: 10.6-19.9 % |
| D | TimeTrack network 5-30 % under pcodec | **failed**: 33.5 % BIGGER; and the Exathlon stream did not decode. Causes: nan and stray values in every column, -0.0 (section 1); fixed, rerun as D2 |
| D2 | TimeTrack network within 5 % of pcodec; compute 15-25 % under; xz ahead by 3-15 %; Exathlon exact, within 5 % of pcodec | held for the first three (-4.7 %, -22.0 %, xz ahead by 1.2 % and 11.7 %); Exathlon exact but 5.4 % behind pcodec |
| E | rewritten SAO equals Silesia sao; OpenZL, pcodec and ours within 5 % on PPM; a compressor trained on sao no better than level 9 on PPM | held; held (OpenZL trained 1.5 % under ours on PPM, 2.6 % on the Input Catalogue); failed as worded: trained-on-sao beats level 9 by 2.5 %, but level 9 is itself 5.8 % worse than the default there |
| S1 | block minima on Dec: 2,114,000-2,120,000 | held: 2,119,749; with the undivided magnitude 2,112,620 |
| T1 | 90 % of PPM RA within 0.02 of the grid after fk425 | held in substance (median 0.020 / 0.016, pm on the grid), failed as worded (51 % / 66 %): fk425 is not the exact inverse |
| T2 | PPM 90-100 bits a record, 35-43 % smaller | held: 89.79 bits, -44.1 % on today, -43.3 % on OpenZL trained |
| T3 | the Input Catalogue aligns under fk425; Hipparcos under an epoch shift | held for both; the coder failed on the Input Catalogue (-9.7 %) until its pm RA unit was found (run T2) |
| T4 | Hipparcos 100-130 bits, 30-45 % smaller, residual median at most 4 steps | alignment and residuals held (median 1 step); size **failed narrowly**: 130.89 bits, -28.9 %. Cause measured: the record holds FOUR magnitudes (37.9 bits); I had counted one (predicted about 15 for the other columns) |
| T5 | Input Catalogue 95-115 bits once pm RA is on a grid | held: 100.12 bits, -42.2 % |
| T6 | PPM unchanged | held: 4,252,909 (+1 byte: the model byte) |
| H1-H5 | SDSS 0.1 % left over at most, 4.2-5.0 bits, 60-68 % under gzip; GALEX reproduced, 0.5-1.6 bits; HST no rule | held: 0 left over everywhere; SDSS 4.64 bits (-63.5 % on gzip, -48.0 % on the archive's bzip2); GALEX 1.06 bits (-84.5 % on the archive); HST no rule |
| H6 | 60-150 MB/s encode, 200-400 decode | **failed, in our favour**: 263-317 / 726-844 |
| F1 | Allen spike band 2.0-3.5 bits, 25-45 % under FLAC | **failed**: 7.3-8.4 bits, -1 % to +17 %. Cause: the 12 x level reduction was refused on 10 s (the offset moves) |
| F2 | 2-4x real time on 4 threads | **failed**: 1.07-1.09x encode, 1.2-1.3x decode |
| F3 | the graph gains 2-6 % (spike), 10-30 % (LFP) | **failed**: 0.6-0.8 % and 3.9 % (15 % on Motor Movement EEG) |
| F4 | EEG 15-22 % / 8-20 % under FLAC | held (with one group): 17.0 % and 28.4 % |
| F5 | 5 % under the best of FLAC / TTA / WavPack on 5 of 6 | **failed**: 3 of 6 (LFP, both EEG); and general compressors beat it on 3 Neuropixels recordings |
| G1 | stairs 1.47-1.52 bits, 10-14 % under JPEG-XL e9 | bits held (1.488); gain **failed**: 3.6 % |
| G2 | 5 % under JPEG-XL e9 on 2 of the other 4 | **failed**: 0 of 4 (+12 to +30 %) |
| G3 | 25-45 Mpx/s encode, 20-35 decode, about 3x on 4 threads | **failed** low: 17-19.6 / 19.8-24.2, 1.2-1.4x encode and 2x decode on 4 threads |

## 5. Losses and open points, in one place

- Decode speed: 5-10 times slower than pcodec everywhere (205 against 1691 MB/s on sao). On ERA5 the time is in the
  integer coder (`fdli`, 74-80 %); on sao 54 % was in the front end (measured by the ints-speed session); first
  front-end fixes in run S2.
- Our coder is level with pcodec once pcodec is told the step: the contribution on tables is the step search.
- OpenZL trained is within 3.3 % of us on sao and decodes twice as fast.
- xz -9e is smaller than us on both TimeTrack tables and within 13 % on Westermo.
- The `sao` result repeats on 2 of 6 other catalogues; the other 3 hold transformed published numbers, recovered at
  -29.7 to -43.3 % (3.6), but that coder is a prototype whose trigonometry is the machine's. All come from one converter.
- The cause of the sao rounding noise (4.87 bits a record) is not found.
- Second row: the depth coder loses on 4 of 5 clips (cause not found). The channel-graph coder now wins on all 6
  recordings, but on one machine type only and with 4 threads needed for real time.
- The rate model (shared window, float counter) has one data set behind it.
- Not done: a streaming form; a C container (the containers and the thread pools are Python around C kernels).
