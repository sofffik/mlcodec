# Predictions, written before each run

Rule of this folder: a run is dispatched only after its expected outcome and the decision it changes are written here.
Each block is closed later with the measured outcome; a failed prediction gets its cause measured (POSTMORTEMS in
RESULTS.md).

## Run A: tests, sao, the study's ERA5 sample, Westermo, OpenZL - free 4-CPU runner (written 2026-12-03 13:12, laptop clock)

Sizes of our streams and of pcodec are already known from the laptop (they do not depend on the machine); what the
run adds is speed, the three competitors' sizes on the same bytes, and a second machine and compiler.

| job | prediction | decision it changes |
|---|---|---|
| tests | all four test files pass with the runner's compiler; the 8 stream hashes equal the Windows / zig ones | if a hash differs: find the operation before saying "same bytes on every machine" |
| sao | ours 2,138,160 bytes (known). Encode 8-14 MB/s on 1 thread, 20-35 on 4; decode 55-95 MB/s, 1.5-2x that on 4 threads (line changed before dispatch: fields were decoded one after another when it was first written; they now go to a thread pool, and the two float64 columns hold most of the work) | decode under a tenth of pcodec's is reported as a loss; the debt is the integer coder, not the front end |
| sao, competitors | pcodec auto 3.87 MB (level 12: 3.85), pcodec GIVEN our step 2,098,409 (1.9 % under ours); zstd -19 5.00 MB; xz -9e 4,425,664. pcodec level 8: 60-100 MB/s encode, 600-1100 decode; zstd -19 about 2 / 500; xz -9e 1.5-2 / 25-40 | - |
| ERA5, study sample | 3 hours within 0.1 bit of hour 1000000 (8.57 / 7.34 / 5.42 / 3.79). Ours 10-18 MB/s encode on 1 thread, about 3.3x on 4 (fields in parallel); decode 110-200 MB/s, 350-600 on 4. pcodec auto 80-150 encode, 800-1500 decode. Temperature on 37 levels: 5.6-6.4 bits a value | - |
| Westermo, 18 held-out servers | ours 5.20-5.45 bits a value (study: 5.67 with the audio prototype as back end); pcodec auto 7.6-8.0; zstd -19 as one stream 7.3-7.7; Parquet + zstd 9.1-9.6; xz -9e 6.6-7.4 (never measured before). Ours 25-45 MB/s encode, 70-130 decode on 1 thread | ours at least 20 % under pcodec: the rate-recovery claim stands on held-out servers with the package's own coder |
| OpenZL | builds on the runner with `make zli` (70 %); has a `sao` profile (80 %); trained on the file: 3.45-3.60 MB (published 3,516,649); 100-400 MB/s compress, 600-1500 decompress | measured size and speed replace the published figure in the table |

## Run B: ERA5 of other years and variables (written 2026-12-03 13:16, laptop clock; jobs era5new, era5lev)

Data: 23 surface variables x 12 hours spread over 1950-2022 (276 fields of 721 x 1440), 6 pressure-level variables x 2
hours (1950, 2022) x 37 levels (444 fields). Every chunk URL was checked to exist before the run (47 of 47; hour 300000,
absent in the study, answers 404 as a control). The study measured 7 variables at hours of 1979 and 2014 only.

| # | prediction | decision it changes |
|---|---|---|
| B1 | the step rule is found on at least 95 % of the fields that hold no nan; fields with nan (sea surface temperature, wave height, possibly sea ice) get no rule and are coded as ranks | under 95 %: find why (a defect of the search, or another packing) before any "every field" sentence |
| B2 | ranks are the kept form on at least 80 % of all fields | - |
| B3 | against the archive's own storage (Blosc-lz4): 55-80 % smaller on at least 20 of the 23 surface variables, never larger | - |
| B4 | against the best of four pcodec forms per field (auto level 8 and 12, Dict, FloatMult given our step): smaller on at least 20 of 23 surface variables, by 15-35 % in the median. Expected exceptions: masks and covers that are mostly exact 0 or 1 (land-sea mask, sea ice, cloud cover) | more than 3 variables lost: the ERA5 sentence names its variables instead of saying "ERA5" |
| B5 | the study's variables at other years stay within 15 % of the January-2014 figures under today's coder: 2 m temperature 6.3-8.4 bits, 10 m wind 7.3-9.8, sea-level pressure 4.6-6.2; precipitation 2.5-5.5 (depends on the weather of the hour) | - |
| B6 | pressure levels: temperature 5.6-6.4, geopotential 3.9-4.7, specific humidity 6.0-7.4 bits; 15-40 % under the best pcodec form | - |

## Run C: more public float tables (written 2026-12-03 13:21, laptop clock; job tables)

Data, downloaded on the runner: six other catalogues in the binary format Silesia `sao` is written in, from the
Telescope Data Center (PPM 378,910 stars; IRAS 245,889 sources, no proper motions; BSC5 9,110 stars, little-endian;
SKY2000 299,167; Hipparcos 118,218; Hipparcos Input Catalogue 118,209), the SAO file from the same server as a
control, and three NCEP/NCAR reanalysis files (float32 that was unpacked from packed integers by another producer than
ERA5). URLs and header fields were read before the run (headers by range request; sizes equal 28 + stars x record).
Caveat known in advance: all six catalogues were written by one converter; they are six tables, one producer.

| # | prediction | decision it changes |
|---|---|---|
| C1 | the plain rule (whole number x unit) is found on right ascension and declination in at least 5 of the 6 catalogues. The doubtful one is Hipparcos: its positions are given to 1e-8 degree, so the whole numbers need about 36 bits and 118,000 stars are very sparse on that grid | a catalogue with no rule gets its cause measured (sparse grid, or values that are not whole numbers) |
| C2 | SAO from this server gives exactly the Silesia result (2,138,160 bytes) if it is the same file up to byte order; this was not checked beforehand | - |
| C3 | ours is 27-36 % of the raw file on PPM, SKY2000, the Input Catalogue and IRAS (sao: 29.5 %), under 45 % on BSC5; smaller than pcodec auto by 25 % or more on at least 5 of 6, smaller than xz -9e on 6 of 6 | fewer than 3 catalogues with 25 % over pcodec: the `sao` result stays a one-file result |
| C4 | pcodec GIVEN our step stays within 3 % of ours either way on every catalogue where the rule is found (as on sao: 1.9 % smaller) | - |
| C5 | reanalysis files: a rule or ranks is found; 30-60 % smaller than the netCDF deflate file, 10-40 % smaller than pcodec auto | - |

## Run D: monitoring exports from other tool chains (written 2026-12-03 13:21; job rates2)

TimeTrack (Zenodo 15442251: 7 OpenShift nodes, 45 s, 30 days, "collected using Prometheus"): the first rows read by
range request are whole numbers over 900 (4.26, 16.19222222222222 = 14573 / 900) and over 15 for disk throughput:
rates over a FIXED window, not over a per-row window in milliseconds. Exathlon (one Spark trace, 1 s): values rounded
to 0.1, so nothing is hidden there; it is the control, like the Alibaba set of the study.

| # | prediction | decision it changes |
|---|---|---|
| D1 | TimeTrack: the shared-window model of the Westermo set does NOT apply (no column becomes "counter increase per window"); the columns are taken by the general step rule (unit about 1/900, 1/15) or the decimal grid | if the window model is needed again elsewhere it stays; if it never applies outside Westermo that is said in the summary |
| D2 | TimeTrack network throughput: 5-30 % smaller than pcodec auto (60 % that it is 10 % or more): pcodec's own search may find a unit like 1/900 in float64 where it failed on radians | under 10 %: "rate recovery" is a one-exporter result; the general rule is what transfers |
| D3 | Exathlon: within 5 % of pcodec either way (decimal data, nothing to recover) | - |
| D4 | xz -9e is the closest general compressor on all three tables (as on the Westermo sample: within 15 % of ours) | - |

## Run D2: the monitoring exports again, after the fixes that run D called for (written 2026-12-03 13:54; job rates2)

Run D failed its prediction (TimeTrack network: 33.5 % BIGGER than pcodec) and one stream did not decode (Exathlon).
Causes measured on samples (RESULTS.md): every TimeTrack column has 7-23 nan and 0.4-1.3 % of values off its 1/900
grid; -0.0 in rate columns. On a 6 MB sample of the network table the fixed coder gives 6.30 bits a value, pcodec 6.33.

| # | prediction | decision it changes |
|---|---|---|
| D2.1 | TimeTrack network, whole table: within 5 % of pcodec auto either way (a tie, not a win); most columns coded as "rule with listed exceptions" or ranks | a tie means: on this export the rate recovery adds nothing over pcodec's own FloatMult search |
| D2.2 | TimeTrack compute and disk: 15-25 % under pcodec auto (run D: 17 %); xz -9e still ahead of ours on both TimeTrack tables, by 3-15 % | xz ahead on a table: said in the summary as a loss |
| D2.3 | Exathlon decodes exactly; within 5 % of pcodec either way | - |

## Run E: OpenZL itself on two more catalogues, timings repeated (written 2026-12-03 13:54; job openzl)

Run A1 measured OpenZL 0.3.0 on sao: 3,513,048 bytes with its sao profile at the default level (the published
figure), 2,358,130 at level 9, 2,210,365 after its own training on the file (11.5 minutes) - against our 2,138,160.
The prediction "3.45-3.60 MB trained" was wrong by 1.3 MB: the published figure is the DEFAULT level, not a trained one.
PPM and the Hipparcos Input Catalogue have the same 28-byte record and are rewritten on the runner into the
little-endian layout that profile reads (SAO too, as a check that the rewrite gives the Silesia bytes).

| # | prediction | decision it changes |
|---|---|---|
| E1 | the rewritten SAO file equals Silesia sao byte for byte | if not: the catalogue rows are a different rendering of the data, said so |
| E2 | PPM and the Input Catalogue hold no whole numbers (measured for PPM: positions are on no grid), so OpenZL, pcodec and ours land within 5 % of each other there: OpenZL level 9 and trained at 68-76 % of raw on PPM (ours 71.7 %, pcodec 70.9 %) | - |
| E3 | a compressor trained on sao, used on PPM, is no better than level 9 untrained | - |

## Run F: the channel-graph coder on public recordings (written 2026-12-03 14:00; job chgraph, research/chgraph/)

Recordings fetched on the runner: the spike band of one probe in three sessions of the Allen Institute's Visual Coding
Neuropixels data (384 channels, 30 kHz, 10 s each, 30 minutes into the recording), the LFP band of the first (2.5 kHz,
60 s), two PhysioNet EEG files (CHB-MIT, 23 channels; Motor Movement, 64 channels). The listing, a 0.1 s range request
and one EDF file were read beforehand to check the fetch code. The study's own sample (cortexlab) is no longer online.
Seen in the 0.1 s sample before the run: every Allen channel is 12 x level + a constant (a 10-bit converter stretched
to int16 by the recording program); chg now divides that out per channel. On that sample: chg 4.89 bits a sample,
xz -9e 4.91, FLAC 6.28 (3000 samples only: the predictor has barely adapted).

| # | prediction | decision it changes |
|---|---|---|
| F1 | Allen spike band: chg 2.0-3.5 bits a sample; 25-45 % under FLAC, 40-60 % under mtscomp; xz -9e within 30 % of chg (it sees the few distinct values) | - |
| F2 | real-time factor (AVX2 build): 2-4x encode and 2-4.5x decode on 4 threads; 0.6-1.2x on one thread | under 1x on 4 threads: not usable live, said so |
| F3 | the neighbour graph (4 neighbours against none): 2-6 % on the spike band, 10-30 % on the LFP band | under 2 % everywhere: the graph is dropped from the description, the level reduction carries the result |
| F4 | EEG: CHB-MIT 15-22 % under FLAC (study: 19.1 %), Motor Movement 8-20 % | - |
| F5 | chg is at least 5 % under the best of FLAC, TTA and WavPack on at least 5 of the 6 recordings | fewer than 3: the channel-graph coder stays a lab note |

## Run H: calibrated survey images back to whole counts (written 2026-12-03 14:19; job calib) - added to the task on request

The study reversed the calibration of SDSS frames in Python: 5.03 bits a pixel against gzip 12.76 on one frame (and,
in its archive, 7 more frames with 0-1 pixels left over). Now in C (`fdlr_cal_fwd`, `rules.encode_calibrated`). Seen
before the run, on one SDSS frame and one GALEX tile fetched for development: SDSS r-3918-3-213 4.393 bits a pixel,
the same counts as the study on every pixel; GALEX intensity = float32(counts / exposure) on every pixel of one tile.
Data on the runner: 11 SDSS frames (7 runs, bands g r i z; 3 of them never looked at), 5 GALEX tile bands (2 deep MIS
tiles, near and far UV; 2 all-sky tiles), 1 HST frame whose calibration is not at hand (control). URLs checked by HEAD.

| # | prediction | decision it changes |
|---|---|---|
| H1 | SDSS: at most 0.1 % of the pixels left over on each of the 11 frames, the 3 new ones included | a frame that is not reproduced: the forward model is not general, said so |
| H2 | SDSS: 4.2-5.0 bits a pixel (+0.2 for the calibration); 60-68 % under gzip -9, 40-50 % under bzip2 (what the archive really uses); pcodec and JPEG-XL on OUR counts within 5 % of ours either way | - |
| H3 | GALEX: every intensity map reproduced to 99.9 %; 0.5-1.6 bits a pixel; 75-92 % under the archive's gzip | under 99 % on a tile: the form is not the pipeline's, said so |
| H4 | GALEX count and exposure maps through the general coder: 35-55 % and 60-85 % under the archive's gzip | - |
| H5 | HST calibrated frame without its calibration: no rule; ours no better than pcodec | - |
| H6 | speed, one thread: 60-150 MB/s encode, 200-400 MB/s decode | - |

## Run G: the "same as neighbour" depth-camera coder in C on more RealSense clips (written 2026-12-03 14:23; job depth, research/depthpwc/)

The C kernel (`pwc.c`, written by the OpenCode helper from a written spec; read, built and run here) writes the same
bytes as the study's numba prototype on 12 real RealSense frames and decodes them exactly. Clips fetched on the runner:
Intel's four public sample recordings (stairs - the study's clip -, outdoors, depth under water, and the bags of the
D435i sample), up to 120 frames each; JPEG-XL effort 9 on the first 24 frames only. URLs checked by HEAD. The bag
reader is the study's own (`rosbags`), not run today before the job.

| # | prediction | decision it changes |
|---|---|---|
| G1 | stairs: 1.47-1.52 bits a pixel with groups of 8 frames (study: 1.486 with statistics kept over 146 frames, 1.493 reset every frame), 10-14 % under JPEG-XL effort 9 | - |
| G2 | the other clips: at least 5 % under JPEG-XL effort 9 on 2 of the 3 or 4; a loss is likely where the scene is not made of flat steps (under water) | fewer than 2: the depth coder stays a one-clip result |
| G3 | speed: 25-45 megapixels a second encode and 20-35 decode on one thread, about 3x on 4 threads; JPEG-XL effort 7 under 3 megapixels a second | - |

## Size work on sao after the budget (written 2026-12-03 14:30; local, sizes only - they do not depend on the machine)

Budget measured first (research/sao_budget/): we spend 65.83 bits a record; RA gaps 14.27, Dec 22.49, the two rounding
corrections 4.87, proper motions 15.24, magnitude 4.90, spectral type 4.06.

| # | prediction | decision it changes |
|---|---|---|
| S1 | declination coded against the lowest value of its block of 1024 records (the file is sorted in zones of 10 degrees): 0.6-0.7 bit a record less, file 2,114,000-2,120,000 bytes | kept if it gains 0.5 % or more on sao and costs nothing elsewhere (ERA5, Westermo sizes unchanged or smaller) |

## The catalogues with "no rule": are their floats a transform of the published whole numbers? (written 2026-12-03 14:33; local test on the first 100,000 records of PPM, then the runner)

PPM is published for equinox J2000 on a grid (0.001 s, 0.01 arcsec); the Telescope Data Center file is flagged B1950
(its star count is positive). Hypothesis (from the lead session): the file holds WCSTools' fk524 of the published
values, so fk425 of the stored values (with the stored proper motions) lands back on the grid.

| # | prediction | decision it changes |
|---|---|---|
| T1 | after fk425 (the real WCSTools routine, compiled from its source), at least 90 % of the PPM right ascensions are within 0.02 of a whole number of 0.001 s. I give this even odds | yes: build "published whole numbers + residual after the forward transform" for these catalogues; no: say which grid, if any, the back-transformed values are near |

Outcome of T1 on the first 100,000 PPM records (local): held in substance. After fk425 with the stored proper motions
the proper motions are on their published grid (97.9 % and 100 % within 0.02) and the positions are near theirs (median
distance 0.023 and 0.016 of a unit, against 0.25 for values on no grid); "90 % within 0.02" as worded failed (44 % and
67 %): fk425 is not the exact inverse of whatever wrote the file. The forward transform of the grid numbers misses the
stored value by about 100,000 float steps; a fitted linear correction (18 numbers) brings positions to about 4,000-5,500
steps and proper motions to under one float32 step. Quadratic terms, and proper motions passed through single precision
in five units, change nothing: the last 1e-12 radian is not explained.

## Run T: the transform prototype on the whole catalogues (written 2026-12-03 14:41; job catxf, research/catxf/)

| # | prediction | decision it changes |
|---|---|---|
| T2 | PPM, whole file, exact round trip: 90-100 bits a record = 4.3-4.8 MB, against 7,605,363 today, pcodec 7,524,245 and OpenZL trained 7,495,015 (35-43 % smaller) | a real coder for transformed catalogues is worth building only if this holds on the whole file |
| T3 | the Hipparcos Input Catalogue (published on the same grid for J2000) aligns under the same fk425 (60 %); Hipparcos (1e-8 degree, epoch 1991.25) aligns under an epoch shift with its proper motions (40 %) | no alignment: those two stay "nothing found", with the candidates tried listed |

Outcome of run T (AMD EPYC 9V45, `results/runT/result-12/catxf_results.txt`):
- T2 **held** (at the good edge): PPM whole file 4,252,908 bytes = 89.79 bits a record, exact round trip, against
  7,605,363 today (-44.1 %), pcodec 7,524,245 (-43.5 %), OpenZL trained on the file 7,495,015 (-43.3 %). Prototype in
  numpy: 10.2 MB/s encode, 58.1 MB/s decode. Where the bits go: whole numbers 49.8, position residuals 27.8 (median
  1,256 and 3,697 float steps: the unexplained last 1e-12 radian), proper-motion residuals 2.8, other columns 9.4.
- T3 **held for both, in a different way for each**. Input Catalogue: positions land on the PPM grid under fk425 (median
  0.020 / 0.017), proper motion in Dec too (0.003), but proper motion in RA does NOT (0.33): wrong unit, so the coder's
  forward transform ran on wrong whole numbers and the residuals blew up (median 1.4e8 float steps): 2,311,335 bytes =
  156.4 bits a record, only -9.7 % (still exact). Hipparcos: an epoch shift of 8.75 years with the stored proper motions
  puts RA and Dec on the 1e-8 degree grid (median distance 0.0001, 99.9 % / 100 % within 0.02) and pm Dec on 0.01 mas/yr;
  pm RA again not (0.25). The prototype coder had no epoch form, so no size.

## Run T2: proper-motion units, and the epoch form for Hipparcos (written 2026-12-03 14:58; job catxf)

Cause of both pm RA misses, from the published catalogues' descriptions: Hipparcos publishes pmRA * cos(Dec) in mas/yr;
the file stores the RA rate itself. The job now searches the pm RA unit (with and without cos Dec, seconds of time and
arcsec, 5 scales) and has an epoch form: stored = published + rate x 8.75 years, with a few orders of the arithmetic tried
and the closest kept per column; residuals in float steps as before, exact round trip checked.

| # | prediction | decision it changes |
|---|---|---|
| T4 | Hipparcos: pm RA x cos(Dec) lands on 0.01 mas/yr (95 % within 0.02); epoch coder exact, position residuals median at most 4 float steps; 100-130 bits a record = 1.48-1.92 MB against 2,720,302 today (30-45 % smaller) | holds: Hipparcos is the third catalogue family with a recovered published form; residuals large: the arithmetic order is not found, said so |
| T5 | Input Catalogue: pm RA lands on one of the tried units (60 %); then 95-115 bits a record = 1.40-1.70 MB, 34-45 % under today | no unit: the Input Catalogue stays at -9.7 % with the cause named |
| T6 | PPM unchanged by the new search (same unit chosen, 4,252,908 +- 0.5 %) | - |

## Run O: what OpenZL's trained compressor does on sao (written 2026-12-03 15:02; job openzl)

The first try printed no graph: `zli inspect` needs `-o`, and the trace is CBOR (only its key names came out). The job
now writes inspect output to a file and prints the trace with a small CBOR reader of ours (no package).

| # | prediction | decision it changes |
|---|---|---|
| O1 | the trained graph cuts each 28-byte record into its fields; RA and Dec go through a delta or a float split, then a numeric entropy coder; together they hold at least 70 % of the 2.21 MB; nothing in it multiplies by a step (it does not recover the whole numbers) | if it does recover a step: our method is not new on sao and the summary says so |

## Run S2: sao decode speed after the first front-end work (written 2026-12-03 15:11; jobs tests, sao)

Cause measured first (ints-speed session, Xeon 6975P-C): 54 % of the sao decode time (17.1 of 31.5 ms) was outside the
integer coder. Profiled here: the numpy forms of the ordered-bit maps (3.3 ms a column on the laptop), a second CRC over
each float column inside the record stream, a copy of every float column to its own type, `np.repeat` for the block
minima, a byte-wise `memcpy` per field value, and two full copies of the output. Changed: the ordered-bit maps and the
block-minimum sum in C, the inner CRC skipped inside record streams (the CRC of the whole stream still covers every
byte), no copy when a type already matches, fixed-width field copies, one output buffer. No format change; the 8 stream
hashes must not move. Laptop (loaded, noisy): 82 -> 56-64 ms a decode.

| # | prediction | decision it changes |
|---|---|---|
| S2 | tests pass, 8 hashes unchanged; sao decode on one thread 260-330 MB/s (was 205 on EPYC 7763; the machine may differ, so compared with pcodec in the same job: from 0.12 to 0.15-0.20 of pcodec's speed); still under OpenZL trained (450-550 MB/s) | at or over 400 MB/s: the front end is no longer the main cost; under 250: the remaining Python passes go to one C decode path per field |

Outcome of S2 (Xeon 6975P-C, `results/runS2/`): tests pass, the 8 hashes did not move. sao decode on one thread
**266 MB/s** (274 at effort 2, 329 at effort 0), 513-571 on 4 threads; pcodec in the same job 2215. Band 260-330
held at its low end; "0.15-0.20 of pcodec" **failed** (0.12). Same machine type as the ints-speed measurement (230):
31.5 -> 27.3 ms a decode. Under 250 was the trigger for a C decode path per field; at 266 the remaining front end is
worth about 2-4 ms more (int32 -> int64 copy, cumulative sums, Python per stream), against 14 ms in the integer coder:
the one-thread target (450+) now depends on the coder, which another session owns. Not built further.

## Run C1: why the channel-graph coder loses on Neuropixels (written 2026-12-03 15:15; job chgdiag, measurement only)

Run F: the per-channel division by 12 was refused on the 10 s recordings, and zstd / xz / mtscomp beat chg by up to
39 %. Hypothesis: the Allen files hold 12 x level + a per-channel constant + an offset that moves in TIME but is the
same for every channel at a given sample (a common reference subtracted after the 10-bit to int16 stretch). Then the
per-channel gcd is 1, yet (x[c,t] - x[ref,t]) mod 12 is constant per channel.

| # | prediction | decision it changes |
|---|---|---|
| C1 | spike band, all 3 recordings: per-channel gcd over 10 s is 1 on most channels; mod 12 against a reference channel at the same time is constant on 99.9 % of samples for at least 90 % of the channels; first differences of the levels cost 3-3.6 bits less than of the samples (order 0) | holds: build a "common time residue" reduction in chg.c (residue series coded once per time step); fails: the 12 x level structure is gone in these files, say so and leave chg for EEG only |

Outcome of C1 (EPYC 7763, `results/runC1/result-13/chg_results.txt`): **failed.** Recordings 1 and 2 and the LFP band
have no 12 x level structure at all: gcd 1 on every channel even in blocks of 1000 samples, and mod 12 against a
reference channel is no more constant than chance (median 0.15 / 0.26 / 0.11 of the samples). Recording 3 has it on
80 % of (block, channel) pairs and its residue follows the reference on 98.5 % of samples: that part explains zstd's
lead there (5.25 against 7.29 bits). The 0.1 s sample that suggested "every channel is 12 x level" was not
representative. So for recordings 1, 2 and the LFP band the cause of the loss to byte compressors is still unknown.

## Run C2: what the byte compressors find in recording 2 and the LFP band (written 2026-12-03 15:19; job chgdiag)

| # | prediction | decision it changes |
|---|---|---|
| C2 | recording 2 and the LFP band hold exact repeats a predictor cannot use: channels identical to another, repeated time steps, or constant stretches, together at least 5 % of the data; recording 1 (where chg ties FLAC and zstd loses) has none | found: chg gets a repeat path (copy of a channel / of a time step); not found: the loss stays unexplained, said so, and chg is kept for EEG only |

Outcome of C2 (`results/runC2/result-13/chg_results.txt`): **failed.** No exact repeats anywhere: no identical channels,
no repeated time steps, no constant channel except one on the LFP band; a sample equals the previous one 4-12 % of the
time. What the run did show: on the spike band the order-0 entropy of the SAMPLES (6.60 / 5.75 / 4.57 bits a channel)
is lower than that of their first differences (7.04 / 5.80 / 4.03), and a channel holds only 136-505 distinct values.
The signal is close to white in time and its values sit on a sparse set; chg (7.29-8.41 bits) is 1.8-2.7 bits ABOVE the
order-0 entropy of the plain samples. A predictor spreads a sparse set of values over every integer.

## Run C3: ranks per channel before the channel-graph coder (written 2026-12-03 15:23; job chgdiag)

Each channel's samples are replaced by their rank among the channel's distinct values (a dictionary per channel, the
same transform the rule coder keeps on most ERA5 fields), then chg runs on the ranks. On a synthetic test (white
levels times a non-integer gain per channel): chg on samples 8.79 bits, on ranks 5.20, order-0 5.03.

| # | prediction | decision it changes |
|---|---|---|
| C3 | spike band: chg on ranks within 0.5 bit of the order-0 entropy of the samples (6.6-7.1 / 5.8-6.3 / 4.6-5.1 bits), so under zstd -19 and mtscomp on all three recordings and under FLAC / WavPack by 15-30 %; LFP band: no gain (its values are dense) | holds: ranks per channel go into chg as a mode and run F is repeated in full; fails: chg stays for EEG only |

Outcome of O1 (Xeon / EPYC runner, `results/runO/result-6/rules_results_openzl.txt`; training 12 min, 2,210,198 bytes,
decode 450-454 MB/s): held, except the share. The trained graph splits the 28-byte record by `split_by_struct` into its
six fields (8, 8, 2, 2, 4, 4 bytes) and sends each through ACE-chosen chains of `tokenize_numeric`, `delta_int`,
`zigzag`, `bitunpack`, `bitsplit_top8`, `bfloat16_deconstruct`, `transpose_split`, `field_lz`, `zstd` and `entropy`.
No node multiplies by a step. Compressed size by field from its trace (bits a record), OpenZL trained | ours:
RA 18.33 | 16.67; Dec 26.91 | 24.28; pm RA **7.13** | 7.69; pm Dec **7.09** | 7.55; magnitude **4.77** | 4.90;
spectral type **4.00** | 4.06. RA + Dec are 66 %% of its size, not 70 %% as predicted. Our whole lead (about 4.3 bits a
record) is the step on RA and Dec; on the four other fields OpenZL is 1.3 bits ahead, all of it the integer coder.

Outcome of C3 (EPYC 7763, `results/runC3/result-13/chg_results.txt`): **held, and more.** chg on per-channel ranks
(dictionaries included, exact): spike band 7.159 / 5.843 / 4.367 bits (was 8.406 / 8.051 / 7.295); order-0 of the
samples 6.60 / 5.75 / 4.57 (within 0.5 bit on 2 of 3, 0.56 on the first). Against the best other coder: -15.3 %% (WavPack),
-20.1 %% (zstd -19), -16.8 %% (zstd -19). "LFP: no gain" **failed in our favour**: 3.988 bits (was 8.748), -43.1 %% under
xz -9e (7.010). EEG unchanged (dense values). Real time on 4 threads: 0.83-1.0x encode (Python rank step included),
1.8-2.1x decode. Decision taken: ranks per channel become a mode of chg.c, then run F is repeated in full.

## Run F2: the channel-graph coder with per-channel ranks inside chg.c (written 2026-12-03 15:33; job chgraph)

chg.c now writes `CHG3`: a channel that uses under 80 % of the values between its smallest and largest sample is coded
as ranks in its own list of distinct values (the list is stored); the stream ends with a 32-bit check of the samples
(local damage test: 401 of 401 damaged streams refused; CHG2 had no check). Same recordings as run F.

| # | prediction | decision it changes |
|---|---|---|
| F2a | spike band 7.1-7.2 / 5.8-5.9 / 4.3-4.4 bits, LFP 3.9-4.1, EEG within 0.05 bit of run F; under the best of FLAC / TTA / WavPack / mtscomp / zstd / xz on all 6 recordings | under on 5 or 6: chg is a result to report against FLAC / WavPack / mtscomp; fewer: say where it loses |
| F2b | real time on 4 threads: encode 1.0-1.4x, decode 1.6-2.4x on the spike band (ranks make the numbers smaller and the coder faster) | under 1x encode: say it is not live-capable on 4 cores at 384 channels x 30 kHz |

## Run G2: why the depth coder loses on 4 of 5 clips (written 2026-12-03 15:35; job depthdiag, statistics only)

The depth coder already codes ranks of the distinct depth values (its level table), so the Neuropixels cure does not
apply. Hypothesis: it wins where pixels repeat the previous frame (a fixed camera) and loses where the camera moves.

| # | prediction | decision it changes |
|---|---|---|
| G4 | valid pixels equal to the same pixel one frame back: stairs at least 0.5, the two D435i clips (hand-held, moving) at most 0.25; the loss against JPEG-XL e7 grows as that share falls | holds: the coder is for fixed cameras and is reported so; fails: the cause stays open |

Outcome of G4 (`results/runG2/result-14/depth_results.txt`): **failed.** Valid pixels equal to the previous frame are
rare everywhere: stairs 0.099 (the clip we win), outdoors 0.165, under water 0.086, D435i 0.062 / 0.072. Equal to the
left neighbour: 0.46 / 0.65 / 0.42 / 0.43 / 0.41; to the one above 0.42 / 0.61 / 0.38 / 0.24 / 0.29. None of these
orders the clips by our loss (outdoors has the most repeats and still loses by 15 %% to JPEG-XL e9). The cause of the
depth coder's losses is not found; it stays a one-clip result. Not pursued further (second row).

Outcome of F2 (AMD EPYC 9V74 - run F was on a 7763, so speeds compare only within the run; `results/runF2/result-9/chg_results.txt`): F2a **held on the main claim**: chg (CHG3, ranks
chosen by itself) is under the best of FLAC / TTA / WavPack / mtscomp / zstd -19 / xz -9e on all 6 recordings: spike band
7.169 / 5.848 / 4.370 bits (-15.2 %% WavPack, -20.0 %% zstd, -16.8 %% zstd), LFP 3.997 (-43.0 %% xz), EEG with one group
5.727 / 4.813 (-11.9 %% / -23.6 %% WavPack). Sub-claim "EEG within 0.05 bit of run F" failed on Motor Movement (+0.08 bit:
ranks chosen on channels where they do not help). F2b **held, encode better than predicted**: 4 threads 1.45-1.74x real
time encode, 1.79-2.17x decode on the spike band; one thread 0.59-0.69x / 0.72-0.85x (not live on one core).

## Run P: where the sao decode time goes now (written 2026-12-03 16:07; job saoprof; tree b0e8c5d + this job, not pushed while ml-finish merges)

ints-speed measured 14.6 of 23.1 ms outside `fdli_decode` on my OLD stream (2,138,166 bytes, before 94121cb). Laptop
(too noisy to quote): the integer coder's own Python rank step (`ints._unrank`: lexsort and take on every decode) is
10-20 % of the time, and it is counted as "front end" in that split.

| # | prediction | decision it changes |
|---|---|---|
| P1 | one thread, current tree, old coder: 26-30 ms a decode = C coder 12-14 + ints rank step in Python 2-4 + rules front end 9-12 ms; the largest front-end items are the int32 -> int64 copies, the record join and the whole-stream CRC | front end at most 6 ms: nothing more to do on my side; more: a C decode path per float field (whole numbers -> rule -> record bytes in one pass) |

Outcome of P1 (AMD EPYC 7763, `results/runP/result-15/`): **held.** 28.28 ms a decode (256 MB/s) = C integer coder 14.95 +
the integer coder's Python rank step 1.61 + rules front end 11.34 ms (coder a little above, rank step below the bands).
Largest front-end items (cProfile, per decode): the per-field Python closure 3.3 ms (mostly numpy fancy indexing of
the dictionary field), the CRC of the whole stream 1.9, rank lookups in C 1.5, the record join 1.35, the rule 1.05.

| # | prediction | decision it changes |
|---|---|---|
| P2 | integer and dictionary fields written straight into the record buffer in C (no column, no join, no fancy indexing): front end 11.3 -> 8-9.5 ms on the same machine type, same bytes | under 8: then the float fields get the same treatment; still over 9.5: the per-call Python overhead is the cost, and only a C path for the whole record stream helps |

Outcome of P2 (`results/runP2/`): the job landed on another machine type (AMD EPYC 9V45), so the band cannot be judged
directly. Measured there: **15.79 ms a decode = 459 MB/s on one thread** (old integer coder) = C coder 9.81 + its rank
step 1.06 + rules front end 4.79 ms. Scaled by the coder's own ratio between the two machines (9.81 / 14.95), the front
end is about 7.3 ms in EPYC 7763 terms (computed, not measured): better than the 8-9.5 predicted. Tests pass on the
runner, the 8 stream hashes did not move (no format change). Whether we beat OpenZL trained on one thread needs both in
ONE job with the ints-speed coder: next run, after the merge into dev.

## Run V: our sao decode against OpenZL trained on ONE machine (written 2026-12-03 16:20; job saovs, id 16)

Tree: rules-c 0ba953b merged locally with ints-speed cc025aa (faster `fdli`, rank step in C); one docstring conflict
(the licence line) resolved; all four test files pass on the laptop. Not pushed: this tree only measures.

| # | prediction | decision it changes |
|---|---|---|
| V1 | same job, one thread: our sao decode 10.5-13.5 ms, OpenZL trained 13-16 ms, so ours 5-25 % faster; our size 2.09-2.12 MB, OpenZL 2.21 MB | faster: the speed target is met, reported with the machine; slower: the remaining gap is named by the split |

Outcome of V1 (AMD EPYC 9V45, ONE job, `results/runV/result-16/`): **the speed target is met.** One thread:
ours 2,085,613 bytes, decode 11.21 ms = **647 MB/s** (C coder 5.79 + its rank step 0.74 + rules front end 4.51 ms);
OpenZL trained on the file (9.2 min training) 2,210,422 bytes, decode 12.22-12.44 ms = 583-593 MB/s (its own three
timed runs). Ours is 5.6 %% smaller and about 9 %% faster to decode. Band check: ours 10.5-13.5 ms held; OpenZL 13-16 ms
failed (it ran faster, 12.2-12.4, on this machine); size 2.09-2.12 MB failed in our favour (2.086: the ints-speed
predictor fix also beats pcodec given our step, 2,098,410). Encode speed of this tree NOT measured in this job
(earlier, old coder: 27 MB/s one thread); OpenZL trained compresses at 61-89 MB/s. Tree = rules-c + ints-speed merged
locally, not pushed; the number holds for dev once ml-finish has merged both.
