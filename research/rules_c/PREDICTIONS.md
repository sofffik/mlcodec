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
