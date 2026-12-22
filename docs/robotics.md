# Lossless compression of robot trajectories

How small do the numbers of a robot dataset get without losing a bit, and does it matter? `mlcodec.rules` was compared with
the strongest free codecs on 12 public datasets. The sets, their revisions and the predictions were fixed before the runs
([datasets.json](../benchmarks/robotics/datasets.json), [PREDICTIONS.md](../benchmarks/robotics/PREDICTIONS.md)); all 12 are
reported. Every decode was compared with the source bit for bit.

**In short**

- **Archive, whole recording in one piece:** `mlcodec.rules` is the smallest on 8 of 12 sets. The lead is large where values
  are sensor ticks in radians or degrees (ALOHA Coffee -31 %, SO-101 -40 % against the best rival) and 2-7 % on six others.
- **Training, each episode readable alone:** `mlcodec.rules` is the smallest on none of the 12 sets. A short channel pays for its
  own step, table and header every time. Use pcodec, trained OpenZL or ALP there, or decode once into memory.
- **Clear losses:** GrandTour, whole recording: OpenZL at level 9 needs 5.7 MB, `mlcodec.rules` 10.5 MB.
  robomimic in float64: +18 %. Small ones: G1 humanoid +3 %, Bridge +2 %.
- **The numbers are a small part of most datasets.** In 46 public LeRobot sets with video they are 1.2 % of the bytes in
  the median. A perfect codec would save under 3 % of the storage of such a set.

## Whole recording: one payload per field

| Dataset | Raw bytes | Parquet as shipped | mlcodec.rules | Best rival | Rival | Difference |
|---|---:|---:|---:|---:|---|---:|
| aloha_coffee | 6,160,000 | 1,984,999 | 314,004 | 453,907 | OpenZL level 9 | -30.8 % |
| transfer_cube | 2,240,000 | 2,116,265 | 695,360 | 738,976 | pcodec 12 | -5.9 % |
| pusht | 410,400 | 382,347 | 151,230 | 153,826 | pcodec 12 | -1.7 % |
| so100 | 942,288 | 341,458 | 79,687 | 85,351 | OpenZL trained | -6.6 % |
| so101 | 573,072 | 283,315 | 55,838 | 92,802 | OpenZL trained | -39.8 % |
| droid | 20,566,016 | 20,528,609 | 10,556,282 | 10,863,962 | pcodec 12 | -2.8 % |
| bridge | 2,161,620 | 2,550,406 | 1,381,882 | 1,359,685 | OpenZL default | +1.6 % |
| berkeley_ur5 | 5,876,340 | 4,223,027 | 1,956,740 | 2,025,871 | pcodec 12 | -3.4 % |
| g1_humanoid | 39,973,696 | 37,981,527 | 18,651,418 | 18,042,111 | pcodec 12 | +3.4 % |
| reassemble | 33,845,232 | 35,639,140 | 18,282,801 | 18,738,623 | pcodec 12 | -2.4 % |
| grandtour | 39,996,672 | 17,114,437 | 10,451,946 | 5,745,577 | OpenZL level 9 | +81.9 % |
| robomimic_can | 20,979,128 | 20,979,128 | 13,277,317 | 11,230,411 | delta+split+zstd 19 | +18.2 % |

## Each episode alone: one payload per episode

| Dataset | Raw bytes | Parquet as shipped | mlcodec.rules | Best rival | Rival | Difference |
|---|---:|---:|---:|---:|---|---:|
| aloha_coffee | 6,160,000 | 1,984,999 | 814,879 | 554,161 | OpenZL trained | +47.0 % |
| transfer_cube | 2,240,000 | 2,116,265 | 1,057,117 | 859,490 | pcodec 12 | +23.0 % |
| pusht | 410,400 | 382,347 | 292,033 | 193,760 | pcodec 12 | +50.7 % |
| so100 | 942,288 | 341,458 | 247,404 | 140,524 | pcodec 8 | +76.1 % |
| so101 | 573,072 | 283,315 | 223,842 | 178,083 | OpenZL trained | +25.7 % |
| droid | 20,566,016 | 20,528,609 | 14,676,399 | 11,952,328 | OpenZL trained | +22.8 % |
| bridge | 2,161,620 | 2,550,406 | 2,518,046 | 1,333,888 | ALP | +88.8 % |
| berkeley_ur5 | 5,876,340 | 4,223,027 | 4,251,830 | 2,193,840 | ALP | +93.8 % |
| g1_humanoid | 39,973,696 | 37,981,527 | 21,120,555 | 19,409,937 | OpenZL trained | +8.8 % |
| reassemble | 33,845,232 | 35,639,140 | 18,681,749 | 17,788,545 | OpenZL level 9 | +5.0 % |
| grandtour | 39,996,672 | 17,114,437 | 9,648,238 | 7,929,094 | pcodec 12 | +21.7 % |
| robomimic_can | 20,979,128 | 20,979,128 | 19,714,589 | 11,335,488 | delta+split+zstd 19 | +73.9 % |

"Best rival" is the smallest of pcodec 1.1.0 (levels 8 and 12), OpenZL (default, level 9, and trained on the same data), ALP,
fpzip, Blosc2 (shuffle and bit-shuffle with zstd 9), zstd 3 and 19 (plain, byte-split, delta + byte-split) and Parquet written
anew with dictionary or byte-split encoding and zstd 19. All sizes of all codecs are in
[results](../benchmarks/robotics/results). "Parquet as shipped" is the compressed size of the same columns in the
published files, mostly Snappy.

Two layouts are shown because they answer different questions. The whole recording is a fair size for an archive, but
reading one episode from it means decoding everything. GrandTour is one long recording; its "episodes" are blocks of
fixed length.

## Against GPU codecs

nvCOMP 6.1.0 on a Tesla T4: Cascaded, Bitcomp, ANS, Zstd, GDeflate (default and level 5) and LZ4, each on the plain bytes and on byte
planes (`split+`), all checked bit for bit. The table shows the smallest of the 14 results; sizes in bytes:

| Dataset | Recording: rules | nvCOMP | mode | difference | Episode: rules | nvCOMP | mode | difference |
|---|---:|---:|---|---:|---:|---:|---|---:|
| pusht | 151,230 | 203,912 | split+GDeflate 5 | -26 % | 292,033 | 241,010 | split+Zstd | +21 % |
| so101 | 55,838 | 170,903 | Zstd | -67 % | 223,842 | 242,045 | Zstd | -8 % |
| aloha_coffee | 314,004 | 1,344,030 | Zstd | -77 % | 814,879 | 1,598,791 | Zstd | -49 % |
| transfer_cube | 695,360 | 1,075,344 | split+GDeflate 5 | -35 % | 1,057,117 | 1,160,540 | split+GDeflate 5 | -9 % |
| so100 | 79,687 | 261,808 | GDeflate 5 | -70 % | 247,404 | 305,452 | split+Zstd | -19 % |
| droid | 10,556,282 | 12,464,664 | split+GDeflate 5 | -15 % | 14,676,399 | 13,105,134 | split+Zstd | +12 % |
| bridge | 1,381,882 | 1,414,784 | split+GDeflate 5 | -2 % | 2,518,046 | 1,734,506 | split+Zstd | +45 % |
| berkeley_ur5 | 1,956,740 | 2,863,628 | split+GDeflate 5 | -32 % | 4,251,830 | 3,419,962 | split+Zstd | +24 % |
| g1_humanoid | 18,651,418 | 22,244,764 | split+GDeflate 5 | -16 % | 21,120,555 | 23,050,784 | split+GDeflate 5 | -8 % |
| reassemble | 18,282,801 | 21,721,604 | split+GDeflate 5 | -16 % | 18,681,749 | 22,013,148 | split+GDeflate 5 | -15 % |
| grandtour | 10,451,946 | 9,094,276 | split+Zstd | +15 % | 9,648,238 | 9,347,610 | split+Zstd | +3 % |
| robomimic_can | 13,277,317 | 11,698,332 | split+GDeflate 5 | +13 % | 19,714,589 | 12,322,352 | split+Zstd | +60 % |

On whole recordings `mlcodec.rules` is smaller on 10 of 12 sets, on single episodes on 6 of 12. nvCOMP is built for speed: whole recordings of the larger
sets decode on the card at up to 45 GB/s in its fastest mode and at 1.5 to 8 GB/s in its smallest one. The CPU codecs above (pcodec, OpenZL) are smaller than nvCOMP on
every set. Raw results: [gpu_nvcomp_t4.json](../benchmarks/robotics/results/gpu_nvcomp_t4.json).

## Is the saving worth money?

| 46 public LeRobot sets with video | |
|---|---:|
| Share of numbers in the bytes, median | 1.24 % |
| Quartiles | 0.53 % and 2.97 % |
| Largest | 14.0 % |
| All sets together | 904 GB of 30,831 GB (2.9 %) |

So storage cost is not a reason to change the codec of a dataset with video. The numbers matter where there is no video or
little of it: high-rate telemetry, logs of a fleet, a link with little bandwidth, a dataset held in memory.

## Limits of this study

- **The training loader of this folder (`bench_loader.py`) has not been run.** `mlcodec.rules` has no GPU decoder; its speed is not compared with nvCOMP's here.
- **Speed is not reported.** Only two sets were timed, on a machine with other work. There `mlcodec.rules` decoded
  4-8 times slower than pcodec (level 8) on whole recordings and about 20 times slower on single episodes, and encoded
  10-40 times slower.
- The sets are samples: one file or up to 1,000 episodes of the large ones. Fields: actions and states, plus force, torque
  and IMU where they exist. Timestamps and indexes are not counted.
- OpenZL was trained for about one minute per set.

## Prior art

Finding the step of quantised floats is not new: pcodec has a multiplier mode for floats, ALP does it for decimal floats,
and Chiasson (2020) and Sprintz (2018) treat sensor series. For robot data see VIREL (arXiv 2607.22433) and Robo-DM
(arXiv 2505.15558). What `mlcodec.rules` adds is a search for a step that rebuilds every bit for arbitrary, not decimal, steps.

## Reproduce

Linux x86-64, a C++ compiler, about 3 GB of disk:

```bash
bash benchmarks/robotics/setup.sh
for n in $(python -c "import json;print(*json.load(open('benchmarks/robotics/datasets.json'))['sets'])"); do python benchmarks/robotics/fetch.py $n data0; done
bash benchmarks/robotics/run_cpu.sh sizes data0 work
bash benchmarks/robotics/run_cpu.sh tools data0 work
python benchmarks/robotics/tables.py          # the tables above, from the results in the repository
```

## ALOHA Coffee in detail

The [LeRobot example](../examples/lerobot_roundtrip.py) measures `action` and `observation.state` of the
[pinned dataset](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b/data/chunk-000):
55,000 steps, 50 episodes, 6,160,000 raw bytes. Against zstd level 19 it gives 314,004 to 761,095 bytes for the whole
recording and 814,879 to 1,205,469 for separate episodes. Zstd is a weak rival for such data: trained OpenZL needs 554,161
bytes for separate episodes. The example uses the published MLCodec 0.2.12.

## ALOHA Coffee: reproduce the first measurement

From the repository root, use a fresh Python 3.12 environment. The test used
Linux x86-64, the published MLCodec 0.2.12 source distribution and the versions
below. Building MLCodec requires a C compiler. Review the [licence](../LICENSE.md)
and [commercial terms](../COMMERCIAL.md) before use.

```bash
python -m pip install "mlcodec==0.2.12" "numpy==2.5.5" "pyarrow==27.0.0" "zstandard==0.26.0"
curl -fL 'https://huggingface.co/datasets/lerobot/aloha_static_coffee/resolve/b144896feb1f37398a862927b22cd3abdf005a6b/data/chunk-000/file-000.parquet' -o coffee.parquet
python examples/lerobot_roundtrip.py --verify-coffee coffee.parquet
```

The flag verifies the downloaded file's SHA-256 before parsing it. The
reference run produced the following output.

```text
Verified 55000 rows in 50 episodes, bit for bit.
layout    raw_bytes  mlcodec_bytes  zstd19_bytes
archive 6160000 314004 761095
episodes 6160000 814879 1205469
MLCodec smaller in 50/50 episodes.
```

## ALOHA Coffee: what accounts for the size reduction?

Run the optional ablation on the same two whole-recording arrays. It holds
the backend, thread count, channel order and payload boundaries fixed, varying
only the representations allowed by `rules.encode_each`. Each reported size
includes the headers and each decode must match the input bit for bit.

```bash
python examples/lerobot_roundtrip.py --verify-coffee --ablation coffee.parquet
```

| Allowed representations | Action bytes | State bytes | Total bytes |
|---|---:|---:|---:|
| Default selection among all forms | 150,200 | 163,804 | 314,004 |
| Dictionary ranks with plain fallback, `forms=("ranks",)` | 153,208 | 167,087 | 320,295 |
| Plain ordered float bits, `forms=()` | 616,384 | 658,405 | 1,274,789 |

Dictionary ranks already capture most of the savings on this recording.
Enabling the remaining forms saves another 6,291 bytes, or 1.96% relative to
the ranks configuration. The 58.7% comparison above uses Zstd as its baseline.

After encoding, the example checks each channel's fitted step from
`rules.detect`. In 12 of 14 action channels and 12 of 14 state channels, the
step matches `2π / 4096` to a relative error below `1e-6`. This is consistent
with 4,096 ticks per revolution for angles in radians. The check supplies no
sensor parameters to the encoder. Its tolerance applies only to the fitted
step. The recovered samples must match exactly in all three runs.

## Try another recording

```bash
python examples/lerobot_roundtrip.py path/to/local.parquet
```

Use a single shard containing an integer `episode_index` and constant-width
lists of float32 values for both fields. Rows must be in time order within each
episode. The example reads the selected fields into memory and groups rows by
episode ID. If an episode spans several shards, the reported size for it covers
only its rows in the input shard.

Some sensors record integer ticks that become floating-point values after
calibration. [MLCodec Rules](HIDDEN_WHOLE_NUMBERS.md) can recover this structure
and store the corrections needed to preserve the original bits. Savings depend
on sensor precision, noise and episode length. For a training pipeline, measure
random episode read time, peak memory and total storage including metadata on
your own recordings before selecting a layout.
