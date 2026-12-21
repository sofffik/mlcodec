# Lossless compression of robot trajectories

The [LeRobot example](../examples/lerobot_roundtrip.py) measures the bytes needed
to store two float32 fields, `action` and `observation.state`. It verifies the
shape, dtype and every bit of every decoded array. Use the per-episode result
if training samples must be retrieved independently.

## ALOHA Coffee results

The [pinned ALOHA Coffee dataset](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b/data/chunk-000)
has 55,000 steps across 50 episodes. Each step contains 14 action values and
14 state values, for 6,160,000 raw bytes across the two fields.

| Layout | MLCodec bytes | Zstd level 19 bytes | Space saved vs Zstd |
|---|---:|---:|---:|
| One array per field for the full recording | 314,004 | 761,095 | 58.7% |
| One combined array per episode | 814,879 | 1,205,469 | 32.4% |

MLCodec produced a smaller payload than Zstd in all 50 independently encoded
episodes. The whole-recording layout gave the smallest total size. An episode
stored separately can be decoded without reading or restoring other episodes.

Both codecs receive the same contiguous data in channel-major order for each
payload. MLCodec uses `rules.encode_each` with a single thread, so each channel
gets its own numerical model. Zstd uses one frame per payload at level 19.
The comparison counts encoded payloads only. Video, effort, timestamps,
episode IDs, indexes, other fields and the Parquet container are excluded.
The script measures sizes in memory and leaves the input untouched.

## Reproduce the measurement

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

## What accounts for the size reduction?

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
