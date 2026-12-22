# Predictions, written before the runs

Written 2026-12-22, before any array of the ten new sets was downloaded.

## CPU sizes
1. ALOHA Coffee reproduces exactly: 314,004 / 761,095 / 814,879 / 1,205,469 bytes.
2. The whole-recording layout is a fair size test and an unfair access test: one episode cannot be read without
   decoding all of them. Per episode is the number to quote for training, whole recording for archiving.
3. Zstd is a weak baseline. The strongest rival will be pcodec or trained OpenZL. Where the values are sensor ticks
   (ALOHA, SO-100, SO-101) mlcodec.rules leads the best rival by 10-25 % on whole recordings and by less than 10 %
   per episode, because short channels pay for their own headers and tables.
4. Values without a grid (DROID, simulation in float64, filtered G1 state, force/torque after calibration):
   mlcodec.rules is within +-5 % of pcodec, and loses some of them.
5. Overall: mlcodec.rules is smallest on 7-9 of 12 sets, whole recording.
6. Parquet as shipped (Snappy) is 2-4 times larger than mlcodec.rules on tick data. Parquet rewritten with
   dictionary or byte-stream-split plus zstd closes most of that gap at no integration cost.
7. Decode on one core: pcodec > 1 GB/s, mlcodec.rules 100-400 MB/s on whole recordings, below 50 MB/s per episode.

## GPU
8. nvCOMP on the plain arrays: ANS and Bitcomp near 60-90 % of raw, zstd near zstd on the CPU, Cascaded helps only
   where values repeat. None gets within 30 % of mlcodec.rules on tick data. Decode is above 5 GB/s for one large
   batch and far lower for single small episodes.
9. In a dataloader with video, numeric decode is under 1 % of the batch time. Without video, whole-episode decode per
   random sample is visible, and is fixed by decoding once into RAM, since the arrays are small.
10. So a GPU decoder for rules does not pay for robot training. A table lookup (ranks) on the GPU would run above
    10 GB/s and is worth a small prototype only to put a number on it.

## Business size
11. Numeric fields are 0.1-5 % of a dataset with video. On those sets a perfect codec saves under 3 % of the bill.

## What would change the recommendation
- If pcodec or rewritten Parquet is within 5 % on most sets, recommend them and offer only the step finder.
- If mlcodec.rules leads by more than 15 % on high-rate telemetry (GrandTour), that is the segment to approach.
