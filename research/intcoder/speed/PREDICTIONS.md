# Integer coder speed and token ids: predictions, written before each run

Branch `ints-speed`. Every run is on a free GitHub runner (workflow `codec.yml` of the bench-runner repository, branch
`ints-speed`), one job = one machine; speeds are compared only inside one job. Outcomes are appended under each
prediction after the run, with the raw file under `results/`.

How pcodec gets its speed (its public format notes, docs/format.md, read 2026-12-03): no context at all (one table
for the whole chunk), four interleaved tANS states (a table look-up, a shift and an add per symbol, no multiply; the
table has at most 2^14 entries), batches of 256 values where all the symbols of the batch come first and all the
offset bits after them (so the offsets are read in a second loop whose bit positions are a running sum, with no
dependence on the entropy decoder), differences undone by plain cumulative sums, and no checksum of the values.
Its entropy decoder therefore runs as four independent short chains.

## P1. Where our decode time goes (run P1, before any change)

What I expect from reading `decode_block`, before measuring:

1. Blocks coded with a context (modes 1 and 2) are the slow ones: the table of symbol i is chosen by the bit length
   of value i-1, so the four states stop being independent and every symbol waits for the one before it (table
   look-up in a 256 KB table, then a look-up of the bit-length class, then a store and a load of `nbl`).
   Prediction: 8-15 ns a value in the symbol loop for context blocks (25-45 cycles at about 3 GHz), against 2-4 ns
   for blocks without a context; in context streams the symbol loop is at least 70 % of `fdli_decode`.
2. Values from residuals plus the checksum: 1-3 ns a value for 4-byte output, more for 8-byte output (the checksum is
   one multiply chain per 8 bytes, about 2 ns per 8 bytes); under 25 % of the time on context streams, over 35 % on
   streams without context and without raw bits.
3. Tables and work memory: under 3 % for streams of 2^18 values or more; over 30 % for streams under 4096 values
   (the work area of 430 KB is cleared on every call and 256 KB of tables on every block).
4. The rules-c session wrote "the time is in the integer coder, not in the front end" for sao (205 MB/s against
   pcodec 1691). 205 MB/s is about 23 ns a value, more than point 1 alone explains. Prediction: `fdli_decode` is
   50-80 % of `rules.decode` time on sao at one thread, the rest is the Python front end (type conversions, the rule
   applied back, containers).
5. pcodec on the same whole numbers: 1-2.5 ns a value.
6. Token ids (copy mode): `fdli_decode` of the four streams is under 60 % of `ints.decode`; the rest is the rank
   table (a sort in NumPy), the expansion of the copies and the pools.

What each outcome decides:
- 1 holds: the first change is to shorten the chain with the bytes kept (a table that gives the next context
  directly), then measure what context blocks still cost; a new stream version only for what is left.
- 1 fails (the time is elsewhere): the first change goes where the profile says, not into the symbol loop.
- 4 at the low end: the front end has to be reported to the rules-c session, it is not mine to change.
