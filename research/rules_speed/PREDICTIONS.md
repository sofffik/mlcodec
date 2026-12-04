# rules-speed: predictions before each run, outcomes after

Goal (Sofi, 2026-12-04 "delaj"): speed up the rules front end in C on decode, bytes unchanged, format-v1 frozen.
Baseline (ints-speed runW1x86, EPYC 9V74, sao 2,085,613 bytes, best of 30, 14.25 ms a decode):
fdlr_unrank 2 calls 1.145 ms, fdlr_apply 2 calls 0.722 ms, fdlr_join 4 calls 0.582 ms (ARM: unrank 0.689, join 1.11).
Per value (259k records): unrank 2.2 ns, apply 1.4 ns, join 0.56 ns.

Found before any change: fdlr_unrank copies each value with memcpy(dst, src, (size_t)w), w known only at run time,
so the compiled loop calls memcpy@PLT once per value (checked in the clang -O3 assembly of fdlr.c).

S1 prediction (fixed-width loops in fdlr_unrank; fdlr_apply with w / form / levels hoisted out of the loop):
unrank 0.57 -> 0.15..0.25 ms a call (a gather into a dictionary that fits L2, plus first touch of a 2 MB column),
apply 0.36 -> 0.15..0.25 ms a call. Together about -1.0 ms of 14.25 on x86 (-7 %); ARM unrank similar share.
S2 prediction (write rank / rule fields straight into the record buffer, as lookup_into / ints_into already do):
the 4 joins (0.58 ms) and the 4 column allocations go away: another -0.5..-0.7 ms. Total S1+S2: 2.45 -> 0.7..1.0 ms.
Bytes: identical by construction (same values, same order); checked by the record CRC and the frozen-format test.

Local laptop (Windows, zig cc -O2), synthetic, same bytes everywhere: unrank -66..-76 % into a touched buffer, apply
-13..-23 % (float32 loops not vectorised: vectorised they were 22-27 % slower); straight-into-records decode of a
sao-shaped synthetic table: -2.39 ms (-7.6 %) against column + join.
R1 (job 25, real sao, dev vs rules-speed, 12 rounds x 10 decodes, x86 twice + ARM), predicted: streams equal, the
new tree's tests pass; time inside the front-end wrappers 2.45 -> 0.7..1.0 ms on x86; whole decode -1.4..-1.8 ms
(-10..-12 %) on x86, a similar share on ARM where join was 1.11 ms.
