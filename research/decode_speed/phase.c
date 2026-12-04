/* Phase timing of the fdl4 decoder, one thread. Includes the library source, so it can be built with switches.
   usage: phase <width 16|32> <level> <target.raw> [<reference.raw>]   (raw little-endian values)
   prints: size, encode, full decode, hash64 alone over the output, memcpy of the output, as MB/s of the values. */
#ifndef FDL4_SRC
#define FDL4_SRC "../../src_c/fdl4.c"
#endif
#include FDL4_SRC
#include <stdio.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *slurp(const char *p, size_t *len) { FILE *f = fopen(p, "rb"); uint8_t *b; long sz; if (!f) return NULL; fseek(f, 0, SEEK_END); sz = ftell(f); fseek(f, 0, SEEK_SET); b = (uint8_t *)malloc((size_t)sz + 64); if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return NULL; } fclose(f); *len = (size_t)sz; return b; }
int main(int argc, char **argv)
{
    int W = atoi(argv[1]), lv = atoi(argv[2]), r; size_t tl, rl = 0, n, cap, len; uint8_t *T = slurp(argv[3], &tl), *R = argc > 4 ? slurp(argv[4], &rl) : NULL, *out, *back, *cp; double t, te = 1e9, td = 1e9, th = 1e9, tm = 1e9; volatile uint64_t hh = 0;
    if (!T) return 2;
    n = tl / (W / 8); cap = fdl4_bound(W, n); out = (uint8_t *)malloc(cap); back = (uint8_t *)malloc(tl + 64); cp = (uint8_t *)malloc(tl + 64);
    memset(back, 1, tl); memset(cp, 1, tl);
    for (r = 0; r < 3; r++) { t = now(); len = fdl4_encode2(W, T, R, n, out, cap, 1, lv); t = now() - t; if (t < te) te = t; }
    for (r = 0; r < 7; r++) { t = now(); if (fdl4_decode2(W, out, len, R, back, n, 1)) { printf("DECODE FAILED\n"); return 3; } t = now() - t; if (t < td) td = t; }
    if (memcmp(back, T, tl)) { printf("MISMATCH\n"); return 4; }
    for (r = 0; r < 7; r++) { t = now(); hh += fdl4_hash64(back, tl); t = now() - t; if (t < th) th = t; }
    for (r = 0; r < 7; r++) { t = now(); memcpy(cp, back, tl); hh += cp[(size_t)r * 4099 % tl]; t = now() - t; if (t < tm) tm = t; back[r] ^= 1; }   /* read the copy so it is not removed */
    printf("%.4f of raw | encode %.0f | decode %.0f | hash64 alone %.0f | memcpy %.0f MB/s | block forms:", (double)len / tl, tl / 1e6 / te, tl / 1e6 / td, tl / 1e6 / th, tl / 1e6 / tm);
    { uint64_t nb, bs, o64; size_t j, cnt[256] = {0}; int f; memcpy(&bs, out + 16, 8); nb = bs ? (n + bs - 1) / bs : 0;    /* first byte of every block */
      for (j = 0; j < nb; j++) { memcpy(&o64, out + 24 + 20 * j, 8); cnt[out[o64]]++; }
      for (f = 0; f < 256; f++) if (cnt[f]) printf(" %d:%zu", f, cnt[f]);
#if defined(FDL4_PROF)
      { double tt; memset(fdl4_prof, 0, sizeof(fdl4_prof)); tt = now(); fdl4_decode2(W, out, len, R, back, n, 1); tt = now() - tt;
        printf(" | form 8 passes, share of one decode: codes %.3f raw bits %.3f escapes %.3f undiff %.3f | k by gather %.0f of %.0f groups", fdl4_prof[0] / tt, fdl4_prof[1] / tt, fdl4_prof[2] / tt, fdl4_prof[3] / tt, fdl4_prof[5], fdl4_prof[4]); }
#endif
      printf("\n"); }
    return 0;
}
