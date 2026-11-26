/* fdl4_predict under the address / undefined-behaviour sanitizers: exact-size buffers, sizes around the 4096 chunk,
   every kind, with and without a floor, special values. Prints a checksum that must be the same on every machine. */
#include "fdl4.c"
#include <stdio.h>
int main(void)
{
    static const size_t sizes[] = { 0, 1, 2, 4095, 4096, 4097, 8192, 100001 };
    uint64_t sum = 0; size_t si, i; int kind, st, fl; uint32_t rs = 12345u;
    for (si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        size_t n = sizes[si]; float *r = (float *)malloc(n ? n * 4 : 1), *o = (float *)malloc(n ? n * 4 : 1);
        for (i = 0; i < n; i++) { uint32_t u; rs = rs * 1664525u + 1013904223u; u = rs; if (i % 97 == 0) u = 0; if (i % 101 == 1) u = 0x7F800000u; if (i % 103 == 2) u = 0x7FC12345u; if (i % 107 == 3) u = 0x00000007u; memcpy(&r[i], &u, 4); }
        for (kind = 0; kind < 3; kind++) for (st = 1; st <= 64; st = st * 4 + 1) for (fl = 0; fl < 2; fl++) {
            double c = kind == 0 ? 0.9987654321 : kind == 1 ? (double)0.999f : (double)0.1f;
            if (fdl4_predict(kind, r, o, n, c, st, fl, 1e-8f)) { printf("REJECTED kind %d\n", kind); return 1; }
            sum = sum * 1099511628211ULL + fdl4_hash64(o, n * 4) + (uint64_t)kind + (uint64_t)st * 7u + (uint64_t)fl * 13u;
        }
        free(r); free(o);
    }
    if (!fdl4_predict(3, &sum, &sum, 1, 0.5, 1, 0, 0) || !fdl4_predict(1, &sum, &sum, 1, 0.5, 0, 0, 0)) { printf("BAD ARGUMENTS ACCEPTED\n"); return 1; }
    printf("fdl4_predict: 8 sizes x 3 kinds x 4 step counts x floor on/off, checksum %016llx\n", (unsigned long long)sum);
    return 0;
}
