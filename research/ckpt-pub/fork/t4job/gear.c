/* Xet content-defined chunking (docs/xet/chunking): gearhash h = (h << 1) + TABLE[b]; boundary when size >= 8 KiB and
   (h & 0xFFFF000000000000) == 0, or size >= 128 KiB; h reset after a boundary. usage: gear table.txt file > ends (text) */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
int main(int argc, char **argv) {
    uint64_t T[256]; FILE *t = fopen(argv[1], "r"); int i;
    for (i = 0; i < 256; i++) if (fscanf(t, "%llx", (unsigned long long *)&T[i]) != 1) { fprintf(stderr, "table\n"); return 2; }
    FILE *f = fopen(argv[2], "rb"); static unsigned char buf[1 << 20]; size_t n, k; uint64_t h = 0, pos = 0, start = 0;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) for (k = 0; k < n; k++, pos++) {
        h = (h << 1) + T[buf[k]]; uint64_t size = pos + 1 - start;
        if ((size >= 8192 && (h & 0xFFFF000000000000ull) == 0) || size >= 131072) { printf("%llu\n", (unsigned long long)(pos + 1)); start = pos + 1; h = 0; } }
    if (pos > start) printf("%llu\n", (unsigned long long)pos);
    return 0; }
