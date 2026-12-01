"""optimal length-limited prefix code lengths (package-merge) instead of Huffman + repair heuristics"""
D = "C:/tmp/industry/checkpoints/src/"
m = open(D + "fdl4.c").read()
a = m.index("static uint64_t huff_lengths("); b = m.index("static inline uint32_t bitrev(")
new = '''typedef struct { uint64_t w; int16_t a, b; } PMItem;       /* b < 0: leaf with symbol a; otherwise a package of items a and b of the level below */
static void pm_count(PMItem lv[][2 * NS], int level, int idx, uint8_t *len)
{
    const PMItem *it = &lv[level][idx];
    if (it->b < 0) len[it->a]++; else { pm_count(lv, level - 1, it->a, len); pm_count(lv, level - 1, it->b, len); }
}
/* optimal code lengths under a length limit (package-merge, Larmore & Hirschberg). Whole numbers only; ties are broken by symbol
   order, so every machine gets the same lengths. Returns the coded size in bits. */
static uint64_t huff_lengths(const uint32_t *h, int ns, int maxlen, uint8_t *len)
{
    PMItem lv[HMAXS][2 * NS]; int cnt[HMAXS], leaf[NS], n = 0, s, i, j, L; uint64_t bits = 0;
    for (s = 0; s < ns; s++) { len[s] = 0; if (h[s]) leaf[n++] = s; }
    if (!n) return 0;
    if (n == 1) { len[leaf[0]] = 1; return h[leaf[0]]; }
    for (i = 1; i < n; i++) { int v = leaf[i]; for (j = i; j > 0 && h[leaf[j - 1]] > h[v]; j--) leaf[j] = leaf[j - 1]; leaf[j] = v; }      /* stable sort by count */
    for (L = 0; L < maxlen; L++) {
        int np = L ? cnt[L - 1] / 2 : 0, il = 0, ip = 0, k = 0;
        while (il < n || ip < np) {
            uint64_t wp = ip < np ? lv[L - 1][2 * ip].w + lv[L - 1][2 * ip + 1].w : 0;
            if (il < n && (ip >= np || h[leaf[il]] <= wp)) { lv[L][k].w = h[leaf[il]]; lv[L][k].a = (int16_t)leaf[il]; lv[L][k].b = -1; il++; }
            else { lv[L][k].w = wp; lv[L][k].a = (int16_t)(2 * ip); lv[L][k].b = (int16_t)(2 * ip + 1); ip++; }
            k++;
        }
        cnt[L] = k;
    }
    for (i = 0; i < 2 * n - 2; i++) pm_count(lv, maxlen - 1, i, len);
    for (s = 0; s < ns; s++) bits += (uint64_t)h[s] * len[s];
    return bits;
}
'''
m = m[:a] + new + m[b:]
open(D + "fdl4.c", "w").write(m); print("ok")
