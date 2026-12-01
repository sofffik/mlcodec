"""Mixed-width wrapper, kind 4: the low half of a value comes from a small dictionary.
Kind 1 is the special case 'dictionary = {0}'. Catches 16-bit-origin weights that went through a few deterministic
float32 operations (weight decay on rows the training never touched) and other data with few distinct low halves."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)

rep("                 uint8_t *mixA, *mixB, *bmA, *bmB; } Scratch;      /* mix*, bm*: values and bitmaps of the zero / mixed-width wrappers */",
    "                 uint8_t *mixA, *mixB, *bmA, *bmB;                 /* mix*, bm*: values and bitmaps of the zero / mixed-width wrappers */\n"
    "                 uint8_t *ix, *dmap; uint32_t *dh; } Scratch;      /* ix: dictionary indices; dmap, dh: the encoder's map and histogram of low halves */")

rep("free(S->mixA); free(S->mixB); free(S->bmA); free(S->bmB);", "free(S->mixA); free(S->mixB); free(S->bmA); free(S->bmB); free(S->ix); free(S->dmap); free(S->dh);")
rep("    ok = S->sym && S->n16t && S->n16r && S->tmp && S->mixA && S->mixB && S->bmA && S->bmB;\n",
    "    S->ix = (uint8_t *)malloc(c + 64); S->dmap = NULL; S->dh = NULL;\n"
    "    ok = S->sym && S->n16t && S->n16r && S->tmp && S->mixA && S->mixB && S->bmA && S->bmB && S->ix;\n")
rep("        ok = ok && S->cx && S->words && r->buf;\n",
    "        S->dmap = (uint8_t *)malloc(65536); S->dh = (uint32_t *)malloc(65536 * sizeof(uint32_t));\n"
    "        ok = ok && S->cx && S->words && r->buf && S->dmap && S->dh;\n")

rep("static size_t enc_vals16(Scratch *S, const uint8_t *V, size_t n, uint8_t *out, int zdone)\n", r'''/* ---- low halves from a dictionary (mixed-width wrapper, kind 4) ----
   Which low halves are common in this block? First a look at about 4096 values: do low halves repeat far more often
   than chance allows? Only then a histogram over the 64-of-1024 sample (every value of a small block). A low half
   enters the dictionary when it holds at least 1/2048 of the sample and six hits; the 255 most frequent are kept.
   Returns the number of entries (0: not worth it), D sorted ascending, S->dmap[low half] = index + 1 or 0, and the
   sample's size and the part of it the dictionary covers. */
#define DICT_MAX 255
#define DICT_CAND 4096
typedef struct { uint32_t cnt; uint16_t val; } DictCand;
static int dict_by_count(const void *a, const void *b)
{
    const DictCand *x = (const DictCand *)a, *y = (const DictCand *)b;
    if (x->cnt != y->cnt) return x->cnt < y->cnt ? 1 : -1;
    return x->val < y->val ? -1 : x->val > y->val;
}
static int dict_by_value(const void *a, const void *b) { const DictCand *x = (const DictCand *)a, *y = (const DictCand *)b; return x->val < y->val ? -1 : x->val > y->val; }
static int dict_build(Scratch *S, const uint8_t *restrict V, size_t n, uint16_t *D, size_t *cov, size_t *ns)
{
    uint32_t *restrict hg = S->dh, u, thr; uint8_t *restrict map = S->dmap; DictCand cand[DICT_CAND];
    size_t st = n / 4096 ? n / 4096 : 1, c = 0, dup = 0, tot = 0, sum = 0, b, i, lim; int nc = 0, nd, k;
    memset(map, 0, 65536);
    for (i = 0; i < n && c < 4096; i += st, c++) { memcpy(&u, V + 4 * i, 4); dup += map[u & 0xFFFFu]; map[u & 0xFFFFu] = 1; }
    if (dup < c / 32 + ((c * c) >> 16) + 4) return 0;                       /* chance alone gives about c*c/131072 repeats */
    memset(hg, 0, 65536 * sizeof(uint32_t));
    if (n < SCAN_MIN) { for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); hg[u & 0xFFFFu]++; } tot = n; }
    else for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); hg[u & 0xFFFFu]++; } tot += 64; }
    thr = (uint32_t)(tot >> 11); if (thr < 6) thr = 6;
    for (i = 0; i < 65536; i++) if (hg[i] >= thr && nc < DICT_CAND) { cand[nc].cnt = hg[i]; cand[nc].val = (uint16_t)i; nc++; }
    if (!nc) return 0;
    if (nc > DICT_MAX) qsort(cand, (size_t)nc, sizeof(DictCand), dict_by_count);
    nd = nc > DICT_MAX ? DICT_MAX : nc;
    qsort(cand, (size_t)nd, sizeof(DictCand), dict_by_value);
    memset(map, 0, 65536); lim = (size_t)nd;
    for (k = 0; (size_t)k < lim; k++) { D[k] = cand[k].val; map[cand[k].val] = (uint8_t)(k + 1); sum += cand[k].cnt; }
    *cov = sum; *ns = tot; return nd;
}
static size_t enc_vals16(Scratch *S, const uint8_t *V, size_t n, uint8_t *out, int zdone)
''')

rep("        kind = l >= h ? 1 : 3;\n        if ((l >= h ? l : h) * 26 >= n) {                                   /* a 16-bit value coded as 32-bit wastes about 13 bits */\n",
r'''        {                                                                   /* low halves from a dictionary: when it covers clearly more than plain 16-bit values do */
            uint16_t D[DICT_MAX]; size_t cov = 0, ns = 1, lh = l >= h ? l : h; int nd = dict_build(S, V, n, D, &cov, &ns), k;
            if (nd && (uint64_t)cov * 26 >= ns && (uint64_t)cov * n * 4 > (uint64_t)lh * ns * 5) {
                size_t ka = 0, kb = 0, lp; uint32_t n32, l32; uint8_t *restrict bm = S->bmB, *restrict b32 = S->mixB, *restrict ix = S->ix; uint16_t *restrict a16 = S->n16t;
                const uint8_t *restrict map = S->dmap;
                memset(bm, 0, (n + 7) / 8);
                for (i = 0; i < n; i++) {
                    uint32_t id, nar; memcpy(&u, V + 4 * i, 4); id = map[u & 0xFFFFu]; nar = (uint32_t)(id != 0);
                    a16[ka] = (uint16_t)(u >> 16); ix[ka] = (uint8_t)(id - 1u); memcpy(b32 + 4 * kb, &u, 4); bm[i >> 3] |= (uint8_t)(nar << (i & 7)); ka += nar; kb += !nar;
                }
                if (ka * 26 >= n) {                                         /* the whole block agrees with the sample */
                    n32 = (uint32_t)ka; out[o++] = 10; out[o++] = 4; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, bm, (n + 7) / 8, out + o);
                    out[o++] = (uint8_t)nd; for (k = 0; k < nd; k++) { out[o++] = (uint8_t)(D[k] & 0xFFu); out[o++] = (uint8_t)(D[k] >> 8); }
                    lp = o; o += 4; o += enc_vals16(S, (const uint8_t *)a16, ka, out + o, 1); l32 = (uint32_t)(o - lp - 4); memcpy(out + lp, &l32, 4);
                    o += put_bytes(S, ix, ka, out + o);
                    if (kb) o += enc_block32(S, b32, NULL, kb, out + o);
                    memset(out + o, 0, 8); return o;
                }
            }
        }
        kind = l >= h ? 1 : 3;
        if ((l >= h ? l : h) * 26 >= n) {                                   /* a 16-bit value coded as 32-bit wastes about 13 bits */
''')

rep("        kind = in[1]; memcpy(&na, in + 2, 4);\n        if ((kind != 1 && kind != 3) || na < 1 || na >= n) return 1;\n",
r'''        kind = in[1]; memcpy(&na, in + 2, 4);
        if (kind == 4) {                                                    /* low halves from a dictionary; every value may be of this kind */
            uint16_t D[256]; unsigned nd, k, bad = 0; const uint8_t *restrict ix = S->ix;
            if (na < 1 || na > n) return 1;
            o = 6; if (get_bitmap(S, in + o, blen - o, &used, S->bmB, n, na)) return 1;
            o += used; if (blen - o < 1) return 1;
            nd = in[o++]; if (nd < 1 || nd > DICT_MAX || blen - o < 2 * (size_t)nd + 4) return 1;
            for (k = 0; k < nd; k++) { D[k] = (uint16_t)(in[o] | (in[o + 1] << 8)); o += 2; }
            for (; k < 256; k++) D[k] = 0;
            memcpy(&l16, in + o, 4); o += 4; if (l16 > blen - o) return 1;
            if (dec_vals16(S, in + o, l16, (uint8_t *)S->n16t, na, 1)) return 1;
            o += l16;
            if (pl_get_codes(S, in + o, blen - o, &used, S->ix, na)) return 1;
            o += used;
            for (i = 0; i < na; i++) bad |= (unsigned)(ix[i] >= nd);
            if (bad) return 1;
            if (n - na) { if (dec_block32(S, in + o, blen - o, NULL, S->mixB, n - na)) return 1; }
            else memset(S->mixB, 0, 4);
            for (i = 0; i < n; i++) {                                       /* both parts have one readable value after their last */
                uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u, w; memcpy(&w, b32 + 4 * kb, 4);
                u = ((((uint32_t)a16[ka] << 16) | D[ix[ka]]) & (0u - bit)) | (w & (bit - 1u)); memcpy(T + 4 * i, &u, 4); ka += bit; kb += !bit;
            }
            return 0;
        }
        if ((kind != 1 && kind != 3) || na < 1 || na >= n) return 1;
''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
