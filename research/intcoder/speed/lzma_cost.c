/* lzma_cost.c - LZMA1 ("alone" container) decoder reporting per-bit costs.
 * Plain C99, libc + libm only. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#define KBM_TOTAL 2048          /* 1 << 11 */
#define K_TOP (1u<<24)          /* range normalisation floor */
#define K_MIN_LEN 2
#define NSTATES 12
#define NLITSTATES 7
#define NPROB 768               /* literal sub-probs per context */

enum { C_IS_MATCH, C_LIT, C_LIT_MATCHED, C_IS_REP, C_REP_SEL,
       C_LEN, C_REP_LEN, C_DIST_SLOT, C_DIST_EXTRA, C_DIST_ALIGN, NCAT };
static const char *CATNAMES[NCAT] = { "is_match","lit","lit_matched","is_rep",
    "rep_sel","len","rep_len","dist_slot","dist_extra","dist_align" };

enum { K_LITERAL, K_LIT_MATCHED, K_MATCH, K_SHORTREP,
       K_REP0, K_REP1, K_REP2, K_REP3, NKIND };
static const char *KINDNAMES[NKIND] = { "literal","literal_matched","match",
    "shortrep","rep0","rep1","rep2","rep3" };

enum { CL_ALIGNED1, CL_ALIGNED2, CL_ALIGNED3, CL_RAGGED, CL_DISTNOT, NCLASS };
static const char *CLASSNAMES[NCLASS] = { "aligned_1","aligned_2","aligned_3plus",
    "ragged_dist_ok","dist_not_multiple" };

static double g_cost[NCAT];     /* per-category bits */
static double g_total;          /* sum of all modelled bits */

/* ---------------- range decoder ---------------- */
typedef struct { const unsigned char *buf; size_t len, pos; uint32_t range, code; } RD;

static int rd_byte(RD *r) {
    if (r->pos < r->len) return r->buf[r->pos++];
    r->pos++; return 0;         /* past end: pad with zero */
}
static void rd_norm(RD *r) {
    while (r->range < K_TOP) { r->range <<= 8; r->code = (r->code << 8) | (unsigned)rd_byte(r); }
}

static int dec_bit(RD *r, uint16_t *prob, int cat) {
    uint32_t p = *prob;
    uint32_t bound = (r->range >> 11) * p;
    int bit;
    double pval;
    if (r->code < bound) {
        r->range = bound; bit = 0; pval = (double)p / KBM_TOTAL;
        *prob = (uint16_t)(p + ((KBM_TOTAL - p) >> 5));
    } else {
        r->code -= bound; r->range -= bound; bit = 1; pval = (double)(KBM_TOTAL - p) / KBM_TOTAL;
        *prob = (uint16_t)(p - (p >> 5));
    }
    rd_norm(r);
    { double c = -log2(pval); g_cost[cat] += c; g_total += c; }
    return bit;
}

static int dec_direct(RD *r, int cat) {   /* raw bit, cost exactly 1 */
    int bit = 0;
    r->range >>= 1;
    if (r->code >= r->range) { r->code -= r->range; bit = 1; }
    rd_norm(r);
    g_cost[cat] += 1.0; g_total += 1.0;
    return bit;
}

/* forward bit-tree (numBits, probs sized 1<<numBits) */
static unsigned bit_tree(RD *r, uint16_t *probs, int numBits, int cat) {
    unsigned symbol = 1; int i;
    for (i = 0; i < numBits; i++) { symbol = (symbol << 1) | (unsigned)dec_bit(r, probs + symbol, cat); }
    return symbol - (1u << numBits);
}

/* reverse bit-tree: bits read LSB-first; prob index tracks emitted bits; result un-reversed */
static unsigned reverse_tree(RD *r, uint16_t *probs, int numBits, int cat) {
    unsigned symbol = 1, result = 0; int i;
    for (i = 0; i < numBits; i++) {
        unsigned bit = (unsigned)dec_bit(r, probs + symbol, cat);
        symbol = (symbol << 1) | bit;
        result |= bit << i;
    }
    return result;
}

/* ---------------- length coder ---------------- */
typedef struct { uint16_t choice, choice2; uint16_t low[16][8]; uint16_t mid[16][8]; uint16_t high[256]; } LenCoder;
static void len_init(LenCoder *l) {
    int i,j; memset(l, 0, sizeof *l);
    l->choice = l->choice2 = KBM_TOTAL/2;
    for(i=0;i<16;i++){ for(j=0;j<8;j++){ l->low[i][j]=KBM_TOTAL/2; l->mid[i][j]=KBM_TOTAL/2; } }
    for(i=0;i<256;i++) l->high[i]=KBM_TOTAL/2;
}
static unsigned decode_len(RD *r, LenCoder *l, unsigned pos_state, int cat) {
    if (!dec_bit(r, &l->choice, cat))
        return bit_tree(r, l->low[pos_state], 3, cat);
    if (!dec_bit(r, &l->choice2, cat))
        return 8 + bit_tree(r, l->mid[pos_state], 3, cat);
    return 16 + bit_tree(r, l->high, 8, cat);
}

/* ---------------- probability tables ---------------- */
typedef struct {
    uint16_t is_match[NSTATES][16];
    uint16_t is_rep[NSTATES];
    uint16_t is_rep_g0[NSTATES];
    uint16_t is_rep_g1[NSTATES];
    uint16_t is_rep_g2[NSTATES];
    uint16_t is_rep0_long[NSTATES][16];
    uint16_t dist_slot[4][64];
    uint16_t pos_dec[10][32];   /* reverse trees slots 4..13 */
    uint16_t align[16];
    uint16_t *lit;
    LenCoder len_coder, rep_len_coder;
} Probs;

/* ---------------- output buffer ---------------- */
typedef struct { unsigned char *p; size_t len, cap; } Buf;
static void buf_put(Buf *b, unsigned char c) {
    if (b->len == b->cap) { b->cap = b->cap ? b->cap*2 : 1<<16; b->p = realloc(b->p, b->cap); if(!b->p){fprintf(stderr,"oom\n");exit(1);} }
    b->p[b->len++] = c;
}

static uint16_t *alloc_probs(size_t n) {
    uint16_t *a = malloc(n * sizeof(uint16_t)); if(!a){fprintf(stderr,"oom\n");exit(1);}
    size_t i; for (i=0;i<n;i++) a[i]=KBM_TOTAL/2; return a;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <file.lzma> <original> [unit]\n", argv[0]); return 1; }
    int unit = 4;
    if (argc >= 4) { unit = atoi(argv[3]); if (unit < 1) unit = 1; }

    /* read compressed file */
    FILE *f = fopen(argv[1], "rb"); if (!f) { fprintf(stderr,"cannot open %s\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long clen = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *cdata = malloc((size_t)clen + 64); if(!cdata){fprintf(stderr,"oom\n");return 1;}
    if (fread(cdata, 1, (size_t)clen, f) != (size_t)clen) { fclose(f); fprintf(stderr,"read error\n"); return 1; }
    fclose(f);

    /* read original file */
    FILE *fo = fopen(argv[2], "rb"); if (!fo) { fprintf(stderr,"cannot open %s\n", argv[2]); return 1; }
    fseek(fo, 0, SEEK_END); long olen = ftell(fo); fseek(fo, 0, SEEK_SET);
    unsigned char *odata = malloc((size_t)olen + 1); if(!odata){fprintf(stderr,"oom\n");return 1;}
    if (olen > 0 && fread(odata, 1, (size_t)olen, fo) != (size_t)olen) { fclose(fo); fprintf(stderr,"read error\n"); return 1; }
    fclose(fo);

    /* header */
    if (clen < 13) { fprintf(stderr,"damaged stream: short header\n"); return 1; }
    unsigned prop = cdata[0];
    int lc = (int)(prop % 9);
    int lp = (int)((prop / 9) % 5);
    int pb = (int)((prop / 45) % 5);
    if (prop >= 9*5*5) { fprintf(stderr,"damaged stream: bad props\n"); return 1; }
    uint32_t dict = (uint32_t)cdata[1] | ((uint32_t)cdata[2]<<8) | ((uint32_t)cdata[3]<<16) | ((uint32_t)cdata[4]<<24);
    uint64_t usize = 0; { int i; for(i=0;i<8;i++) usize |= (uint64_t)cdata[5+i] << (8*i); }
    int size_known = !(usize == UINT64_MAX);

    /* raw stream */
    const unsigned char *stream = cdata + 13;
    size_t slen = (size_t)clen - 13;
    /* pad with zeros for reads past end */
    memset(cdata + clen, 0, 64);

    RD rd; rd.buf = stream; rd.len = slen; rd.pos = 0;
    /* init range coder: first byte 0, then 4 bytes code */
    rd.range = 0xFFFFFFFFu; rd.code = 0;
    (void)rd_byte(&rd);
    rd.code = ((uint32_t)rd_byte(&rd)<<24) | ((uint32_t)rd_byte(&rd)<<16) | ((uint32_t)rd_byte(&rd)<<8) | (uint32_t)rd_byte(&rd);

    Probs pb_tab; memset(&pb_tab, 0, sizeof pb_tab);
    { int s,i;
      for(s=0;s<NSTATES;s++){ for(i=0;i<16;i++){ pb_tab.is_match[s][i]=KBM_TOTAL/2; pb_tab.is_rep0_long[s][i]=KBM_TOTAL/2; }
        pb_tab.is_rep[s]=pb_tab.is_rep_g0[s]=pb_tab.is_rep_g1[s]=pb_tab.is_rep_g2[s]=KBM_TOTAL/2; }
      for(s=0;s<4;s++){ for(i=0;i<64;i++) pb_tab.dist_slot[s][i]=KBM_TOTAL/2; }
      for(s=0;s<10;s++){ for(i=0;i<32;i++) pb_tab.pos_dec[s][i]=KBM_TOTAL/2; }
      for(i=0;i<16;i++) pb_tab.align[i]=KBM_TOTAL/2;
    }
    size_t lit_states = (size_t)1 << (lc + lp);
    pb_tab.lit = alloc_probs(lit_states * NPROB);
    len_init(&pb_tab.len_coder); len_init(&pb_tab.rep_len_coder);

    unsigned pos_mask = (1u << pb) - 1u;
    unsigned lp_mask = (1u << lp) - 1u;

    Buf out; memset(&out,0,sizeof out);
    unsigned state = 0, rep0 = 1, rep1 = 1, rep2 = 1, rep3 = 1;
    int damaged = 0;

    /* accounting */
    unsigned long kind_packets[NKIND]; unsigned long kind_bytes[NKIND]; memset(kind_packets,0,sizeof kind_packets); memset(kind_bytes,0,sizeof kind_bytes);
    double *litpos_cost = calloc((size_t)unit, sizeof(double)); unsigned long *litpos_cnt = calloc((size_t)unit, sizeof(unsigned long));
    unsigned long copy_packets[2][NCLASS], copy_bytes[2][NCLASS]; double copy_cost[2][NCLASS];
    memset(copy_packets,0,sizeof copy_packets); memset(copy_bytes,0,sizeof copy_bytes); memset(copy_cost,0,sizeof copy_cost);

    int done = 0;
    while (!done) {
        if (size_known && out.len >= (size_t)usize) break;
        if (!size_known && rd.pos > rd.len + 8) { damaged = 1; break; }  /* no end marker */
        size_t pos = out.len;
        unsigned pos_state = (unsigned)(pos & pos_mask);
        double pkt_before = g_total;

        int is_match = dec_bit(&rd, &pb_tab.is_match[state][pos_state], C_IS_MATCH);

        if (!is_match) {
            /* literal */
            unsigned prev = pos ? out.p[pos-1] : 0;
            unsigned lit_state = (((unsigned)pos & lp_mask) << lc) + (prev >> (8 - lc));
            uint16_t *probs = pb_tab.lit + lit_state * NPROB;
            unsigned symbol = 1;
            int matched = (state >= NLITSTATES);
            unsigned match_byte = 0;
            int kind = matched ? K_LIT_MATCHED : K_LITERAL;
            double lit_before = g_total;
            if (matched) {
                if (rep0 == 0 || (size_t)rep0 > pos) { damaged = 1; break; }
                match_byte = out.p[pos - rep0];
                /* matched-literal loop */
                for (;;) {
                    unsigned match_bit = (match_byte >> 7) & 1u;
                    unsigned bit;
                    match_byte <<= 1;
                    bit = (unsigned)dec_bit(&rd, probs + 0x100 + (match_bit << 8) + symbol, matched ? C_LIT_MATCHED : C_LIT);
                    symbol = (symbol << 1) | bit;
                    if (match_bit != bit) {
                        while (symbol < 0x100) symbol = (symbol << 1) | (unsigned)dec_bit(&rd, probs + symbol, C_LIT_MATCHED);
                        break;
                    }
                    if (symbol >= 0x100) break;
                }
            } else {
                int cat = C_LIT;
                while (symbol < 0x100) symbol = (symbol << 1) | (unsigned)dec_bit(&rd, probs + symbol, cat);
            }
            unsigned byte = symbol & 0xFF;
            buf_put(&out, (unsigned char)byte);
            /* update state for literal */
            if (state < 4) state = 0; else if (state < 10) state -= 3; else state -= 6;

            kind_packets[kind]++; kind_bytes[kind]++;
            { size_t k = (pos % (size_t)unit); litpos_cnt[k]++; litpos_cost[k] += g_total - lit_before; }
            (void)pkt_before;
            continue;
        }

        /* match packet */
        int is_rep = dec_bit(&rd, &pb_tab.is_rep[state], C_IS_REP);
        int kind = -1, newdist = 0;
        unsigned len = 0, dist = 0;

        if (!is_rep) {
            /* new distance */
            newdist = 1; kind = K_MATCH;
            len = decode_len(&rd, &pb_tab.len_coder, pos_state, C_LEN) + K_MIN_LEN;
            /* distance */
            unsigned len_state = len - K_MIN_LEN; if (len_state > 3) len_state = 3;
            unsigned slot = bit_tree(&rd, pb_tab.dist_slot[len_state], 6, C_DIST_SLOT);
            if (slot < 4) dist = slot;
            else {
                int num_direct = (int)(slot >> 1) - 1;
                dist = (2u | (slot & 1u)) << num_direct;
                unsigned extra = 0;
                if (slot < 14) {
                    extra = reverse_tree(&rd, pb_tab.pos_dec[slot - 4], num_direct, C_DIST_EXTRA);
                } else {
                    int i;
                    for (i = 0; i < num_direct - 4; i++) extra = (extra << 1) | (unsigned)dec_direct(&rd, C_DIST_EXTRA);
                    extra = (extra << 4) + reverse_tree(&rd, pb_tab.align, 4, C_DIST_ALIGN);
                }
                dist += extra;
            }
            if (dist == 0xFFFFFFFFu) {
                /* end marker: modelled match, no output; account then stop */
                double pc = g_total - pkt_before;
                kind_packets[K_MATCH]++; /* produces no bytes */
                /* classify end marker? it is a match; produce 0 bytes */
                { copy_packets[0][CL_DISTNOT]++; copy_bytes[0][CL_DISTNOT] += 0; copy_cost[0][CL_DISTNOT] += pc; }
                /* mark literal-is-match note irrelevant */
                done = 1;
                break;
            }
            /* LZMA encodes distance-1; convert to actual distance */
            dist = dist + 1;
            /* shift repeat distances */
            rep3 = rep2; rep2 = rep1; rep1 = rep0; rep0 = dist;
            state = (state < NLITSTATES) ? 7 : 10;
        } else {
            int is_rep_g0 = dec_bit(&rd, &pb_tab.is_rep_g0[state], C_REP_SEL);
            if (!is_rep_g0) {
                int is_rep0_long = dec_bit(&rd, &pb_tab.is_rep0_long[state][pos_state], C_REP_SEL);
                if (!is_rep0_long) {
                    /* shortrep */
                    kind = K_SHORTREP; len = 1; dist = rep0;
                    state = (state < NLITSTATES) ? 9 : 11;
                } else {
                    kind = K_REP0; dist = rep0;
                    len = decode_len(&rd, &pb_tab.rep_len_coder, pos_state, C_REP_LEN) + K_MIN_LEN;
                    state = (state < NLITSTATES) ? 8 : 11;
                }
            } else {
                int is_rep_g1 = dec_bit(&rd, &pb_tab.is_rep_g1[state], C_REP_SEL);
                unsigned dist_old;
                if (!is_rep_g1) { kind = K_REP1; dist_old = rep1; }
                else {
                    int is_rep_g2 = dec_bit(&rd, &pb_tab.is_rep_g2[state], C_REP_SEL);
                    if (!is_rep_g2) { kind = K_REP2; dist_old = rep2; }
                    else { kind = K_REP3; dist_old = rep3; rep3 = rep2; }
                    rep2 = rep1;
                }
                rep1 = rep0; rep0 = dist_old;
                dist = rep0;
                len = decode_len(&rd, &pb_tab.rep_len_coder, pos_state, C_REP_LEN) + K_MIN_LEN;
                state = (state < NLITSTATES) ? 8 : 11;
            }
        }

        /* validate & copy */
        if (rep0 == 0 || (size_t)rep0 > pos) { damaged = 1; break; }
        { size_t i;
          for (i = 0; i < len; i++) { unsigned char c = out.p[out.len - rep0]; buf_put(&out, c); } }

        /* accounting */
        { double pc = g_total - pkt_before;
          int k = kind; kind_packets[k]++; kind_bytes[k] += len;
          int newrep = newdist ? 0 : 1;
          unsigned start = (unsigned)(pos);
          int cl;
          if ((dist % (unsigned)unit) != 0) cl = CL_DISTNOT;
          else if ((start % (unsigned)unit) == 0 && len == (unsigned)unit) cl = CL_ALIGNED1;
          else if ((start % (unsigned)unit) == 0 && len == 2u*(unsigned)unit) cl = CL_ALIGNED2;
          else if ((start % (unsigned)unit) == 0 && (len % (unsigned)unit) == 0 && len >= 3u*(unsigned)unit) cl = CL_ALIGNED3;
          else cl = CL_RAGGED;
          copy_packets[newrep][cl]++; copy_bytes[newrep][cl] += len; copy_cost[newrep][cl] += pc; }
    }

    if (damaged) { fprintf(stderr, "damaged stream\n"); return 1; }

    /* compare with original */
    size_t n = out.len;
    size_t off = (size_t)-1;
    { size_t i, lim = n < (size_t)olen ? n : (size_t)olen;
      for (i = 0; i < lim; i++) if (out.p[i] != odata[i]) { off = i; break; }
      if (off == (size_t)-1 && n != (size_t)olen) off = lim; }
    int ok = (off == (size_t)-1);
    if (ok) printf("DECODE OK %zu bytes\n", n);
    else { printf("DECODE MISMATCH at %zu\n", off); }
    printf("PROPS lc=%d lp=%d pb=%d dict=%u\n", lc, lp, pb, (unsigned)dict);


    if (ok) {
        int i, k;
        for (i = 0; i < NCAT; i++) printf("COST %s %.1f\n", CATNAMES[i], g_cost[i]);
        for (k = 0; k < NKIND; k++) printf("COUNT %s %lu %lu\n", KINDNAMES[k], kind_packets[k], kind_bytes[k]);
        for (k = 0; k < unit; k++) printf("LITPOS %d %lu %.1f\n", k, litpos_cnt[k], litpos_cost[k]);
        for (i = 0; i < 2; i++) { int cl; const char *nr = i ? "rep" : "new";
            for (cl = 0; cl < NCLASS; cl++)
                printf("COPY %s %s %lu %lu %.1f\n", nr, CLASSNAMES[cl], copy_packets[i][cl], copy_bytes[i][cl], copy_cost[i][cl]); }
        long stream_bits = 8L * ((long)clen - 13);
        printf("TOTAL modelled %.1f stream %ld\n", g_total, stream_bits);
    }

    free(out.p); free(cdata); free(odata); free(pb_tab.lit); free(litpos_cost); free(litpos_cnt);
    return ok ? 0 : 1;
}
