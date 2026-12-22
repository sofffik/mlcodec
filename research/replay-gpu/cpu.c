/* Portable reader: gradient values of chunks [c0, c1) and the same checksum as on the GPU. */
#include <string.h>
#define HD static inline
#include "codec.h"
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
API int rg_decode(const u32 *in, long long total, const int *words, const long long *ends, long long base, const u32 *de, const u32 *dt,
                  u64 n, u64 c0, u64 c1, u32 *out) {
    for (u64 c = c0; c < c1; c++) {
        u64 i = c * CHUNK, e = i + CHUNK < n ? i + CHUNK : n;
        long long at = base + ends[c] - words[c], pos = 0, end = words[c]; u64 acc = 0; int have = 0;
        if (words[c] < 0 || at < 0 || at + end > total) return 1;
        const u32 *src = in + at;
        for (; i < e; i++) { u32 x = 0; if (end) {
#include "decode.h"
            } out[i] = x; }
        if (pos > end + 1) return 2;
    }
    return 0;
}
API u64 rg_hash(const u32 *a, u64 n) { u64 s = 0; for (u64 i = 0; i < n; i++) s += mix(a[i], i); return s; }
/* Code lengths for k <= 256 symbols, every symbol present, at most `limit` bits: Huffman on two queues, counts are
   flattened until the limit holds. */
static void lengths(const u32 *count, int k, int limit, unsigned char *len) {
    u64 c[256], w[511]; int id[256], up[511];
    for (int i = 0; i < k; i++) { c[i] = (u64)count[i] * 64; if (!c[i]) c[i] = 1; }
    for (;;) {
        for (int i = 0; i < k; i++) { int j = i; for (; j && c[id[j - 1]] > c[i]; j--) id[j] = id[j - 1]; id[j] = i; }
        for (int i = 0; i < k; i++) w[i] = c[id[i]];
        int a = 0, b = k, e = k;
        for (; e < 2 * k - 1; e++) {
            int p[2];
            for (int q = 0; q < 2; q++) p[q] = a < k && (b == e || w[a] <= w[b]) ? a++ : b++;
            w[e] = w[p[0]] + w[p[1]]; up[p[0]] = up[p[1]] = e;
        }
        int max = 0; static __thread int depth[511]; depth[2 * k - 2] = 0;
        for (int i = 2 * k - 3; i >= 0; i--) { depth[i] = depth[up[i]] + 1; if (i < k) { len[id[i]] = (unsigned char)(depth[i] > 255 ? 255 : depth[i]); if (depth[i] > max) max = depth[i]; } }
        if (max <= limit) return;
        for (int i = 0; i < k; i++) c[i] = (c[i] >> 1) + (w[2 * k - 2] >> (limit + 3)) + 1;
    }
}
/* Canonical codes with reversed bits. enc: code | length << 16, dec: symbol | length << 8. Returns 0 if the lengths are not a full code. */
static int make_codes(const unsigned char *len, int k, int limit, u32 *enc, u32 *dec) {
    u32 code = 0; u32 filled = 0;
    for (int n = 1; n <= limit; n++, code <<= 1)
        for (int s = 0; s < k; s++) if (len[s] == n) {
            u32 r = 0; for (int i = 0; i < n; i++) r |= (code >> i & 1) << (n - 1 - i);
            if (enc) enc[s] = r | (u32)n << 16;
            filled += 1u << (limit - n); if (filled > 1u << limit) return 0;
            for (u32 j = r; j < 1u << limit; j += 1u << n) dec[j] = (u32)s | (u32)n << 8;
            code++;
        }
    return filled == 1u << limit;
}
API int rg_tables(const u32 *hist, int T, unsigned char *len, u32 *enc, u32 *dec, int build) {
    for (int t = 0; t < T; t++, len += 280, dec += (1 << LE) + (1 << LT)) {
        if (build) { lengths(hist + 280 * t, 256, LE, len); lengths(hist + 280 * t + 256, 24, LT, len + 256); }
        if (!make_codes(len, 256, LE, enc ? enc + 280 * t : 0, dec) || !make_codes(len + 256, 24, LT, enc ? enc + 280 * t + 256 : 0, dec + (1 << LE))) return 1;
    }
    return 0;
}
