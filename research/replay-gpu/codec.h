/* Gradient stream shared by the CUDA encoder/decoder and the C decoder.
 * A chunk holds CHUNK values and starts on a 32-bit word. Per value: exponent code; for exponent 0 one flag bit (0 = +0,
 * 1 = 32 raw bits follow); otherwise sign, a code for the number of trailing zero mantissa bits, and the mantissa bits
 * above the lowest set bit. BF16 values, their sums over micro-batches and full FP32 values share this one form.
 * A chunk of +0 only takes no space. Codes are canonical, first bit in the lowest position (stored reversed). */
#define CHUNK 1024
#define LE 11
#define LT 8
#define ZM 23      /* symbol for an all-zero mantissa */
typedef unsigned int u32; typedef unsigned long long u64;

HD u64 mix(u32 x, u64 i) {
    u64 z = ((u64)x << 32 | (u32)i) + 0x9e3779b97f4a7c15ull * (i + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31);
}
/* table entries: code | length << 16 */
HD int value_bits(u32 x, const u32 *te, const u32 *tt, int tz) {
    u32 e = x >> 23 & 255, m = x & 0x7fffff; int n = te[e] >> 16;
    if (!e) return n + 1 + (x ? 32 : 0);
    return n + 1 + (tt[m ? tz : ZM] >> 16) + (m ? 22 - tz : 0);
}
/* decode one value. acc holds at least 32 valid bits on entry when available. Lookup entries: symbol | length << 8 */
#define NEED(k) while (have < (k)) { acc |= (u64)(pos < end ? src[pos] : 0) << have; pos++; have += 32; }
#define TAKE(k) (acc >>= (k), have -= (k))
