"""planes, second pass: encoder writes the raw bits of three values per store; decoder reads k and the mask from one table."""
import sys
T = sys.argv[1]
s = open(T, newline="").read().replace("\r\n", "\n")
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
rep('''        for (i = 0; i < n; i++) {
            uint32_t z = z32[i]; unsigned k = kt[cx[i]]; uint32_t q = z >> k; q = q > 254 ? 255 : q;
            sym[i] = (uint8_t)q; hs[i & 3][0][q]++;
            if (q == 255) { if (ne == emax) return 0; esc[ne++] = z; }
            acc |= (uint64_t)(z & ((1u << k) - 1)) << nb; nb += k; memcpy(rawb + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
        }
''', '''/* one value: its coded byte, and its low k bits appended to the bit buffer (k <= 16, so three values fit before a store) */
#define PL_STEP(I) do { uint32_t z = z32[I]; unsigned k = kt[cx[I]]; uint32_t q = z >> k; q = q > 254 ? 255 : q; \\
            sym[I] = (uint8_t)q; hs[(I) & 3][0][q]++; \\
            if (q == 255) { if (ne == emax) return 0; esc[ne++] = z; } \\
            acc |= (uint64_t)(z & ((1u << k) - 1)) << nb; nb += k; } while (0)
        for (i = 0; i + 3 <= n; i += 3) { PL_STEP(i); PL_STEP(i + 1); PL_STEP(i + 2); memcpy(rawb + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; }
        for (; i < n; i++) { PL_STEP(i); memcpy(rawb + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; }
#undef PL_STEP
''')
rep("uint32_t *restrict z32 = (uint32_t *)S->tmp, p2[256], mk[256], ne, rl;", "uint32_t *restrict z32 = (uint32_t *)S->tmp, km[256], ne, rl;      /* km: mask of k bits << 8 | k */")
rep("for (c = 0; c < 256; c++) { if (kt[c] > 16) return 1; p2[c] = 1u << kt[c]; mk[c] = p2[c] - 1; }", "for (c = 0; c < 256; c++) { if (kt[c] > 16) return 1; km[c] = ((1u << kt[c]) - 1) << 8 | kt[c]; }")
rep("if (!g) { unsigned e = (rd16(R, i) >> 7) & 255, k = kt[e]; uint32_t w; if (pos + k > lim) return 1; memcpy(&w, raw + (pos >> 3), 4); z32[i] = (uint32_t)sym[i] * p2[e] + ((w >> (pos & 7)) & mk[e]); pos += k; i++; continue; }",
    "if (!g) { uint32_t v = km[(rd16(R, i) >> 7) & 255], mk = v >> 8, w; if (pos + (v & 255) > lim) return 1; memcpy(&w, raw + (pos >> 3), 4); z32[i] = (uint32_t)sym[i] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; i++; continue; }")
rep("for (end = i + g; i < end; i++) { unsigned e = (rd16(R, i) >> 7) & 255; uint32_t w; memcpy(&w, raw + (pos >> 3), 4); z32[i] = (uint32_t)sym[i] * p2[e] + ((w >> (pos & 7)) & mk[e]); pos += kt[e]; }",
    "for (end = i + g; i < end; i++) { uint32_t v = km[(rd16(R, i) >> 7) & 255], mk = v >> 8, w; memcpy(&w, raw + (pos >> 3), 4); z32[i] = (uint32_t)sym[i] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; }")
open(T, "w", newline="\n").write(s); print("second pass applied")
