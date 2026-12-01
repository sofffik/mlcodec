import sys
C = sys.argv[1]
m = open(C, newline="").read().replace("\r\n", "\n")
a = '''#include <immintrin.h>
#define PL_X86 1             /* AVX2 / BMI2 builds of a few loops, chosen at run time; FDL4_SCALAR=1 in the environment turns them off */
static int pl_cpu_state = -1;
static int pl_cpu(void)
{
    int v = __atomic_load_n(&pl_cpu_state, __ATOMIC_RELAXED);
    if (v < 0) { __builtin_cpu_init(); v = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2") && !getenv("FDL4_SCALAR"); __atomic_store_n(&pl_cpu_state, v, __ATOMIC_RELAXED); }
    return v;
}
'''
b = '''#include <immintrin.h>
#include <cpuid.h>
#define PL_X86 1             /* AVX2 / BMI2 builds of a few loops, chosen at run time; FDL4_SCALAR=1 in the environment turns them off */
static int pl_cpu_state = -1;
/* AVX2 and BMI2 present, and the operating system saves the wide registers (CPUID directly: no run-time library needed) */
static int pl_detect(void)
{
    unsigned a, b, c, d, lo, hi;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27)) || !(c & (1u << 28))) return 0;      /* OSXSAVE, AVX */
    __asm__ volatile (".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));                      /* xgetbv */
    (void)hi; if ((lo & 6) != 6) return 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b & (1u << 5)) && (b & (1u << 8));                                                      /* AVX2, BMI2 */
}
static int pl_cpu(void)
{
    int v = __atomic_load_n(&pl_cpu_state, __ATOMIC_RELAXED);
    if (v < 0) { v = pl_detect() && !getenv("FDL4_SCALAR"); __atomic_store_n(&pl_cpu_state, v, __ATOMIC_RELAXED); }
    return v;
}
FDL4_API int fdl4_cpu_level(void);
'''
assert m.count(a) == 1
m = m.replace(a, b)
a2 = "FDL4_API uint64_t fdl4_hash64(const void *data, size_t len) { return hash64((const uint8_t *)data, len); }\n"
assert m.count(a2) == 1
m = m.replace(a2, a2 + "#if defined(PL_X86)\nFDL4_API int fdl4_cpu_level(void) { return pl_cpu(); }       /* 1 = the AVX2 / BMI2 loops are in use */\n#else\nFDL4_API int fdl4_cpu_level(void) { return 0; }\n#endif\n")
m = m.replace("FDL4_API int fdl4_cpu_level(void);\n", "")
a3 = '    printf("bytes=%zu pct=%.2f enc_MBps=%.0f dec_MBps=%.0f threads=%d code_hash=%016llx BIT-EXACT\\n",'
assert m.count(a3) == 1, m.count(a3)
m = m.replace(a3, '    printf("bytes=%zu pct=%.2f enc_MBps=%.0f dec_MBps=%.0f threads=%d cpu=%d code_hash=%016llx BIT-EXACT\\n",')
a4 = "           len, 100.0 * len / nb, nb / 1e6 / te, nb / 1e6 / td, threads,\n"
assert m.count(a4) == 1
m = m.replace(a4, "           len, 100.0 * len / nb, nb / 1e6 / te, nb / 1e6 / td, threads, fdl4_cpu_level(),\n")
open(C, "w", newline="\n").write(m); print("CPU detection without the run-time library")
