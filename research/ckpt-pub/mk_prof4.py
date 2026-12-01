s = open("C:/tmp/ckpt-pub/prof3.py").read()
a = '#include <x86intrin.h>\\nstatic unsigned long long pt_acc[16], pt_last;'
assert s.count(a) == 1, s.count(a)
s = s.replace(a, '#include <time.h>\\nstatic unsigned long long pt_now(void) { struct timespec ts_; clock_gettime(CLOCK_MONOTONIC, &ts_); return (unsigned long long)ts_.tv_sec * 1000000000ull + (unsigned long long)ts_.tv_nsec; }\\nstatic unsigned long long pt_acc[16], pt_last;')
b = "unsigned long long now_ = __rdtsc();"
assert s.count(b) == 1
s = s.replace(b, "unsigned long long now_ = pt_now();").replace("ticks per value", "ns per value")
open("C:/tmp/ckpt-pub/payload/prof4.py", "w", newline="\n").write(s); print("portable profiler script written")
