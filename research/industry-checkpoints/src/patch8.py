"""the compiler turned the sign handling of the 16-bit ordered-number mapping into a branch on a random bit (50% mispredicted).
Write it as a multiplication by the sign bit so no branch can be generated."""
D = "C:/tmp/industry/checkpoints/src/"
s = open(D + "fd4_tpl.bak").read()
a = "static inline int64_t FN(ordv)(uint32_t u) { ST s = (ST)(UT)u; return (int64_t)(ST)((UT)u ^ ((UT)(s >> (FD_W - 1)) & MAGMASK)); }"
b = "static inline uint32_t FN(unord)(int64_t o) { ST s = (ST)o; return (uint32_t)(UT)((UT)s ^ ((UT)(s >> (FD_W - 1)) & MAGMASK)); }"
assert a in s and b in s
s = s.replace(a, "static inline int64_t FN(ordv)(uint32_t u) { uint32_t v = u ^ (((u >> (FD_W - 1)) & 1u) * MAGMASK); return (int64_t)(ST)(UT)v; }")
s = s.replace(b, "static inline uint32_t FN(unord)(int64_t o) { uint32_t v = (uint32_t)(UT)(ST)o; return (uint32_t)(UT)(v ^ (((v >> (FD_W - 1)) & 1u) * MAGMASK)); }")
open(D + "fd4_tpl.bak", "w").write(s)
print("ok")
