// Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
// Any commercial use needs a written licence (LICENSE.md).
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <thread>
#include <cstdint>
#include <cstring>

// Target only the dispatched functions, so the rest of the binary remains
// usable without AVX on older x86 processors and on non-x86 platforms.
#if defined(__x86_64__) && !defined(MLCV_NO_SIMD) && \
    ((defined(__clang__) && __clang_major__ >= 14) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 9))
#  define MLCV_X86
#  include <immintrin.h>
#endif

namespace {
struct Buffer {
    Py_buffer view{};
    ~Buffer() { if (view.obj) PyBuffer_Release(&view); }

    bool acquire(PyObject *obj, char type, bool writable = false) {
        int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(obj, &view, flags) < 0) return false;
        const char *fmt = view.format;
        if (*fmt == '=' || *fmt == '@') ++fmt;
        const int size = type == 'B' ? 1 : type == 'i' ? 4 : 2;
        if (view.ndim != 1 || view.itemsize != size || view.len < 0 || view.len % size ||
            fmt[0] != type || fmt[1] != '\0') {
            PyErr_Format(PyExc_ValueError, "expected a 1-D native buffer of type %c", type);
            return false;
        }
        return true;
    }

    bool overlaps(const Buffer &other) const {
        auto a = reinterpret_cast<std::uintptr_t>(view.buf);
        auto b = reinterpret_cast<std::uintptr_t>(other.view.buf);
        if (!view.len || !other.view.len) return false;
        return a <= b ? b - a < static_cast<std::uintptr_t>(view.len)
                      : a - b < static_cast<std::uintptr_t>(other.view.len);
    }
};

inline int ordered(std::uint16_t x) {
    return x ^ ((x >> 15) * 0x7fff);
}

// Fuse ordered differences, the four ladder counts and both checksums.
// Use memcpy for potentially unaligned buffers and preserve the low 16 bits.
PyObject *analyze(PyObject *, PyObject *args) {
    PyObject *a, *b, *dest;
    long long start;
    if (!PyArg_ParseTuple(args, "OOOL:analyze", &a, &b, &dest, &start)) return nullptr;
    Buffer base, ver, out;
    if (!base.acquire(a, 'H') || !ver.acquire(b, 'H') || !out.acquire(dest, 'h', true))
        return nullptr;
    if (start < 0 || base.view.len != ver.view.len || base.view.len != out.view.len ||
        out.overlaps(base) || out.overlaps(ver)) {
        PyErr_SetString(PyExc_ValueError,
                        "expected a nonnegative offset, equal lengths and a separate output");
        return nullptr;
    }

    auto x = static_cast<const char *>(base.view.buf);
    auto y = static_cast<const char *>(ver.view.buf);
    auto d = static_cast<char *>(out.view.buf);
    const Py_ssize_t n = base.view.len / 2;
    const Py_ssize_t first = start % 251;
    unsigned long long c1 = 0, c2 = 0, c4 = 0, c8 = 0, s1 = 0, s2 = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; ++i) {
        std::uint16_t u, v;
        std::memcpy(&u, x + 2 * i, 2);
        std::memcpy(&v, y + 2 * i, 2);
        const auto delta = static_cast<std::uint16_t>(ordered(v) - ordered(u));
        std::memcpy(d + 2 * i, &delta, 2);
        const unsigned magnitude = delta < 32768 ? delta : 65536u - delta;
        c1 += magnitude > 0;
        c2 += magnitude > 1;
        c4 += magnitude > 7;
        c8 += magnitude > 127;
        s1 += v;
        s2 += v * ((first + i) % 251 + 1);
    }
    Py_END_ALLOW_THREADS
    return Py_BuildValue("(KKKKKK)", c1, c2, c4, c8, s1, s2);
}

// Write one MLCVERS1 ladder level. Offsets count earlier escapes per 1024 values.
template<int W>
bool pack(const Buffer &d, Buffer &codes, Buffer &offsets, Buffer &rest) {
    constexpr int per = 8 / W;
    constexpr int limit = W == 1 ? 0 : W == 2 ? 1 : W == 4 ? 7 : 127;
    constexpr unsigned escape = W == 8 ? 128 : (1u << W) - 1;
    auto src = static_cast<const char *>(d.view.buf);
    auto dst = static_cast<unsigned char *>(codes.view.buf);
    auto offs = static_cast<char *>(offsets.view.buf);
    auto tail = static_cast<char *>(rest.view.buf);
    const Py_ssize_t n = d.view.len / 2, capacity = rest.view.len / 2;
    std::int32_t count = 0;
    for (Py_ssize_t i = 0; i < n; i += per) {
        if (i % 1024 == 0) std::memcpy(offs + 4 * (i / 1024), &count, 4);
        unsigned byte = 0;
        for (int j = 0; j < per && i + j < n; ++j) {
            std::int16_t x;
            std::memcpy(&x, src + 2 * (i + j), 2);
            unsigned code;
            if (x < -limit || x > limit) {
                if (count >= capacity) return false;
                std::memcpy(tail + 2 * Py_ssize_t(count), &x, 2);
                ++count;
                code = escape;
            } else {
                code = W == 1 ? 0 : W == 2 ? (x < 0 ? 2 : x) :
                       W == 4 ? x + 7 : static_cast<unsigned char>(x);
            }
            byte |= code << (j * W);
        }
        dst[i / per] = static_cast<unsigned char>(byte);
    }
    return count == capacity;
}

PyObject *pack_level(PyObject *, PyObject *args) {
    PyObject *src, *dst, *off, *tail;
    int w;
    if (!PyArg_ParseTuple(args, "OiOOO:pack_level", &src, &w, &dst, &off, &tail)) return nullptr;
    if (w != 1 && w != 2 && w != 4 && w != 8) {
        PyErr_SetString(PyExc_ValueError, "width must be 1, 2, 4 or 8");
        return nullptr;
    }
    Buffer d, codes, offsets, rest;
    if (!d.acquire(src, 'h') || !codes.acquire(dst, 'B', true) ||
        !offsets.acquire(off, 'i', true) || !rest.acquire(tail, 'h', true)) return nullptr;
    const Py_ssize_t n = d.view.len / 2, per = 8 / w;
    if (codes.view.len != (n + per - 1) / per || offsets.view.len != 4 * ((n + 1023) / 1024) ||
        rest.view.len / 2 > INT32_MAX || d.overlaps(codes) || d.overlaps(offsets) ||
        d.overlaps(rest) || codes.overlaps(offsets) || codes.overlaps(rest) || offsets.overlaps(rest)) {
        PyErr_SetString(PyExc_ValueError, "invalid ladder buffer lengths or overlap");
        return nullptr;
    }
    bool ok;
    Py_BEGIN_ALLOW_THREADS
    switch (w) {
        case 1: ok = pack<1>(d, codes, offsets, rest); break;
        case 2: ok = pack<2>(d, codes, offsets, rest); break;
        case 4: ok = pack<4>(d, codes, offsets, rest); break;
        default: ok = pack<8>(d, codes, offsets, rest);
    }
    Py_END_ALLOW_THREADS
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "incorrect ladder escape count");
        return nullptr;
    }
    Py_RETURN_NONE;
}

inline void update_weight(char *dst, int delta) {
    std::uint16_t bits;
    std::memcpy(&bits, dst, 2);
    bits = ordered(static_cast<std::uint16_t>(ordered(bits) + delta));
    std::memcpy(dst, &bits, 2);
}

// The scalar implementation builds on any platform supported by Python.
enum class Backend { Scalar, Avx2, Avx512 };

Backend detect_backend() {
#ifdef MLCV_X86
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) {
        // Packed 16-bit expansion requires VBMI2 in addition to AVX-512BW.
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vbmi2")) return Backend::Avx512;
        return Backend::Avx2;
    }
#endif
    return Backend::Scalar;
}

PyObject *simd_backend(PyObject *, PyObject *) {
    const auto level = detect_backend();
    return PyUnicode_FromString(level == Backend::Avx512 ? "avx512" :
                                level == Backend::Avx2 ? "avx2" : "scalar");
}

#ifdef MLCV_X86
// Expand 32 little-endian codes to signed bytes. Each lane contains either
// its true delta or -128, a common marker for the next exception stream.
template<int W>
__attribute__((target("avx2")))
inline __m256i expand_codes(const unsigned char *src) {
    if (W == 8)
        return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src));

    __m256i codes;
    __m128i lookup;
    if (W == 4) {
        // Move each high nibble into a separate byte in the same 16-bit lane.
        codes = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src)));
        codes = _mm256_or_si256(codes, _mm256_slli_epi16(codes, 4));
        codes = _mm256_and_si256(codes, _mm256_set1_epi8(15));
        lookup = _mm_setr_epi8(-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, -128);
    } else {
        // Split bytes into nibbles 16 bits apart, then pairs of bits 8 bits apart.
        codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(src)));
        codes = _mm256_or_si256(codes, _mm256_slli_epi32(codes, 12));
        codes = _mm256_and_si256(codes, _mm256_set1_epi16(15));
        codes = _mm256_or_si256(codes, _mm256_slli_epi16(codes, 6));
        codes = _mm256_and_si256(codes, _mm256_set1_epi8(3));
        lookup = _mm_setr_epi8(0, 1, -1, -128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lookup), codes);
}

// Count full vectors only. The scalar remainder ignores byte padding.
template<int W>
__attribute__((target("avx2,popcnt")))
Py_ssize_t count_vectors(const unsigned char *src, Py_ssize_t n) {
    Py_ssize_t hits = 0;
    if (W == 1) {
        for (Py_ssize_t i = 0; i < n; i += 64) {
            std::uint64_t mask;
            std::memcpy(&mask, src + i / 8, 8);
            hits += __builtin_popcountll(mask);
        }
    } else {
        constexpr int per = 8 / W;
        for (Py_ssize_t i = 0; i < n; i += per * 32) {
            const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i / per));
            for (int j = 0; j < per; ++j) {
                // Narrow escapes have every bit set. For 8-bit codes only
                // the single signed byte -128 escapes.
                const auto code = _mm256_set1_epi8(W == 8 ? -128 : ((1 << W) - 1) << (j * W));
                const auto part = W == 8 ? bytes : _mm256_and_si256(bytes, code);
                hits += __builtin_popcount(_mm256_movemask_epi8(_mm256_cmpeq_epi8(part, code)));
            }
        }
    }
    return hits;
}

// Expand each mask into the original lane positions using consecutive int16
// exceptions. Ordered conversion is an involution and both sums wrap at 16 bits.
template<int W, int Direction>
__attribute__((target("avx2,avx512f,avx512bw,avx512vbmi2,popcnt")))
bool apply_avx512(const unsigned char *src, const char *tail, char *dst, Py_ssize_t n,
                  Py_ssize_t available, Py_ssize_t &used) {
    for (Py_ssize_t i = 0; i < n; i += 32) {
        __m512i delta;
        __mmask32 mask;
        if (W == 1) {
            std::memcpy(&mask, src + i / 8, 4);
            if (!mask && Direction) continue;
            delta = _mm512_setzero_si512();
        } else {
            const auto bytes = expand_codes<W>(src + i / (8 / W));
            delta = _mm512_cvtepi8_epi16(bytes);
            mask = _mm512_cmpeq_epi16_mask(delta, _mm512_set1_epi16(-128));
        }
        if (mask) {
            const int count = __builtin_popcount(mask);
            if (available - used < count) return false;
            delta = _mm512_mask_expandloadu_epi16(delta, mask, tail + 2 * used);
            used += count;
        }
        if (!Direction) {
            _mm512_storeu_si512(dst + 2 * i, delta);
            continue;
        }
        auto x = _mm512_loadu_si512(dst + 2 * i);
        x = _mm512_xor_si512(x, _mm512_srli_epi16(_mm512_srai_epi16(x, 15), 1));
        x = Direction > 0 ? _mm512_add_epi16(x, delta) : _mm512_sub_epi16(x, delta);
        x = _mm512_xor_si512(x, _mm512_srli_epi16(_mm512_srai_epi16(x, 15), 1));
        _mm512_storeu_si512(dst + 2 * i, x);
    }
    return true;
}

template<int W, int Direction>
__attribute__((target("avx2,popcnt")))
bool apply_avx2(const unsigned char *src, const char *tail, char *dst, Py_ssize_t n,
                Py_ssize_t available, Py_ssize_t &used) {
    for (Py_ssize_t i = 0; i < n; i += 32) {
        unsigned mask;
        if (W == 1) {
            std::memcpy(&mask, src + i / 8, 4);
            if (!Direction) std::memset(dst + 2 * i, 0, 64);
        } else {
            // AVX2 has no masked expansion. Apply the signed bytes first,
            // then correct the -128 markers in the same cache line.
            const auto bytes = expand_codes<W>(src + i / (8 / W));
            mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, _mm256_set1_epi8(-128)));
            for (int half = 0; half < 2; ++half) {
                auto *p = reinterpret_cast<__m256i *>(dst + 2 * i + 32 * half);
                const auto b = half ? _mm256_extracti128_si256(bytes, 1) : _mm256_castsi256_si128(bytes);
                const auto delta = _mm256_cvtepi8_epi16(b);
                if (!Direction) {
                    _mm256_storeu_si256(p, delta);
                    continue;
                }
                auto x = _mm256_loadu_si256(p);
                x = _mm256_xor_si256(x, _mm256_srli_epi16(_mm256_srai_epi16(x, 15), 1));
                x = Direction > 0 ? _mm256_add_epi16(x, delta) : _mm256_sub_epi16(x, delta);
                x = _mm256_xor_si256(x, _mm256_srli_epi16(_mm256_srai_epi16(x, 15), 1));
                _mm256_storeu_si256(p, x);
            }
        }
        while (mask) {
            if (used == available) return false;
            char *slot = dst + 2 * (i + __builtin_ctz(mask));
            std::int16_t value;
            std::memcpy(&value, tail + 2 * used, 2);
            ++used;
            if (Direction) update_weight(slot, Direction * (value + (W == 1 ? 0 : 128)));
            else std::memcpy(slot, &value, 2);
            mask &= mask - 1;
        }
    }
    return true;
}
#endif

template<int W>
Py_ssize_t count_escapes(const unsigned char *src, Py_ssize_t n, Backend backend) {
    constexpr int per = 8 / W, mask = (1 << W) - 1, escape = W == 8 ? 128 : mask;
    Py_ssize_t hits = 0, i = 0;
#ifdef MLCV_X86
    if (backend != Backend::Scalar) {
        constexpr int lanes = W == 1 ? 64 : 32 * (8 / W);
        i = n - n % lanes;
        hits = count_vectors<W>(src, i);
    }
#else
    (void)backend;
#endif
    if (W == 1) {
        // Eight valid bits per byte, with a scalar remainder for padding.
        for (; i + 8 <= n; i += 8) {
            unsigned x = src[i / 8];
            x -= (x >> 1) & 0x55;
            x = (x & 0x33) + ((x >> 2) & 0x33);
            hits += (x + (x >> 4)) & 15;
        }
    }
    for (; i < n; ++i)
        hits += ((src[i / per] >> ((i % per) * W)) & mask) == escape;
    return hits;
}

template<int W, int Direction>
bool unpack(const unsigned char *src, const char *tail, char *dst, Py_ssize_t n,
            Py_ssize_t available, Backend backend) {
    constexpr int per = 8 / W, mask = (1 << W) - 1, escape = W == 8 ? 128 : mask;
    Py_ssize_t used = 0, i = 0;
#ifdef MLCV_X86
    if (backend != Backend::Scalar) {
        i = n - n % 32;
        if (backend == Backend::Avx512) {
            if (!apply_avx512<W, Direction>(src, tail, dst, i, available, used)) return false;
        } else {
            if (!apply_avx2<W, Direction>(src, tail, dst, i, available, used)) return false;
        }
    }
#endif
    if (Direction && W == 8 && backend == Backend::Scalar) {
        // Sign-extend every byte in a branch-free loop the compiler can vectorize.
        // Then correct sparse escapes from -128 to their real delta while the
        // weights are still in cache. All arithmetic wraps modulo 2^16.
        for (Py_ssize_t start = 0; start < n; start += 1024) {
            const Py_ssize_t len = n - start < 1024 ? n - start : 1024;
            for (Py_ssize_t i = start; i < start + len; ++i)
                update_weight(dst + 2 * i, Direction * ((src[i] ^ 128) - 128));
            const unsigned char *p = src + start, *end = p + len;
            while (p < end) {
                p = static_cast<const unsigned char *>(std::memchr(p, escape, end - p));
                if (!p) break;
                if (used == available) return false;
                std::int16_t value;
                std::memcpy(&value, tail + 2 * used, 2);
                ++used;
                update_weight(dst + 2 * (p - src), Direction * (value + 128));
                ++p;
            }
        }
        return used == available;
    }
    for (; i < n; ++i) {
        if (Direction && W == 1 && i % 8 == 0 && !src[i / 8]) {
            i += 7;
            continue;
        }
        const int c = (src[i / per] >> ((i % per) * W)) & mask;
        std::int16_t value;
        if (c == escape) {
            if (used == available) return false;
            std::memcpy(&value, tail + 2 * used, 2);
            ++used;
        } else {
            value = W == 1 ? 0 : W == 2 ? (c == 2 ? -1 : c) :
                    W == 4 ? c - 7 : (c >= 128 ? c - 256 : c);
        }
        if (Direction) {
            if (W != 1 || value) update_weight(dst + 2 * i, Direction * value);
        } else {
            std::memcpy(dst + 2 * i, &value, 2);
        }
    }
    return used == available;
}

constexpr int max_threads = 256;

// Fixed worker slots avoid allocator failures during mutation. If thread
// creation fails, execute the remaining disjoint jobs on the calling thread.
template<class F>
void parallel(int count, F job) {
    if (count == 1) {
        job(0);
        return;
    }
    std::thread workers[max_threads - 1];
    int launched = 0;
    try {
        for (; launched < count - 1; ++launched)
            workers[launched] = std::thread(job, launched);
    } catch (...) {
        // The operating system may place a lower cap on worker count.
    }
    for (int i = launched; i < count; ++i) job(i);
    for (int i = 0; i < launched; ++i) workers[i].join();
}

template<int W, int Direction>
bool process(const Buffer &codes, const Buffer &next, Buffer &out, int threads, Backend backend) {
    auto src = static_cast<const unsigned char *>(codes.view.buf);
    auto tail = static_cast<const char *>(next.view.buf);
    auto dst = static_cast<char *>(out.view.buf);
    const Py_ssize_t n = out.view.len / 2, available = next.view.len / 2;
    if (!Direction) return unpack<W, 0>(src, tail, dst, n, available, backend);
    if (n == 0) return available == 0;

    // Each task starts at a full 1024-value block, including the last short
    // partition. Validate all escapes and calculate prefix offsets before
    // allowing any thread to touch weights.
    const int count = int(std::min<Py_ssize_t>(threads, 1 + (n - 1) / (1 << 20)));
    if (count == 1) {
        if (count_escapes<W>(src, n, backend) != available) return false;
        return unpack<W, Direction>(src, tail, dst, n, available, backend);
    }
    struct Slice { Py_ssize_t first, length, offset, escapes; bool ok; } slices[max_threads];
    const Py_ssize_t span = ((n - 1) / count / 1024 + 1) * 1024;
    parallel(count, [&](int i) {
        Slice &s = slices[i];
        s.first = span * i;
        s.length = (std::min)(span, n - s.first);
        s.escapes = count_escapes<W>(src + s.first / (8 / W), s.length, backend);
    });
    Py_ssize_t total = 0;
    for (int i = 0; i < count; ++i) {
        slices[i].offset = total;
        total += slices[i].escapes;
    }
    if (total != available) return false;
    parallel(count, [&](int i) {
        Slice &s = slices[i];
        s.ok = unpack<W, Direction>(src + s.first / (8 / W), tail ? tail + 2 * s.offset : tail,
                                    dst + 2 * s.first, s.length, s.escapes, backend);
    });
    for (int i = 0; i < count; ++i)
        if (!slices[i].ok) return false;
    return true;
}

template<int Direction>
PyObject *decode_level(PyObject *src, int w, PyObject *tail, PyObject *dst, int threads, Backend backend) {
    if (w != 1 && w != 2 && w != 4 && w != 8) {
        PyErr_SetString(PyExc_ValueError, "width must be 1, 2, 4 or 8");
        return nullptr;
    }
    Buffer codes, next, out;
    if (!codes.acquire(src, 'B') || !next.acquire(tail, 'h') || !out.acquire(dst, Direction ? 'H' : 'h', true))
        return nullptr;
    const Py_ssize_t n = out.view.len / 2, per = 8 / w;
    if (codes.view.len != (n + per - 1) / per || next.view.len > out.view.len ||
        out.overlaps(codes) || out.overlaps(next)) {
        PyErr_SetString(PyExc_ValueError, "invalid ladder buffer lengths or overlap");
        return nullptr;
    }
    bool ok;
    Py_BEGIN_ALLOW_THREADS
    switch (w) {
        case 1: ok = process<1, Direction>(codes, next, out, threads, backend); break;
        case 2: ok = process<2, Direction>(codes, next, out, threads, backend); break;
        case 4: ok = process<4, Direction>(codes, next, out, threads, backend); break;
        default: ok = process<8, Direction>(codes, next, out, threads, backend);
    }
    Py_END_ALLOW_THREADS
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "incorrect ladder escape count");
        return nullptr;
    }
    Py_RETURN_NONE;
}

bool select_backend(const char *mode, Backend &backend) {
    const Backend supported = detect_backend();
    if (std::strcmp(mode, "auto") == 0) backend = supported;
    else if (std::strcmp(mode, "scalar") == 0) backend = Backend::Scalar;
    else if (std::strcmp(mode, "avx2") == 0 && supported >= Backend::Avx2) backend = Backend::Avx2;
    else if (std::strcmp(mode, "avx512") == 0 && supported == Backend::Avx512) backend = Backend::Avx512;
    else {
        PyErr_SetString(PyExc_ValueError, "unknown or unsupported CPU backend");
        return false;
    }
    return true;
}

PyObject *decode(PyObject *, PyObject *args) {
    PyObject *src, *tail, *dst;
    int w;
    const char *mode = "auto";
    if (!PyArg_ParseTuple(args, "OiOO|s:decode", &src, &w, &tail, &dst, &mode)) return nullptr;
    Backend backend;
    if (!select_backend(mode, backend)) return nullptr;
    return decode_level<0>(src, w, tail, dst, 1, backend);
}

PyObject *apply_delta(PyObject *, PyObject *args) {
    PyObject *weights, *codes, *tail, *workers = nullptr;
    int w, direction;
    const char *mode = "auto";
    if (!PyArg_ParseTuple(args, "OOiOi|Os:apply_delta", &weights, &codes, &w, &tail,
                          &direction, &workers, &mode)) return nullptr;
    const long threads = workers ? (PyLong_CheckExact(workers) ? PyLong_AsLong(workers) : 0) : 1;
    if (PyErr_Occurred()) return nullptr;
    if (threads <= 0 || threads > max_threads) {
        PyErr_SetString(PyExc_ValueError, "threads must be an integer in 1..256");
        return nullptr;
    }
    Backend backend;
    if (!select_backend(mode, backend)) return nullptr;
    if (direction == 1) return decode_level<1>(codes, w, tail, weights, int(threads), backend);
    if (direction == -1) return decode_level<-1>(codes, w, tail, weights, int(threads), backend);
    PyErr_SetString(PyExc_ValueError, "direction must be +1 or -1");
    return nullptr;
}

PyMethodDef methods[] = {
    {"simd_backend", simd_backend, METH_NOARGS, "Return the best available CPU decode and update backend."},
    {"apply_delta", apply_delta, METH_VARARGS, "Apply or undo one ladder level on uint16 weights."},
    {"decode", decode, METH_VARARGS, "Decode one 1/2/4/8-bit ladder level into an int16 buffer."},
    {"pack_level", pack_level, METH_VARARGS, "Pack one 1/2/4/8-bit ladder level."},
    {"analyze", analyze, METH_VARARGS, "Write 16-bit deltas and return escape counts and checksums."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_mlcodec_versions_native", nullptr, -1, methods,
    nullptr, nullptr, nullptr, nullptr
};
}  // namespace

PyMODINIT_FUNC PyInit__mlcodec_versions_native() {
    return PyModule_Create(&module);
}
