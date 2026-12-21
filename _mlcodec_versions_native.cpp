// Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
// Any commercial use needs a written licence (LICENSE.md).
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>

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

// The caller passes the exact escape slice for this range. Decode in order,
// consuming one value per escape without a rank array or an expanded code array.
template<int W, int Direction>
bool unpack(const Buffer &codes, const Buffer &next, Buffer &out) {
    constexpr int per = 8 / W;
    constexpr int mask = (1 << W) - 1;
    constexpr int escape = W == 8 ? 128 : mask;
    auto src = static_cast<const unsigned char *>(codes.view.buf);
    auto tail = static_cast<const char *>(next.view.buf);
    auto dst = static_cast<char *>(out.view.buf);
    const Py_ssize_t n = out.view.len / 2, available = next.view.len / 2;
    // Check the entire escape stream before changing any weights. Ignore padding
    // codes in the final byte. Decode alone writes to a disposable output.
    if (Direction) {
        Py_ssize_t escapes = 0;
        for (Py_ssize_t i = 0; i < n; ++i)
            escapes += ((src[i / per] >> ((i % per) * W)) & mask) == escape;
        if (escapes != available) return false;
    }
    Py_ssize_t used = 0;
    if (Direction && W == 8) {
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
    for (Py_ssize_t i = 0; i < n; ++i) {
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
            update_weight(dst + 2 * i, Direction * value);
        } else {
            std::memcpy(dst + 2 * i, &value, 2);
        }
    }
    return used == available;
}

template<int Direction>
PyObject *decode_level(PyObject *src, int w, PyObject *tail, PyObject *dst) {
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
        case 1: ok = unpack<1, Direction>(codes, next, out); break;
        case 2: ok = unpack<2, Direction>(codes, next, out); break;
        case 4: ok = unpack<4, Direction>(codes, next, out); break;
        default: ok = unpack<8, Direction>(codes, next, out);
    }
    Py_END_ALLOW_THREADS
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "incorrect ladder escape count");
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject *decode(PyObject *, PyObject *args) {
    PyObject *src, *tail, *dst;
    int w;
    if (!PyArg_ParseTuple(args, "OiOO:decode", &src, &w, &tail, &dst)) return nullptr;
    return decode_level<0>(src, w, tail, dst);
}

PyObject *apply_delta(PyObject *, PyObject *args) {
    PyObject *weights, *codes, *tail;
    int w, direction;
    if (!PyArg_ParseTuple(args, "OOiOi:apply_delta", &weights, &codes, &w, &tail, &direction))
        return nullptr;
    if (direction == 1) return decode_level<1>(codes, w, tail, weights);
    if (direction == -1) return decode_level<-1>(codes, w, tail, weights);
    PyErr_SetString(PyExc_ValueError, "direction must be +1 or -1");
    return nullptr;
}

PyMethodDef methods[] = {
    {"apply_delta", apply_delta, METH_VARARGS, "Apply or undo one ladder level on uint16 weights."},
    {"decode", decode, METH_VARARGS, "Decode one 1/2/4/8-bit ladder level into an int16 buffer."},
    {"pack_level", pack_level, METH_VARARGS, "Pack one 1/2/4/8-bit ladder level."},
    {"analyze", analyze, METH_VARARGS, "Write 16-bit deltas and return escape counts and checksums."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_mlcodec_versions_native", nullptr, -1, methods
};
}  // namespace

PyMODINIT_FUNC PyInit__mlcodec_versions_native() {
    return PyModule_Create(&module);
}
