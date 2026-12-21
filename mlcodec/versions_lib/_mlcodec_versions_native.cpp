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
        if (view.ndim != 1 || view.itemsize != 2 || fmt[0] != type || fmt[1] != '\0') {
            PyErr_SetString(PyExc_ValueError,
                            "expected 1-D native uint16 inputs and a writable int16 output");
            return false;
        }
        return true;
    }

    bool overlaps(const Buffer &other) const {
        auto a = reinterpret_cast<std::uintptr_t>(view.buf);
        auto b = reinterpret_cast<std::uintptr_t>(other.view.buf);
        return (a > b ? a - b : b - a) < static_cast<std::uintptr_t>(view.len);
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

PyMethodDef methods[] = {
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
