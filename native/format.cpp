// CPython buffer protocol only. No NumPy ABI, borrowed pointers across calls or I/O.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error Fast math is incompatible with exact report bytes
#endif

namespace {
static_assert(sizeof(float) == 4 && sizeof(double) == 8 &&
              std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);

enum class Mode { Scenario, Signed, Net, Sparse };

struct Matrix {
    Py_buffer b{};
    ~Matrix() { if (b.obj) PyBuffer_Release(&b); }

    bool read(PyObject* object, Mode mode) {
        if (PyObject_GetBuffer(object, &b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) return false;
        const bool cube = mode != Mode::Scenario;
        const Py_ssize_t item = cube ? 4 : 8;
        if (b.ndim != 2 || !b.shape || !b.format || std::strcmp(b.format, cube ? "f" : "d")
            || b.itemsize != item || b.shape[0] <= 0 || b.shape[1] <= 0
            || (mode == Mode::Signed && b.shape[1] != 4)
            || (mode == Mode::Net && b.shape[1] != 1)
            || (mode == Mode::Sparse && b.shape[1] != 1 && b.shape[1] != 2 && b.shape[1] != 4)
            || b.len <= 0 || !b.buf
            || b.len % item || b.len / item % b.shape[1]
            || b.len / item / b.shape[1] != b.shape[0]) {
            PyErr_SetString(PyExc_ValueError, "invalid native report matrix");
            return false;
        }
        return true;
    }
};

// Exact product for binary32 (24 significant bits plus at most 14 for 10000).
// Preserve the sign even when the displayed magnitude becomes zero.
char* fixed_four(char* p, double v) {
    if (std::signbit(v)) *p++ = '-';
    const double x = std::fabs(v), scaled = x * 10000.;
    if (scaled >= 0x1p52) {
        auto r = std::to_chars(p, p + 48, x, std::chars_format::fixed, 4);
        return r.ec == std::errc{} ? r.ptr : nullptr;
    }
    auto units = static_cast<std::uint64_t>(scaled);
    if (scaled - static_cast<double>(units) >= .5) ++units;
    p = std::to_chars(p, p + 20, units / 10000).ptr;
    const unsigned f = static_cast<unsigned>(units % 10000);
    *p++ = '.';
    *p++ = char('0' + f / 1000);
    *p++ = char('0' + f / 100 % 10);
    *p++ = char('0' + f / 10 % 10);
    *p++ = char('0' + f % 10);
    return p;
}

PyObject* render(PyObject* args, Mode mode) {
    PyObject *input, *prefix, *samples;
    if (!PyArg_ParseTuple(args, "OO!O!", &input, &PyBytes_Type, &prefix, &PyTuple_Type, &samples))
        return nullptr;
    Matrix m;
    if (!m.read(input, mode)) return nullptr;
    const auto rows = m.b.shape[0], cols = m.b.shape[1];
    if (PyTuple_GET_SIZE(samples) != rows) {
        PyErr_SetString(PyExc_ValueError, "sample count does not match rows");
        return nullptr;
    }
    // Each field needs at most 19 index digits, comma, sign, 48 value bytes, LF.
    const auto count = m.b.len / m.b.itemsize, size = PyBytes_GET_SIZE(prefix);
    const auto limit = PY_SSIZE_T_MAX / count;
    Py_ssize_t longest = 0;
    for (Py_ssize_t i = 0; i < rows; ++i) {
        auto* sample = PyTuple_GET_ITEM(samples, i);
        if (!PyBytes_Check(sample)) {
            PyErr_SetString(PyExc_TypeError, "expected sample bytes");
            return nullptr;
        }
        if (PyBytes_GET_SIZE(sample) > longest) longest = PyBytes_GET_SIZE(sample);
    }
    if (size > limit - 72 || longest > limit - 72 - size) return PyErr_NoMemory();
    auto* result = PyBytes_FromStringAndSize(nullptr, count * (size + longest + 72));
    if (!result) return nullptr;
    auto* p = PyBytes_AS_STRING(result);
    auto* src = static_cast<const char*>(m.b.buf);
    for (Py_ssize_t i = 0; i < rows; ++i) {
        auto* sample = PyTuple_GET_ITEM(samples, i);
        for (Py_ssize_t j = 0; j < cols; ++j) {
            double value;
            if (mode != Mode::Scenario) {
                float f;
                std::memcpy(&f, src, sizeof(f));
                value = f;
            } else {
                std::memcpy(&value, src, sizeof(value));
            }
            src += m.b.itemsize;
            if (!std::isfinite(value)) {
                Py_DECREF(result);
                PyErr_SetString(PyExc_ValueError, "non-finite report value");
                return nullptr;
            }
            if (mode == Mode::Sparse && value == 0.) continue;
            std::memcpy(p, PyBytes_AS_STRING(prefix), size);
            p += size;
            std::memcpy(p, PyBytes_AS_STRING(sample), PyBytes_GET_SIZE(sample));
            p += PyBytes_GET_SIZE(sample);
            // Net rows carry the agreement-specific depth in the sample suffix.
            if (mode != Mode::Net) {
                p = std::to_chars(p, p + 20, j).ptr;
                *p++ = ',';
            }
            if (mode == Mode::Signed || mode == Mode::Net) {
                p = fixed_four(p, value);
            } else {
                const auto r = std::to_chars(p, p + 32, value, std::chars_format::general,
                                             mode == Mode::Sparse ? 9 : 17);
                p = r.ec == std::errc{} ? r.ptr : nullptr;
            }
            if (!p) {
                Py_DECREF(result);
                PyErr_SetString(PyExc_ValueError, "report number conversion failed");
                return nullptr;
            }
            *p++ = '\n';
        }
    }
    auto* bytes = PyBytes_FromStringAndSize(PyBytes_AS_STRING(result), p - PyBytes_AS_STRING(result));
    Py_DECREF(result);
    return bytes;
}

PyObject* scenario(PyObject*, PyObject* args) { return render(args, Mode::Scenario); }
PyObject* signed_cube(PyObject*, PyObject* args) { return render(args, Mode::Signed); }
PyObject* net_cube(PyObject*, PyObject* args) { return render(args, Mode::Net); }
PyObject* sparse_cube(PyObject*, PyObject* args) { return render(args, Mode::Sparse); }
PyMethodDef methods[] = {
    {"net_cube", net_cube, METH_VARARGS, "Render one binary32 net exposure block."},
    {"sparse_cube", sparse_cube, METH_VARARGS, "Render nonzero binary32 depths in sample order."},
    {"scenario", scenario, METH_VARARGS, "Render one binary64 scenario block."},
    {"signed_cube", signed_cube, METH_VARARGS, "Render one four-depth binary32 block."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "ingot_report_native", nullptr, 0, methods};
}

PyMODINIT_FUNC PyInit_ingot_report_native() {
    auto* m = PyModule_Create(&module);
    if (m && PyModule_AddIntConstant(m, "FORMAT_ABI", 1) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
